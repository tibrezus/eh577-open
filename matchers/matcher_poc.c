/* matcher_poc.c — baseline open matcher for the EH577: band-limited
 * phase-only correlation (BLPOC) over a gallery of press frames, with
 * rotation search and duplicate-position rejection at enroll time.
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 * Built on poc_match.{c,h} (Grant Garrison, LGPL-2.1-or-later); no vendor code.
 *
 * HONEST STATUS (see docs/matcher-roadmap.md, eval/report.md): BLPOC on
 * 70x57 frames has real within-press signal (d'=5.2) but collapses
 * cross-press (genuine 0.125 vs impostor 0.116, d'=0.4, EER ~30%),
 * measured on our own corpus — matching the vendor-derived estimate of
 * ~35-38% cross-session EER. This backend is the *plumbing baseline* —
 * the roadmap target is a deep-descriptor backend behind the same
 * interface. Do not trust it for security-sensitive auth yet.
 *
 * Template blob layout (little-endian, versioned):
 *   magic  'EH77'            4 bytes
 *   version 1                1 byte
 *   gallery count n          1 byte  (<= EH577_OPEN_ENROLL_FRAMES)
 *   reserved                 2 bytes
 *   frames  n x 3990 bytes   raw 8bpp 70x57 captures, BACKGROUND-FLATTENED
 *
 * Tunables (env, read at each call for experimentation):
 *   EH577_OPEN_MATCH_TH   verify threshold on best BLPOC peak (default 0.50)
 *   EH577_OPEN_DUP_TH     enroll duplicate threshold          (default 0.55)
 *   EH577_OPEN_BAND       BLPOC band radius                   (default 48)
 *
 * MEASURED (corpus 2026-12-06, eval/report.md): within-press pairs separate
 * cleanly (d'=5.2; DUP_TH 0.55 -> FAR 0.0%, FRR 11%), but CROSS-PRESS pairs
 * — the actual authentication event — do not (genuine 0.125 vs impostor
 * 0.116, d'=0.4, EER ~30%). MATCH_TH is therefore a within-press gate, NOT
 * an authentication threshold. The driver is not authentication-grade until
 * the deep-descriptor backend (issue #4) replaces the matcher core.
 */
#include "eh577_matcher.h"
#include "poc_match.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EH577_BLOB_MAGIC   0x37374845u   /* 'EH77' as u32 (LE bytes 45 48 37 37) */
#define EH577_BLOB_VERSION 1
#define EH577_BLOB_HEADER  8

#define EH577_OPEN_ENROLL_FRAMES 8
#define EH577_OPEN_ROTS_DEFAULT {-18,-12,-6,0,6,12,18}

static poc_spectrum gallery[EH577_OPEN_ENROLL_FRAMES];
static uint8_t     gallery_raw[EH577_OPEN_ENROLL_FRAMES][POC_W * POC_H];
static int         gallery_n = 0;
static int         enroll_active = 0;

/* ---------------------------------------------------------------- */
/* Background flattening now lives in poc_match.c as poc_flatten()    */
/* (shared with tools/score_poc so offline scoring matches the        */
/* driver exactly).                                                   */
/* ---------------------------------------------------------------- */


static double
env_th (const char *name, double def)
{
  const char *v = getenv (name);
  return v ? strtod (v, NULL) : def;
}

static int
band_radius (void)
{
  int b = (int) env_th ("EH577_OPEN_BAND", 48.0);
  if (b < 1) b = 1;
  if (b > POC_PAD / 2) b = POC_PAD / 2;
  return b;
}


/* ---------------------------------------------------------------- */
/* Enrollment                                                        */
/* ---------------------------------------------------------------- */

void
eh577_matcher_enroll_begin (void)
{
  gallery_n = 0;
  enroll_active = 1;
}

static int
already_stored (const uint8_t *flat_frame)
{
  double dup_th = env_th ("EH577_OPEN_DUP_TH", 0.55);
  int    band   = band_radius ();
  static const int rots[] = EH577_OPEN_ROTS_DEFAULT;
  const int n_rots = (int) (sizeof rots / sizeof rots[0]);

  if (gallery_n == 0)
    return 0;
  /* rotation-searched best peak: re-tilted re-presses of a stored position
   * must count as duplicates, not new placements */
  return poc_gallery_best (gallery, gallery_n, flat_frame,
                           band, rots, n_rots) > dup_th;
}

int
eh577_matcher_enroll_update (const uint8_t *frame)
{
  if (!enroll_active)
    return 2;

  if (gallery_n >= EH577_OPEN_ENROLL_FRAMES)
    return 0;   /* full; caller should commit */

  if (!poc_finger_present (frame))   /* gate on the RAW frame */
    return 2;

  static uint8_t flat[POC_W * POC_H];
  poc_flatten (frame, flat);

  if (already_stored (flat))
    return 2;   /* duplicate of an existing position */

  poc_prepare (flat, &gallery[gallery_n]);
  memcpy (gallery_raw[gallery_n], flat, POC_W * POC_H);
  gallery_n++;

  if (gallery_n >= EH577_OPEN_ENROLL_FRAMES)
    return 0;
  return 1;
}

int
eh577_matcher_enroll_commit (uint8_t **out, size_t *outlen)
{
  enroll_active = 0;
  if (gallery_n < 1)
    return -1;

  size_t total = EH577_BLOB_HEADER +
                 (size_t) gallery_n * POC_W * POC_H;
  uint8_t *blob = malloc (total);
  if (!blob)
    return -1;

  blob[0] = 'E'; blob[1] = 'H'; blob[2] = '7'; blob[3] = '7';
  blob[4] = EH577_BLOB_VERSION;
  blob[5] = (uint8_t) gallery_n;
  blob[6] = 0;
  blob[7] = 0;
  memcpy (blob + EH577_BLOB_HEADER, gallery_raw, (size_t) gallery_n * POC_W * POC_H);

  /* reset session state; the committed copy lives in the blob */
  memset (gallery, 0, sizeof gallery);
  memset (gallery_raw, 0, sizeof gallery_raw);
  gallery_n = 0;

  *out = blob;
  *outlen = total;
  return 0;
}

/* ---------------------------------------------------------------- */
/* Verification                                                      */
/* ---------------------------------------------------------------- */

static int
blob_gallery (const uint8_t *blob, size_t len,
              const uint8_t **frames, int *count)
{
  if (len < EH577_BLOB_HEADER + POC_W * POC_H)
    return -1;
  if (blob[0] != 'E' || blob[1] != 'H' || blob[2] != '7' || blob[3] != '7')
    return -1;
  if (blob[4] != EH577_BLOB_VERSION)
    return -1;

  int n = blob[5];
  if (n < 1 || n > EH577_OPEN_ENROLL_FRAMES)
    return -1;
  if (len < EH577_BLOB_HEADER + (size_t) n * POC_W * POC_H)
    return -1;

  for (int i = 0; i < n; i++)
    frames[i] = blob + EH577_BLOB_HEADER + (size_t) i * POC_W * POC_H;
  *count = n;
  return 0;
}

int
eh577_matcher_verify (const uint8_t *blob, size_t len,
                      const uint8_t *frame)
{
  static const int rots[] = EH577_OPEN_ROTS_DEFAULT;
  const int n_rots = (int) (sizeof rots / sizeof rots[0]);

  const uint8_t *frames[EH577_OPEN_ENROLL_FRAMES];
  int n = 0;
  if (blob_gallery (blob, len, frames, &n) != 0)
    return -1;

  if (!poc_finger_present (frame))   /* gate on the RAW frame */
    return 0;

  static uint8_t flat[POC_W * POC_H];
  poc_flatten (frame, flat);
  double match_th = env_th ("EH577_OPEN_MATCH_TH", 0.50);
  int    band     = band_radius ();

  /* static: 8 spectra are ~2MB, too big for a stack frame; the matcher is
   * single-device global state by contract anyway. */
  static poc_spectrum gallery_spec[EH577_OPEN_ENROLL_FRAMES];
  for (int i = 0; i < n; i++)
    poc_prepare (frames[i], &gallery_spec[i]);

  double best = poc_gallery_best (gallery_spec, n, flat, band, rots, n_rots);
  return best > match_th ? 1 : 0;
}
