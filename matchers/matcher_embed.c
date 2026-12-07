/* matcher_embed.c — deep-descriptor backend for the open EH577 matcher.
 *
 * Same eh577_matcher.h contract as matcher_poc.c (the BLPOC baseline); the
 * core is a learned 114K-parameter conv embedding executed by runtime/embed.c,
 * so the whole stack stays open and dependency-free (no vendor engine, no
 * torch at runtime).
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 *
 * HONEST STATUS (measured on our own corpus, 2026-12-07, gallery = the 8
 * frames the driver actually stores):
 *   cross-session auth: genuine 0.737 vs impostor 0.555 cosine, d' 0.96,
 *   equal-error operating point TH 0.646 (FAR 25.8% / FRR 25.8%).
 *   BLPOC cross-press measured d' 0.40 / EER ~30% (eval/report.md), so this
 *   backend is better but NOT authentication-grade: issue #4's <=5% bar is
 *   unmet and needs the large-scale pretraining corpus (issue #6). Do not
 *   enable it for security-sensitive auth before that bar is met.
 *
 *   Duplicate rejection in embedding space is measurably better than BLPOC's:
 *   DUP_TH 0.95 rejects 71.6% of same-session repeats while falsely calling
 *   only 0.1% of cross-session re-presses duplicates.
 *
 * Template blob layout (little-endian, versioned; version 2 = this backend):
 *   magic  'EH77'   4 bytes
 *   version 2       1 byte
 *   gallery n       1 byte  (<= EH577_OPEN_ENROLL_FRAMES)
 *   reserved        2 bytes
 *   frames  n x 3990 bytes  raw 8bpp 70x57, BACKGROUND-FLATTENED
 * Frames are stored, not descriptors: a future runtime or weight change can
 * re-embed the gallery instead of invalidating every enrolled template.
 *
 * Weights are NOT in the blob; they load once, globally, from
 *   $EH577_OPEN_MODEL  if set, else  /usr/local/share/eh577/embed.f32.bin
 * Missing or unreadable weights make enroll and verify FAIL CLOSED (return
 * -1) — never a silent fallback to BLPOC.
 *
 * Env tunables (calibrated on real frames; numbers above):
 *   EH577_EMBED_MATCH_TH  verify threshold on best cosine (default 0.65)
 *   EH577_EMBED_DUP_TH    enroll duplicate cosine         (default 0.95)
 *
 * Cost: one forward pass per frame (8.2 ms/frame measured on a desktop CPU),
 * so verify is ~(n + 1) * 8.2 ms ~ 74 ms for a full gallery. Fine for an
 * authentication event; no per-call allocations.
 */
#include "eh577_matcher.h"
#include "poc_match.h"
#include "embed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EH577_BLOB_VERSION 2
#define EH577_BLOB_HEADER  8

#ifndef EH577_OPEN_ENROLL_FRAMES
#define EH577_OPEN_ENROLL_FRAMES 8      /* same cap as the POC backend */
#endif
#define EH577_FRAME_BYTES (POC_W * POC_H)

static float gallery_emb[EH577_OPEN_ENROLL_FRAMES][EH77_EMBED_DIM];
static uint8_t gallery_raw[EH577_OPEN_ENROLL_FRAMES][EH577_FRAME_BYTES];
static int     gallery_n = 0;
static int     enroll_active = 0;

/* ---------------------------------------------------------------- */
/* Weight loading (once per process)                                  */
/* ---------------------------------------------------------------- */

static eh77_embed *
model_get (void)
{
  static eh77_embed *cached = NULL;
  static int tried = 0;

  if (tried)
    return cached;
  tried = 1;

  const char *path = getenv ("EH577_OPEN_MODEL");
  if (!path || !*path)
    path = "/usr/local/share/eh577/embed.f32.bin";

  cached = eh77_embed_load (path);
  if (!cached)
    fprintf (stderr,
             "eh577 embed backend: cannot load weights from %s "
             "(set EH577_OPEN_MODEL or install embed.f32.bin); "
             "matcher fails closed\n", path);
  return cached;
}

static double
env_th (const char *name, double def)
{
  const char *v = getenv (name);
  return v ? strtod (v, NULL) : def;
}

/* descriptors are unit-norm, so cosine == dot product */
static float
cosine (const float *a, const float *b)
{
  float s = 0.0f;
  for (int i = 0; i < EH77_EMBED_DIM; i++)
    s += a[i] * b[i];
  return s;
}

/* flatten (shared primitive with the POC path) then embed */
static void
embed_frame (const eh77_embed *m, const uint8_t *raw, float *dst)
{
  static uint8_t flat[EH577_FRAME_BYTES];
  poc_flatten (raw, flat);
  eh77_embed_run (m, flat, dst);
}

/* ---------------------------------------------------------------- */
/* Enrollment                                                      */
/* ---------------------------------------------------------------- */

void
eh577_matcher_enroll_begin (void)
{
  gallery_n = 0;
  enroll_active = 1;
}

int
eh577_matcher_enroll_update (const uint8_t *frame)
{
  const eh77_embed *m = model_get ();
  if (!m)
    return -1;                       /* fail closed */

  if (!enroll_active)
    return 2;
  if (gallery_n >= EH577_OPEN_ENROLL_FRAMES)
    return 0;                        /* full; caller should commit */

  if (!poc_finger_present (frame))   /* presence gate, shared with POC path */
    return 2;

  float e[EH77_EMBED_DIM];
  embed_frame (m, frame, e);

  double dup_th = env_th ("EH577_EMBED_DUP_TH", 0.95);
  for (int i = 0; i < gallery_n; i++)
    if (cosine (e, gallery_emb[i]) > dup_th)
      return 2;                    /* this placement is already stored */

  memcpy (gallery_emb[gallery_n], e, sizeof e);
  memcpy (gallery_raw[gallery_n], frame, EH577_FRAME_BYTES);
  gallery_n++;

  return gallery_n >= EH577_OPEN_ENROLL_FRAMES ? 0 : 1;
}

int
eh577_matcher_enroll_commit (uint8_t **out, size_t *outlen)
{
  enroll_active = 0;
  if (gallery_n < 1)
    return -1;

  size_t total = EH577_BLOB_HEADER + (size_t) gallery_n * EH577_FRAME_BYTES;
  uint8_t *blob = malloc (total);
  if (!blob)
    return -1;

  blob[0] = 'E'; blob[1] = 'H'; blob[2] = '7'; blob[3] = '7';
  blob[4] = EH577_BLOB_VERSION;
  blob[5] = (uint8_t) gallery_n;
  blob[6] = 0;
  blob[7] = 0;
  memcpy (blob + EH577_BLOB_HEADER, gallery_raw,
          (size_t) gallery_n * EH577_FRAME_BYTES);

  /* session state resets; the committed copy lives in the blob */
  memset (gallery_emb, 0, sizeof gallery_emb);
  memset (gallery_raw, 0, sizeof gallery_raw);
  gallery_n = 0;

  *out = blob;
  *outlen = total;
  return 0;
}

/* ---------------------------------------------------------------- */
/* Verification                                                     */
/* ---------------------------------------------------------------- */

static int
blob_frames (const uint8_t *blob, size_t len,
             const uint8_t **frames, int *count)
{
  if (len < EH577_BLOB_HEADER + EH577_FRAME_BYTES)
    return -1;
  if (blob[0] != 'E' || blob[1] != 'H' || blob[2] != '7' || blob[3] != '7')
    return -1;
  if (blob[4] != EH577_BLOB_VERSION)
    return -1;

  int n = blob[5];
  if (n < 1 || n > EH577_OPEN_ENROLL_FRAMES)
    return -1;
  if (len < EH577_BLOB_HEADER + (size_t) n * EH577_FRAME_BYTES)
    return -1;

  for (int i = 0; i < n; i++)
    frames[i] = blob + EH577_BLOB_HEADER + (size_t) i * EH577_FRAME_BYTES;
  *count = n;
  return 0;
}

int
eh577_matcher_verify (const uint8_t *blob, size_t len, const uint8_t *frame)
{
  const eh77_embed *m = model_get ();
  if (!m)
    return -1;                       /* fail closed */

  const uint8_t *frames[EH577_OPEN_ENROLL_FRAMES];
  int n = 0;
  if (blob_frames (blob, len, frames, &n) != 0)
    return -1;

  if (!poc_finger_present (frame))
    return 0;

  /* gallery-best cosine == the deployment semantics measured in eval */
  static float probe[EH77_EMBED_DIM], one[EH77_EMBED_DIM];
  embed_frame (m, frame, probe);

  float best = -2.0f;
  for (int i = 0; i < n; i++)
    {
      embed_frame (m, frames[i], one);
      float c = cosine (probe, one);
      if (c > best)
        best = c;
    }

  double match_th = env_th ("EH577_EMBED_MATCH_TH", 0.65);
  return best > (float) match_th ? 1 : 0;
}
