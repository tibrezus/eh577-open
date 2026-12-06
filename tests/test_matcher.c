/* test_matcher.c — device-free unit tests for the open EH577 matcher stack
 * (matcher_poc.c + poc_match.c).
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 *
 * Synthetic "fingers": 70x57 frames of 25 ridge families + 140 fixed "pore"
 * dots per finger. The pores matter: a BLPOC peak equals the fraction of
 * coherent band bins, so pure periodic textures score ~0.15 even for
 * near-identical frames. The pore impulses give broadband content, pushing
 * same-finger pairs to ~0.85 and cross-finger pairs to ~0.15 — same ordering
 * as real prints (same-session 0.70–0.84 vs impostor ~0.06 in the reference
 * evaluation), with margins big enough for stable CI assertions.
 *
 * What we assert is matcher MECHANICS (self-match, cross-match separation,
 * duplicate rejection, blob round-trip), NOT real-print FAR/FRR — that needs
 * a real corpus (tools/capture_frames). Thresholds are env-tuned here because
 * the driver defaults (DUP_TH 0.55 / MATCH_TH 0.50) are calibrated for real
 * frames, and synthetic same-finger pairs sit at ~0.85 by construction.
 *
 * Build+run via tests/run.sh (also wired into CI).
 */
#include "../driver/eh577_matcher.h"
#include "../matchers/poc_match.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W POC_W
#define H POC_H
#define NFRAMES (W * H)
#define FAMILIES 25
#define PORES    140

static int failures = 0;

static void
check (int cond, const char *name)
{
  printf ("%s %s\n", cond ? "PASS" : "FAIL", name);
  if (!cond)
    failures++;
}

typedef struct { double th, per, ph, amp; } Ridge;
typedef struct { int x, y; double amp; } Pore;

/* Render one "finger": ridge families + curvature chirp + per-render noise +
 * fixed pore dots (the broadband carrier). */
static void
render_finger (uint8_t *img, const Ridge *ridges, const Pore *pores,
               double jitter, unsigned *seed)
{
  static double field[NFRAMES];

  for (int i = 0; i < NFRAMES; i++)
    field[i] = 165.0;

  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        double dx = x - W / 2.0, dy = y - H / 2.0;
        double r2 = dx * dx + dy * dy;
        int idx = y * W + x;
        for (int k = 0; k < FAMILIES; k++)
          {
            double u = dx * cos (ridges[k].th) + dy * sin (ridges[k].th)
                       + r2 / 260.0;
            field[idx] += ridges[k].amp
                          * sin (2.0 * M_PI * u / ridges[k].per
                                 + ridges[k].ph + jitter * k * 0.01);
          }
        field[idx] += 3.0 * ((rand_r (seed) / (double) RAND_MAX) - 0.5) * 2.0;
      }

  for (int k = 0; k < PORES; k++)
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++)
        {
          int xx = pores[k].x + dx, yy = pores[k].y + dy;
          if (xx < 0 || xx >= W || yy < 0 || yy >= H)
            continue;
          double w = (dx == 0 && dy == 0) ? 1.0 : ((dx == 0 || dy == 0) ? 0.5 : 0.25);
          field[yy * W + xx] += pores[k].amp * w;
        }

  for (int i = 0; i < NFRAMES; i++)
    {
      int val = (int) (field[i] + 0.5);
      if (val < 0) val = 0;
      if (val > 255) val = 255;
      img[i] = (uint8_t) val;
    }
}

static double
peak_between (const uint8_t *a, const uint8_t *b)
{
  poc_spectrum sa, sb;
  poc_prepare (a, &sa);
  poc_prepare (b, &sb);
  return poc_peak (&sa, &sb, 48);
}

int
main (void)
{
  static uint8_t finger_a[8][NFRAMES];
  static uint8_t finger_b[2][NFRAMES];
  static uint8_t flat[NFRAMES];
  unsigned seed = 42;

  Ridge ra[FAMILIES], rb[FAMILIES];
  Pore pa[PORES], pb[PORES];

  srand (7);
  for (int k = 0; k < FAMILIES; k++)
    {
      ra[k].th = 0.30 + 0.05 * sin (k * 2.2);
      ra[k].per = 3.2 + 0.15 * (k % 5);
      ra[k].ph = k * 1.7;
      ra[k].amp = 6.0;
      rb[k].th = 1.15 + 0.06 * cos (k * 1.3);
      rb[k].per = 3.0 + 0.17 * (k % 4);
      rb[k].ph = k * 2.9 + 0.5;
      rb[k].amp = 6.0;
    }
  for (int k = 0; k < PORES; k++)
    {
      pa[k].x = rand_r (&seed) % W; pa[k].y = rand_r (&seed) % H;
      pa[k].amp = 20 + (k % 3) * 10;
      pb[k].x = rand_r (&seed) % W; pb[k].y = rand_r (&seed) % H;
      pb[k].amp = 20 + (k % 3) * 10;
    }

  /* finger A: 8 near-identical presses (tiny per-family phase jitter);
   * the gallery is 8 frames = the driver's nr_enroll_stages. */
  for (int i = 0; i < 8; i++)
    render_finger (finger_a[i], ra, pa, 0.02 * i, &seed);
  /* finger B: different ridge geometry + different pores */
  for (int i = 0; i < 2; i++)
    render_finger (finger_b[i], rb, pb, 0.03 * i, &seed);
  memset (flat, 90, sizeof flat);

  /* --- poc_match primitives --- */
  double self = peak_between (finger_a[0], finger_a[0]);
  check (self > 0.95, "poc: identical frames peak ~1.0");

  double same = peak_between (finger_a[0], finger_a[1]);
  check (same > 0.40, "poc: same finger scores high");

  double cross = peak_between (finger_a[0], finger_b[0]);
  check (cross < 0.20, "poc: different fingers score low");
  check (same > cross * 2.0, "poc: same/cross separation >= 2x");

  /* --- enrollment mechanics (thresholds tuned for synthetic margins) --- */
  setenv ("EH577_OPEN_DUP_TH", "0.95", 1);   /* synthetic same-press ~0.85 */
  setenv ("EH577_OPEN_MATCH_TH", "0.40", 1); /* below same 0.85, above cross 0.15 */

  eh577_matcher_enroll_begin ();
  check (eh577_matcher_enroll_update (finger_a[0]) == 1,
         "enroll: first frame folded");
  check (eh577_matcher_enroll_update (finger_a[0]) == 2,
         "enroll: exact duplicate rejected");
  int rc = -1;
  for (int i = 1; i < 8; i++)
    rc = eh577_matcher_enroll_update (finger_a[i]);
  check (rc == 0, "enroll: completes after 8 distinct frames");

  eh577_matcher_enroll_begin ();
  check (eh577_matcher_enroll_update (flat) == 2,
         "enroll: no-finger frame gated");

  /* --- blob round-trip + verify --- */
  eh577_matcher_enroll_begin ();
  for (int i = 0; i < 8; i++)
    eh577_matcher_enroll_update (finger_a[i]);
  uint8_t *blob = NULL;
  size_t blen = 0;
  check (eh577_matcher_enroll_commit (&blob, &blen) == 0 && blob && blen > 0,
         "commit: blob produced");
  check (blen == 8 + 8 * NFRAMES, "commit: blob layout versioned + packed");

  check (eh577_matcher_verify (blob, blen, finger_a[2]) == 1,
         "verify: gallery member matches");

  check (eh577_matcher_verify (blob, blen, finger_b[0]) == 0,
         "verify: different finger rejected");

  /* pressure-gradient robustness: same print with a brightness ramp across
   * the pad. Raw POC drops on the gradient; the matcher flattens it away. */
  static uint8_t ramped[NFRAMES];
  memcpy (ramped, finger_a[2], NFRAMES);
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        int v = ramped[y * W + x] + 40 * (x - W / 2) / (W / 2);
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        ramped[y * W + x] = (uint8_t) v;
      }
  double raw_drop = peak_between (finger_a[2], ramped);
  printf ("     (info) raw same-print peak with gradient: %.3f\n", raw_drop);
  check (eh577_matcher_verify (blob, blen, ramped) == 1,
         "verify: pressure-gradient frame matches after flattening");

  check (eh577_matcher_verify (blob, blen - 1, finger_a[0]) == -1,
         "verify: truncated blob rejected");

  blob[0] = 'X';
  check (eh577_matcher_verify (blob, blen, finger_a[0]) == -1,
         "verify: bad magic rejected");
  blob[0] = 'E';
  blob[4] = 99;
  check (eh577_matcher_verify (blob, blen, finger_a[0]) == -1,
         "verify: bad version rejected");

  free (blob);

  printf ("\n%s\n", failures ? "SOME TESTS FAILED" : "ALL TESTS PASSED");
  return failures ? 1 : 0;
}
