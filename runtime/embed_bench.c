/* embed_bench.c — embedding timing + cosine self-consistency for CI.
 * usage: embed_bench <weights.bin> [iterations]
  *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 */
#include "embed.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int
main (int argc, char **argv)
{
  if (argc < 2)
    { fprintf (stderr, "usage: %s <weights.bin> [iters]\n", argv[0]); return 2; }
  int iters = argc > 2 ? atoi (argv[2]) : 20;

  eh77_embed *m = eh77_embed_load (argv[1]);
  if (!m)
    { fprintf (stderr, "load failed: %s\n", argv[1]); return 1; }

  /* deterministic pseudo-frame (no biometric content) */
  uint8_t frame[EH77_EMBED_H * EH77_EMBED_W];
  unsigned s = 12345;
  for (int i = 0; i < (int) sizeof frame; i++)
    { s = s * 1103515245u + 12345u; frame[i] = (uint8_t) (s >> 16); }

  float e0[EH77_EMBED_DIM], e1[EH77_EMBED_DIM];
  eh77_embed_run (m, frame, e0);
  eh77_embed_run (m, frame, e1);

  float dot = 0, n0 = 0, n1 = 0;
  for (int i = 0; i < EH77_EMBED_DIM; i++)
    { dot += e0[i] * e1[i]; n0 += e0[i] * e0[i]; n1 += e1[i] * e1[i]; }
  float cos = dot / (sqrtf (n0 * n1) + 1e-12f);
  if (cos < 0.9999f)
    { fprintf (stderr, "inconsistent embeddings (cos=%f)\n", cos); return 1; }

  struct timespec t0, t1;
  clock_gettime (CLOCK_MONOTONIC, &t0);
  for (int i = 0; i < iters; i++)
    eh77_embed_run (m, frame, e0);
  clock_gettime (CLOCK_MONOTONIC, &t1);
  double ms = ((t1.tv_sec - t0.tv_sec) * 1e3
               + (t1.tv_nsec - t0.tv_nsec) / 1e6) / iters;
  printf ("embed ok: cos=%.6f  %.2f ms/frame  dim=%d\n", cos, ms, EH77_EMBED_DIM);
  eh77_embed_free (m);
  return 0;
}
