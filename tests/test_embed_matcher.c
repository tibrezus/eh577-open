/* test_embed_matcher.c — device-free unit tests for the deep-descriptor
 * backend (matcher_embed.c + runtime/embed.c + poc_match.c).
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 *
 * Weights come from a SYNTHETIC blob (runtime/make_synth_weights.py): exact
 * export layout, random values. Random weights make the network COLLAPSE
 * (every input maps to the same unit vector, so any pair scores cos 1.0
 * — verified: 1.0000 for unrelated frames). Every assertion below is therefore
 * chosen to hold regardless of collapse, and asserts backend MECHANICS only:
 * fail-closed on missing weights, presence gate, gallery cap and blob layout
 * (version 2, count, length), duplicate/threshold plumbing at explicit env
 * thresholds, malformed-blob rejection, and runtime determinism + unit norm.
 * Semantic FAR/FRR requires a trained model and a real corpus — that is what
 * training/eval_real.py measures, never CI.
 *
 * Build+run via tests/run.sh (also wired into CI).
 */
#include "eh577_matcher.h"
#include "embed.h"
#include "poc_match.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W           POC_W
#define H           POC_H
#define NFRAMES     (W * H)
/* mirrors EH577_OPEN_ENROLL_FRAMES in both matcher backends (not in the
 * public header; if that cap changes, this test must change with it) */
#define ENROLL_CAP  8

static int failures = 0;

static void
check (int cond, const char *name)
{
  printf ("%s %s\n", cond ? "PASS" : "FAIL", name);
  if (!cond)
    failures++;
}

/* deterministic pseudo-frame; broadband enough to pass the presence gate
 * (mean > 150) without resembling any real print. */
static void
mk_frame (uint8_t *img, unsigned seed, int bright)
{
  unsigned s = seed ? seed : 1;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        s = s * 1103515245u + 12345u;
        int v = bright + 40 * ((x / 5 + y / 4) % 2);
        img[y * W + x] = (uint8_t) (v + (int) (s >> 16) % 21 - 10);
      }
}

int
main (int argc, char **argv)
{
  static uint8_t frame_a[NFRAMES], frame_b[NFRAMES];
  static uint8_t gallery_src[ENROLL_CAP][NFRAMES];

  /* Weights load exactly once per process (and a failed load is cached —
   * deliberate: no per-verify stat storms). So the two halves of this
   * suite run in SEPARATE processes; tests/run.sh invokes both modes.
   * mode "no-weights": the whole backend must refuse, never guess. */
  if (argc > 1 && !strcmp (argv[1], "no-weights"))
    {
      /* point at a path that cannot exist, so the assertion does not depend
       * on whether weights happen to be installed at the default location */
      setenv ("EH577_OPEN_MODEL", "/nonexistent-eh577/embed.f32.bin", 1);
      eh577_matcher_enroll_begin ();
      static uint8_t probe[NFRAMES];
      check (eh577_matcher_enroll_update (probe) == -1,
             "enroll fails closed without weights");
      uint8_t *dummy = NULL;
      size_t dlen = 0;
      check (eh577_matcher_enroll_commit (&dummy, &dlen) == -1,
             "commit fails closed without weights");
      check (eh577_matcher_verify ((const uint8_t *) "EH77\x02\x01\x00\x00",
                                   8 + NFRAMES, probe) == -1,
             "verify fails closed without weights");
      printf ("%d failure(s)\n", failures);
      return failures ? 1 : 0;
    }

  /* --- weights present (synthetic): full mechanics path ---------- */
  const char *w = getenv ("EH577_TEST_MODEL");
  if (!w)
    {
      printf ("SKIP EH577_TEST_MODEL not set (synthetic weights required)\n");
      printf ("%d failure(s)\n", failures);
      return failures ? 1 : 0;
    }
  setenv ("EH577_OPEN_MODEL", w, 1);

  mk_frame (frame_a, 777, 170);
  mk_frame (frame_b, 991, 170);
  check (poc_finger_present (frame_a), "presence gate accepts lit frame");

  /* presence gate: a dark frame is rejected outright */
  static uint8_t dark[NFRAMES];
  memset (dark, 20, sizeof dark);
  eh577_matcher_enroll_begin ();
  check (eh577_matcher_enroll_update (dark) == 2, "enroll rejects no-finger frame");

  /* enroll: with DUP_TH above the reachable range, 8 distinct placements
   * must all be accepted (tests cap + count, not learned separation —
   * random weights collapse, so a default DUP_TH would reject them all) */
  eh577_matcher_enroll_begin ();

  /* 1. first 7 distinct placements fold in (DUP_TH 1.01 keeps the gate open
   * under collapsed weights; learned separation is not tested here) */
  setenv ("EH577_EMBED_DUP_TH", "1.01", 1);
  int seven = 1;
  for (int i = 0; i < ENROLL_CAP - 1; i++)
    {
      mk_frame (gallery_src[i], 1000 + 37 * i, 170);
      if (eh577_matcher_enroll_update (gallery_src[i]) != 1)
        seven = 0;
    }
  check (seven, "enroll folds 7 distinct placements");

  /* 2. duplicate gate: re-submit a frame that IS stored -> identical input
   * scores cos exactly 1.0, so DUP_TH 0.95 must reject it */
  setenv ("EH577_EMBED_DUP_TH", "0.95", 1);
  check (eh577_matcher_enroll_update (gallery_src[0]) == 2,
         "enroll rejects a duplicate frame at DUP_TH 0.95");

  /* 3. gallery cap: the 8th distinct placement fills it and says COMPLETE */
  setenv ("EH577_EMBED_DUP_TH", "1.01", 1);
  mk_frame (gallery_src[7], 1000 + 37 * 7, 170);
  check (eh577_matcher_enroll_update (gallery_src[7]) == 0,
         "8th placement completes enrollment");
  unsetenv ("EH577_EMBED_DUP_TH");

  /* blob round-trip */
  uint8_t *blob = NULL;
  size_t blen = 0;
  check (eh577_matcher_enroll_commit (&blob, &blen) == 0, "commit succeeds");
  check (blob && blen == 8 + ENROLL_CAP * NFRAMES, "blob length matches 8 frames");
  check (blob && blob[0] == 'E' && blob[1] == 'H' &&
         blob[2] == '7' && blob[3] == '7', "blob magic");
  check (blob && blob[4] == 2, "blob version 2 (embed backend)");
  check (blob && blob[5] == ENROLL_CAP, "blob gallery count");

  /* self-match of a frame that IS stored: cos exactly 1.0 */
  setenv ("EH577_EMBED_MATCH_TH", "0.99", 1);
  check (eh577_matcher_verify (blob, blen, gallery_src[0]) == 1,
         "verify matches a stored frame (cos 1.0)");

  /* threshold plumbing, not semantics: impossible thresholds must bracket
   * every possible cosine. */
  setenv ("EH577_EMBED_MATCH_TH", "1.5", 1);
  check (eh577_matcher_verify (blob, blen, frame_b) == 0,
         "threshold above 1.0 never matches");
  setenv ("EH577_EMBED_MATCH_TH", "-1.5", 1);
  check (eh577_matcher_verify (blob, blen, frame_b) == 1,
         "threshold below -1 always matches");

  /* malformed blobs */
  check (eh577_matcher_verify (blob, 40, frame_b) == -1, "short blob rejected");
  blob[4] = 3;
  check (eh577_matcher_verify (blob, blen, frame_b) == -1,
         "unknown blob version rejected");
  blob[4] = 2;
  blob[5] = ENROLL_CAP + 1;
  check (eh577_matcher_verify (blob, blen, frame_b) == -1,
         "gallery count above cap rejected");
  free (blob);

  printf ("%d failure(s)\n", failures);
  return failures ? 1 : 0;
}
