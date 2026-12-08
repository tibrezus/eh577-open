/* capture_frames.c — standalone EH577 capture tool: corpus collection and
 * CI device smoke test. Does NOT need libfprint or the vendor engine.
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 * Protocol constants from eh577_init.h (Grant Garrison, LGPL-2.1-or-later).
 *
 * DEVICE SAFETY (applies here exactly as to the driver): the sensor is the
 * chassis power button and CANNOT be unplugged — never usb_reset() or
 * set_configuration(); only claim the interface and fully drain every IN
 * response, or the next command desyncs.
 *
 * PRIVACY: frames are biometric data. Corpus mode writes ONLY into
 * <out>/<label>/ (default captures/<label>/), which is .gitignore'd; a
 * pre-commit hook (tools/check-no-biometrics.sh) and a CI job both fail any
 * attempt to commit it. Nothing biometric ever leaves this machine.
 *
 * Usage:
 *   capture_frames smoke [--frames N]
 *       CI device probe: init + N grabs, no finger needed; reports drains.
 *
 *   capture_frames <finger>-s<session> [--count N] [--out DIR] [--novelty TH]
 *       Corpus capture: saves quality-gated finger frames as PGM into
 *       <out>/<label>/ plus a manifest.json. Label must be
 *       <finger>-s<session> (finger: [a-z0-9]+, session: [0-9]+), e.g.
 *       `index-s1`. Frames that fail the gate are counted, not saved.
 *       --novelty TH is the duplicate-suppression cosine described below
 *       (default 0.90; 0 keeps every quality-gated frame, as tool 0.2 did).
 *
 * Quality gate (corpus mode): a frame is kept when
 *   - it is a full 3990-byte grab (short reads = idle/no integration),
 *   - mean level in [15, 250] (dark-mode frames ok — std gate carries presence)  (finger on pad, not blown out),
 *   - stddev >= 12              (ridge texture present, not flat),
 *   - saturated pixels (< 250)  below 30% (no overexposure patches).
 *
 * Novelty gate (corpus mode, applied after the quality gate): keep the frame
 * only when cosine(frame, k) < --novelty for EVERY frame k already kept in
 * this session. A frame rejected by this gate alone is a near-copy of a
 * placement already recorded - reposition the press (or lift the finger) to
 * earn another corpus entry.
 *
 * Build:  cc -O2 -Wall -o capture_frames capture_frames.c -lusb-1.0 -lm
 * Access: needs the udev uaccess tag on 1c7a:0577 (seat user) or root.
 */
#include <libusb-1.0/libusb.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../driver/eh577_init.h"

#define TOOL_VERSION      "0.3"
#define BULK_TIMEOUT      5000
#define DRAIN_LEN         4096   /* >= max response (3990) so any IN drains fully */
#define GATE_MEAN_MIN     15
#define GATE_MEAN_MAX     250
#define GATE_STD_MIN      12.0
#define GATE_SAT_MAX_PCT  30.0
/* Corpus NOVELTY gate (new in 0.3): a frame is kept only when it differs from
 * EVERY frame already kept in this session by MORE than this cosine.
 * MEASURED on our own 360-frame corpus (tools/measure_press_independence.py):
 * at the gentle ~700 ms cadence a HELD finger yields frames at p50 +0.987
 * raw cosine, so 360 frames are only ~54 DISTINCT placements -- 54 kept at
 * 0.90, 48 at 0.75, 82 at 0.98 (the value is insensitive, the redundancy is
 * not). Frames inside one continuous press are near-duplicates of one
 * another, so "more frames" does NOT buy evidence for a matcher eval; this
 * gate makes the capture budget spend itself on DISTINCT presses instead of
 * silently storing 30 copies of one placement. 0 disables it (0.2 behaviour).
 * Cosine is on mean-subtracted raw pixels -- the space swept by
 * tools/measure_press_independence.py. */
#define NOVELTY_DEFAULT   0.90
#define MAX_NOVEL         512    /* kept frames compared against per session */

static libusb_device_handle *h = NULL;

static int
xfer_out (const uint8_t *data, int len)
{
  int sent = 0, r = libusb_bulk_transfer (h, EH577_EP_OUT, (uint8_t *) data, len,
                                          &sent, BULK_TIMEOUT);
  if (r != LIBUSB_SUCCESS || sent != len)
    {
      fprintf (stderr, "capture_frames: bulk OUT failed (%s, sent %d/%d)\n",
               libusb_error_name (r), sent, len);
      return -1;
    }
  return 0;
}

/* send command + fully drain the IN response; returns drained length */
static int
cmd (const uint8_t *data, int len, uint8_t *resp, int resp_max)
{
  if (xfer_out (data, len) != 0)
    return -1;
  int got = 0, r = libusb_bulk_transfer (h, EH577_EP_IN, resp, resp_max,
                                         &got, BULK_TIMEOUT);
  if (r != LIBUSB_SUCCESS)
    {
      fprintf (stderr, "capture_frames: bulk IN failed (%s)\n",
               libusb_error_name (r));
      return -1;
    }
  return got;
}

static void
frame_stats (const uint8_t *f, double *mean, double *std, double *sat_pct)
{
  long sum = 0;
  long sat = 0;
  for (int i = 0; i < EH577_FRAME_LEN; i++)
    {
      sum += f[i];
      if (f[i] >= 250) sat++;
    }
  *mean = sum / (double) EH577_FRAME_LEN;
  double var = 0;
  for (int i = 0; i < EH577_FRAME_LEN; i++)
    {
      double d = f[i] - *mean;
      var += d * d;
    }
  *std = sqrt (var / EH577_FRAME_LEN);
  *sat_pct = 100.0 * sat / EH577_FRAME_LEN;
}

static int
unit_frame (const uint8_t *f, float *out)
{
  /* mean-subtract, then L2-normalise: dot() of two of these IS the cosine used
   * by the novelty gate and swept by tools/measure_press_independence.py. */
  long sum = 0;
  for (int i = 0; i < EH577_FRAME_LEN; i++)
    sum += f[i];
  double mean = sum / (double) EH577_FRAME_LEN;
  double norm = 0;
  for (int i = 0; i < EH577_FRAME_LEN; i++)
    {
      double d = f[i] - mean;
      out[i] = (float) d;
      norm += d * d;
    }
  if (norm < 1e-9)
    return -1;                         /* flat frame: no direction to compare */
  float inv = (float) (1.0 / sqrt (norm));
  for (int i = 0; i < EH577_FRAME_LEN; i++)
    out[i] *= inv;
  return 0;
}

static int
mkdir_p (const char *path)
{
  char tmp[512];
  snprintf (tmp, sizeof tmp, "%s", path);
  for (char *p = tmp + 1; *p; p++)
    if (*p == '/')
      {
        *p = 0;
        if (mkdir (tmp, 0755) != 0 && errno != EEXIST)
          return -1;
        *p = '/';
      }
  return mkdir (tmp, 0755) == 0 || errno == EEXIST ? 0 : -1;
}

static int
save_pgm (const char *dir, const char *label, int seq, const uint8_t *frame)
{
  char path[640];
  snprintf (path, sizeof path, "%s/%s_%03d.pgm", dir, label, seq);
  FILE *f = fopen (path, "wb");
  if (!f)
    {
      perror (path);
      return -1;
    }
  fprintf (f, "P5\n%d %d\n255\n", EH577_FRAME_W, EH577_FRAME_H);
  fwrite (frame, 1, EH577_FRAME_LEN, f);
  fclose (f);
  return 0;
}

static int
valid_corpus_label (const char *s, char *finger, size_t finger_sz, int *session)
{
  const char *dash = strchr (s, '-');
  if (!dash || dash == s)
    return -1;
  size_t flen = (size_t) (dash - s);
  if (flen + 3 > strlen (s) || strncmp (dash, "-s", 2) != 0)
    return -1;
  const char *sess = dash + 2;
  if (*sess == 0)
    return -1;
  for (size_t i = 0; i < flen; i++)
    if (!isalnum ((unsigned char) s[i]))
      return -1;
  for (const char *p = sess; *p; p++)
    if (!isdigit ((unsigned char) *p))
      return -1;
  if (flen >= finger_sz)
    flen = finger_sz - 1;
  memcpy (finger, s, flen);
  finger[flen] = 0;
  *session = atoi (sess);
  return 0;
}

static uint8_t resp[DRAIN_LEN];

static int
init_device (void)
{
  for (size_t i = 0; i < sizeof EH577_INIT / sizeof EH577_INIT[0]; i++)
    {
      int got = cmd (EH577_INIT[i].cmd, EH577_INIT[i].len, resp, sizeof resp);
      if (got < 0)
        return -1;
    }
  return 0;
}

static int
grab_frame (uint8_t *frame, int *full)
{
  if (cmd (EH577_ARM,    sizeof EH577_ARM,    resp, sizeof resp) < 0) return -1;
  if (cmd (EH577_STATUS, sizeof EH577_STATUS, resp, sizeof resp) < 0) return -1;
  usleep (100 * 1000);   /* let the sensor integrate */
  int got = cmd (EH577_GRAB, sizeof EH577_GRAB, resp, sizeof resp);
  if (got < 0) return -1;
  if (cmd (EH577_DISARM, sizeof EH577_DISARM, resp, sizeof resp) < 0) return -1;
  *full = got >= EH577_FRAME_LEN;
  if (*full)
    memcpy (frame, resp, EH577_FRAME_LEN);
  return 0;
}

static int
open_device (void)
{
  int r = libusb_init (NULL);
  if (r != LIBUSB_SUCCESS)
    return -1;
  h = libusb_open_device_with_vid_pid (NULL, 0x1c7a, 0x0577);
  if (!h)
    {
      fprintf (stderr, "capture_frames: EH577 (1c7a:0577) not found "
               "(or no usb access — uaccess tag only covers the seat user)\n");
      return -1;
    }
  /* claim only — NEVER reset / set_configuration (wedges the power button) */
  if (libusb_claim_interface (h, 0) != LIBUSB_SUCCESS)
    {
      fprintf (stderr, "capture_frames: claim failed (device busy? stop fprintd)\n");
      return -1;
    }
  return 0;
}

static int
run_smoke (int want)
{
  uint8_t frame[EH577_FRAME_LEN];
  int full, got_frames = 0, idle = 0;
  for (int i = 0; i < want * 8 && got_frames < want; i++)
    {
      if (grab_frame (frame, &full) != 0)
        return 4;
      if (full)
        got_frames++;
      else
        {
          idle++;
          usleep (700 * 1000);   /* gentle cadence */
        }
    }
  printf ("==> done: %d well-formed frames drained, %d idle polls\n",
          got_frames, idle);
  if (got_frames == 0)
    {
      fprintf (stderr, "smoke FAIL: no well-formed frame drained\n");
      return 6;
    }
  printf ("smoke PASS: USB path + init + frame drain healthy\n");
  return 0;
}

static int
run_corpus (const char *label, const char *outdir, int want,
            double novelty, const char *finger, int session)
{
  char dir[512];
  snprintf (dir, sizeof dir, "%s/%s", outdir, label);
  if (mkdir_p (dir) != 0)
    {
      perror (dir);
      return 5;
    }

  uint8_t frame[EH577_FRAME_LEN];
  /* kept frames, L2-normalised, for the novelty gate. 512 x 3990 floats = 8
   * MB: the tool runs once per session, so it is a per-process cost, not a
   * daemon one. */
  static float kept[MAX_NOVEL][EH577_FRAME_LEN];
  static float cand[EH577_FRAME_LEN];
  int saved = 0, rejected = 0, dup = 0, idle = 0, full;
  double mean_min = 1e9, mean_max = -1e9;

  printf ("==> corpus '%s' -> %s (want %d gated frames, novelty %.2f)\n",
          label, dir, want, novelty);
  /* polls: a novel frame needs a DIFFERENT press, so the budget is larger
   * than pre-0.3 (want*20): a steady held finger earns only ~1 novel frame,
   * and exhausting polls means "reposition more", not "poll faster". */
  for (int i = 0; i < want * 60 && saved < want; i++)
    {
      if (grab_frame (frame, &full) != 0)
        return 4;
      if (!full)
        {
          idle++;
          usleep (700 * 1000);   /* gentle cadence */
          continue;
        }
      double mean, std, sat;
      frame_stats (frame, &mean, &std, &sat);
      if (mean < GATE_MEAN_MIN || mean > GATE_MEAN_MAX
          || std < GATE_STD_MIN || sat > GATE_SAT_MAX_PCT)
        {
          rejected++;
          printf ("    reject: mean=%.0f std=%.1f sat=%.1f%%\n", mean, std, sat);
          usleep (700 * 1000);
          continue;
        }
      if (novelty > 0.0 && unit_frame (frame, cand) == 0)
        {
          double best = -1.0;
          int best_k = -1;
          for (int k = 0; k < saved && k < MAX_NOVEL; k++)
            {
              double d = 0;
              for (int p = 0; p < EH577_FRAME_LEN; p++)
                d += (double) cand[p] * kept[k][p];
              if (d > best)
                {
                  best = d;
                  best_k = k;
                }
            }
          if (best >= novelty)
            {
              dup++;
              printf ("    dup: cos %.3f >= %.2f vs kept #%d — reposition or "
                      "lift the finger\n",
                      best, novelty, best_k);
              usleep (700 * 1000);
              continue;
            }
        }
      if (saved < MAX_NOVEL)
        memcpy (kept[saved], cand, EH577_FRAME_LEN * sizeof (float));
      if (mean < mean_min) mean_min = mean;
      if (mean > mean_max) mean_max = mean;
      if (save_pgm (dir, label, saved, frame) != 0)
        return 5;
      saved++;
      printf ("    keep #%02d: mean=%.0f std=%.1f sat=%.1f%%\n",
              saved - 1, mean, std, sat);
      fflush (stdout);
    }

  /* manifest — metadata only (no biometric content), but it lives inside the
   * gitignored corpus dir by policy: NOTHING under captures/ is committed. */
  char now[32];
  time_t t = time (NULL);
  strftime (now, sizeof now, "%Y-%m-%dT%H:%M:%S%z", localtime (&t));
  char mpath[640];
  snprintf (mpath, sizeof mpath, "%s/manifest.json", dir);
  FILE *mf = fopen (mpath, "w");
  if (mf)
    {
      fprintf (mf,
               "{\n"
               "  \"tool\": \"capture_frames %s\",\n"
               "  \"device\": \"1c7a:0577\",\n"
               "  \"finger\": \"%s\",\n"
               "  \"session\": %d,\n"
               "  \"frames\": %d,\n"
               "  \"rejected\": %d,\n"
               "  \"novelty_rejected\": %d,\n"
               "  \"idle_polls\": %d,\n"
               "  \"mean_range\": [%.0f, %.0f],\n"
               "  \"gate\": {\"mean\": [%d, %d], \"std_min\": %.0f, \"sat_max_pct\": %.0f, \"novelty\": %.2f},\n"
               "  \"created\": \"%s\"\n"
               "}\n",
               TOOL_VERSION, finger, session, saved, rejected, dup, idle,
               mean_min, mean_max,
               GATE_MEAN_MIN, GATE_MEAN_MAX, GATE_STD_MIN, GATE_SAT_MAX_PCT,
               novelty, now);
      fclose (mf);
    }
  else
    perror (mpath);

  printf ("==> done: %d saved, %d quality-rejected, %d novelty-rejected, "
          "%d idle polls -> %s%s\n",
          saved, rejected, dup, idle, dir, mf ? " (+manifest.json)" : "");
  if (saved < want)
    {
      fprintf (stderr, "only %d/%d gated+novel frames captured — hold steady, "
               "then reposition or lift the finger between keeps (novelty %.2f "
               "suppresses near-copies of one press; --novelty 0 restores 0.2 "
               "behaviour)\n", saved, want, novelty);
      return 7;
    }
  return 0;
}

int
main (int argc, char **argv)
{
  const char *mode = argc > 1 ? argv[1] : NULL;
  int want = 40;
  const char *outdir = "captures";
  double novelty = NOVELTY_DEFAULT;

  if (!mode || strcmp (mode, "-h") == 0 || strcmp (mode, "--help") == 0)
    {
      fprintf (stderr,
               "usage:\n"
               "  capture_frames smoke [--frames N]\n"
               "  capture_frames <finger>-s<session> [--count N] [--out DIR] "
               "[--novelty TH]\n");
      return 1;
    }

  for (int i = 2; i < argc - 1; i++)
    {
      if (strcmp (argv[i], "--frames") == 0 || strcmp (argv[i], "--count") == 0)
        want = atoi (argv[i + 1]);
      else if (strcmp (argv[i], "--out") == 0)
        outdir = argv[i + 1];
      else if (strcmp (argv[i], "--novelty") == 0)
        novelty = atof (argv[i + 1]);
    }
  if (want < 1) want = 1;
  if (want > 500) want = 500;
  if (novelty < 0.0) novelty = 0.0;
  if (novelty > 1.0) novelty = 1.0;

  char finger[64];
  int session = 0;
  if (strcmp (mode, "smoke") != 0
      && valid_corpus_label (mode, finger, sizeof finger, &session) != 0)
    {
      fprintf (stderr, "capture_frames: label must be <finger>-s<session> "
               "(e.g. index-s1), got '%s'\n", mode);
      return 1;
    }

  if (open_device () != 0)
    return 2;
  printf ("==> EH577 opened, sending %zu-command init\n",
          sizeof EH577_INIT / sizeof EH577_INIT[0]);
  if (init_device () != 0)
    return 3;
  printf ("==> init OK\n");

  int rc = strcmp (mode, "smoke") == 0
           ? run_smoke (want)
           : run_corpus (mode, outdir, want, novelty, finger, session);

  libusb_release_interface (h, 0);
  libusb_close (h);
  libusb_exit (NULL);
  return rc;
}
