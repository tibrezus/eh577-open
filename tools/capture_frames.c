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
 * Usage:
 *   capture_frames smoke [--frames N]     CI device probe: init + N grabs,
 *                                         no finger needed; reports frame means.
 *   capture_frames <label> [--count N] [--out DIR]
 *                                         corpus: save finger-present frames as
 *                                         DIR/<label>_<seq>.pgm (P5 70x57).
 *
 * Build:  cc -O2 -Wall -o capture_frames capture_frames.c -lusb-1.0
 * Access: needs the udev uaccess tag on 1c7a:0577 (seat user) or root.
 */
#include <libusb-1.0/libusb.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../driver/eh577_init.h"

#define BULK_TIMEOUT 5000
#define DRAIN_LEN    4096   /* >= max response (3990) so any IN drains fully */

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

static long
frame_mean (const uint8_t *f)
{
  long s = 0;
  for (int i = 0; i < EH577_FRAME_LEN; i++) s += f[i];
  return s / EH577_FRAME_LEN;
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
grab_frame (uint8_t *frame)
{
  if (cmd (EH577_ARM,    sizeof EH577_ARM,    resp, sizeof resp) < 0) return -1;
  if (cmd (EH577_STATUS, sizeof EH577_STATUS, resp, sizeof resp) < 0) return -1;
  usleep (100 * 1000);   /* let the sensor integrate */
  int got = cmd (EH577_GRAB, sizeof EH577_GRAB, resp, sizeof resp);
  if (got < 0) return -1;
  if (cmd (EH577_DISARM, sizeof EH577_DISARM, resp, sizeof resp) < 0) return -1;
  if (got < EH577_FRAME_LEN)
    return 0;   /* short read: no-finger idle response, still drained */
  memcpy (frame, resp, EH577_FRAME_LEN);
  return 1;
}

static int
save_pgm (const char *dir, const char *label, int seq, const uint8_t *frame)
{
  char path[512];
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

int
main (int argc, char **argv)
{
  const char *mode = argc > 1 ? argv[1] : "smoke";
  int want = 3, is_smoke = 0;
  const char *label = "frame", *outdir = "captures";

  if (strcmp (mode, "smoke") == 0)
    is_smoke = 1;
  else
    label = mode;

  for (int i = 2; i < argc - 1; i++)
    {
      if (strcmp (argv[i], "--frames") == 0 || strcmp (argv[i], "--count") == 0)
        want = atoi (argv[i + 1]);
      else if (strcmp (argv[i], "--out") == 0)
        outdir = argv[i + 1];
    }
  if (want < 1) want = 1;
  if (want > 500) want = 500;

  if (open_device () != 0)
    return 2;
  printf ("==> EH577 opened, sending %zu-command init\n",
          sizeof EH577_INIT / sizeof EH577_INIT[0]);
  if (init_device () != 0)
    return 3;
  printf ("==> init OK\n");

  uint8_t frame[EH577_FRAME_LEN];
  int saved = 0, idle = 0, max_mean = 0;

  for (int i = 0; i < want * 8 && saved < want; i++)
    {
      int r = grab_frame (frame);
      if (r < 0)
        return 4;
      long mean = (r == 1) ? frame_mean (frame) : 0;
      if (mean > max_mean) max_mean = mean;
      if (r == 1)
        {
          printf ("    frame mean=%ld\n", mean);
          if (is_smoke)
            saved++;   /* smoke counts ANY well-formed frame */
          else if (mean > 150)
            {
              if (save_pgm (outdir, label, saved, frame) != 0)
                return 5;
              saved++;
            }
        }
      else
        {
          idle++;
          usleep (700 * 1000);   /* gentle cadence: don't burn the analog arm */
        }
    }

  libusb_release_interface (h, 0);
  libusb_close (h);
  libusb_exit (NULL);

  printf ("==> done: %d frames saved, %d idle polls, max mean %ld\n",
          saved, idle, max_mean);
  if (is_smoke)
    {
      if (saved == 0)
        {
          fprintf (stderr, "smoke FAIL: no well-formed frame drained\n");
          return 6;
        }
      printf ("smoke PASS: USB path + init + frame drain healthy\n");
    }
  else if (saved < want)
    {
      fprintf (stderr, "only %d/%d finger frames captured\n", saved, want);
      return 7;
    }
  return 0;
}
