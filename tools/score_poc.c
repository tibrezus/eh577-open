/* score_poc.c — BLPOC pair scorer for corpus evaluation.
 *
 * Reads "<pgm> <pgm>" lines on stdin, writes one BLPOC peak per pair on
 * stdout (same order). Uses the driver's exact matcher path: poc_flatten
 * (unless --no-flatten), poc_prepare, poc_gallery_best rotation search,
 * EH577_OPEN_BAND band radius. Frames are cached by path so repeated
 * partners cost one table lookup.
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later. No vendor code.
 */
#include "poc_match.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_PATH 512
#define CACHE_MAX 4096

typedef struct
{
  char path[MAX_PATH];
  poc_spectrum spec;
  uint8_t flat[POC_W * POC_H];
} cache_entry;

static cache_entry cache[CACHE_MAX];
static int cache_n = 0;

static int
band_radius (void)
{
  const char *v = getenv ("EH577_OPEN_BAND");
  int b = v ? atoi (v) : 48;
  if (b < 1) b = 1;
  if (b > POC_PAD / 2) b = POC_PAD / 2;
  return b;
}

static const int rots_default[] = { -18, -12, -6, 0, 6, 12, 18 };

/* Load a PGM (P5, maxval <= 255) and require the sensor geometry. */
static int
load_pgm (const char *path, uint8_t img[POC_W * POC_H])
{
  FILE *f = fopen (path, "rb");
  if (!f)
    return -1;

  char magic[3] = { 0 };
  int c, w = 0, h = 0, maxv = 0, field = 0;
  if (fread (magic, 1, 2, f) != 2 || magic[0] != 'P' || magic[1] != '5')
    { fclose (f); return -1; }

  while (field < 3)
    {
      c = fgetc (f);
      if (c == '#')
        {                                   /* comment runs to end of line */
          while ((c = fgetc (f)) != '\n' && c != EOF)
            ;
          continue;
        }
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        continue;
      if (c == EOF)
        { fclose (f); return -1; }
      ungetc (c, f);
      if (field == 0) { if (fscanf (f, "%d", &w) != 1)    { fclose (f); return -1; } }
      if (field == 1) { if (fscanf (f, "%d", &h) != 1)    { fclose (f); return -1; } }
      if (field == 2) { if (fscanf (f, "%d", &maxv) != 1) { fclose (f); return -1; } }
      field++;
    }

  if (w != POC_W || h != POC_H || maxv < 1 || maxv > 255)
    { fclose (f); return -1; }
  if (fread (img, 1, POC_W * POC_H, f) != POC_W * POC_H)
    { fclose (f); return -1; }
  fclose (f);
  return 0;
}

/* Cached prepare+flatten for one path. Returns NULL on load failure. */
static cache_entry *
entry_for (const char *path, int flatten)
{
  for (int i = 0; i < cache_n; i++)
    if (strcmp (cache[i].path, path) == 0)
      return &cache[i];

  if (cache_n >= CACHE_MAX)
    return NULL;

  uint8_t raw[POC_W * POC_H];
  if (load_pgm (path, raw) != 0)
    return NULL;

  cache_entry *e = &cache[cache_n++];
  snprintf (e->path, MAX_PATH, "%s", path);
  if (flatten)
    poc_flatten (raw, e->flat);
  else
    memcpy (e->flat, raw, POC_W * POC_H);
  poc_prepare (e->flat, &e->spec);
  return e;
}

int
main (int argc, char **argv)
{
  int flatten = 1;
  for (int i = 1; i < argc; i++)
    if (strcmp (argv[i], "--no-flatten") == 0)
      flatten = 0;
    else if (strcmp (argv[i], "--help") == 0)
      {
        fprintf (stderr,
                 "usage: score_poc [--no-flatten] < pairs.txt > peaks.txt\n"
                 "  stdin:  \"<pgm> <pgm>\" per line (70x57 P5)\n"
                 "  stdout: one BLPOC peak per pair, same order\n");
        return 0;
      }

  int band = band_radius ();
  char line[2 * MAX_PATH];
  while (fgets (line, sizeof line, stdin))
    {
      char a[MAX_PATH], b[MAX_PATH];
      if (sscanf (line, "%511s %511s", a, b) != 2)
        { printf ("nan\n"); fflush (stdout); continue; }

      cache_entry *ea = entry_for (a, flatten);
      cache_entry *eb = entry_for (b, flatten);
      if (!ea || !eb)
        { printf ("nan\n"); fflush (stdout); continue; }

      /* matcher-equivalent score: probe ea against gallery {eb}, rotation search */
      double peak = poc_gallery_best (&eb->spec, 1, ea->flat,
                                      band, rots_default, 7);
      printf ("%.6f\n", peak);
      fflush (stdout);
    }
  return 0;
}
