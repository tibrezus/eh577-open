/* embed_dump.c — print the embedding of PGM frames, one vector per line.
 * usage: embed_dump <weights.bin> <frame.pgm> [frame.pgm ...]
  *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 */
#include "embed.h"

#include <stdio.h>
#include <stdlib.h>

/* reads P5 PGM, requires 70x57, maxval 255 */
static int
load_pgm (const char *path, uint8_t img[EH77_EMBED_H * EH77_EMBED_W])
{
  FILE *f = fopen (path, "rb");
  if (!f)
    return -1;
  char magic[3] = { 0 };
  int w = 0, h = 0, maxv = 0, field = 0, c;
  if (fread (magic, 1, 2, f) != 2 || magic[0] != 'P' || magic[1] != '5')
    { fclose (f); return -1; }
  while (field < 3)
    {
      c = fgetc (f);
      if (c == '#')
        { while ((c = fgetc (f)) != '\n' && c != EOF); continue; }
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
        continue;
      if (c == EOF)
        { fclose (f); return -1; }
      ungetc (c, f);
      int *dst = field == 0 ? &w : field == 1 ? &h : &maxv;
      if (fscanf (f, "%d", dst) != 1)
        { fclose (f); return -1; }
      field++;
    }
  if (w != EH77_EMBED_W || h != EH77_EMBED_H || maxv != 255)
    { fclose (f); return -1; }
  if (fread (img, 1, EH77_EMBED_H * EH77_EMBED_W, f)
      != EH77_EMBED_H * EH77_EMBED_W)
    { fclose (f); return -1; }
  fclose (f);
  return 0;
}

int
main (int argc, char **argv)
{
  if (argc < 3)
    { fprintf (stderr, "usage: %s <weights.bin> <frame.pgm>...\n", argv[0]); return 2; }
  eh77_embed *m = eh77_embed_load (argv[1]);
  if (!m)
    { fprintf (stderr, "load failed: %s\n", argv[1]); return 1; }

  uint8_t frame[EH77_EMBED_H * EH77_EMBED_W];
  float e[EH77_EMBED_DIM];
  for (int a = 2; a < argc; a++)
    {
      if (load_pgm (argv[a], frame) != 0)
        { fprintf (stderr, "bad pgm: %s\n", argv[a]); return 1; }
/* Frames must already be background-flattened (what the driver stores);
 * the runtime takes them as-is. */
      eh77_embed_run (m, frame, e);
      for (int i = 0; i < EH77_EMBED_DIM; i++)
        printf (i ? " %.8f" : "%.8f", e[i]);
      printf ("\n");
    }
  eh77_embed_free (m);
  return 0;
}
