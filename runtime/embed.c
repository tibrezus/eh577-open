/* embed.c — EH577 deep-descriptor embedding runtime. See embed.h.
 *
 * Network (fixed shapes, must match training/model.py exactly):
 *   in 1x57x70  -> conv3x3 16  -> BN ReLU -> maxpool2  (16x57x70)
 *               -> conv3x3 32  -> BN ReLU -> maxpool2  (32x28x35)
 *               -> conv3x3 64  -> BN ReLU -> maxpool2  (64x14x17)
 *               -> conv3x3 128 -> BN ReLU             (128x7x8)
 *               -> global average pool -> linear 128x128 -> L2 normalize
 *
 * (H rows, W cols: torch MaxPool2d(2) floors 57->28->14->7 and 70->35->17->8.)
 *
 * Input frames are the driver's BACKGROUND-FLATTENED captures (same
 * poc_flatten() the BLPOC baseline uses), normalized to (v/255 - 0.5019)/0.29.
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 */
#include "embed.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* layer geometry (H = rows, W = cols) */
typedef struct
{
  int cin, cout, ih, iw, oh, ow;
} eh77_layer;

static const eh77_layer LAYERS[4] = {
  { 1,  16,  57, 70, 57, 70 },
  { 16, 32,  28, 35, 28, 35 },
  { 32, 64,  14, 17, 14, 17 },
  { 64, 128, 7,  8,  7,  8  },
};

#define EH77_HEADER_MAGIC "EH577EMBED1"
#define EH77_N_HEADER     22       /* magic line + 21 tensor lines */

struct eh77_embed
{
  float *w[4];                    /* conv weights [cout][cin][3][3] */
  float *bn_w[4], *bn_b[4], *bn_m[4], *bn_v[4];
  float *fc;                      /* [128][128] row-major */
  float *buf_a, *buf_b;           /* activation scratch */
};

/* export order (training/export.py): names and element counts, validated
 * exactly so a mismatched export fails loudly instead of scoring garbage */
static const char *EXPECT_NAME[] = {
  "conv1.weight",
  "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var",
  "conv2.weight",
  "bn2.weight", "bn2.bias", "bn2.running_mean", "bn2.running_var",
  "conv3.weight",
  "bn3.weight", "bn3.bias", "bn3.running_mean", "bn3.running_var",
  "conv4.weight",
  "bn4.weight", "bn4.bias", "bn4.running_mean", "bn4.running_var",
  "fc.weight",
};
static const int EXPECT_N[] = {
  16 * 1 * 3 * 3,
  16, 16, 16, 16,
  32 * 16 * 3 * 3,
  32, 32, 32, 32,
  64 * 32 * 3 * 3,
  64, 64, 64, 64,
  128 * 64 * 3 * 3,
  128, 128, 128, 128,
  128 * 128,
};
#define EH77_N_TENSORS (int) (sizeof EXPECT_N / sizeof EXPECT_N[0])

static const int CONV_N[4] = { 16 * 1 * 9, 32 * 16 * 9, 64 * 32 * 9, 128 * 64 * 9 };
static const int BN_N[4]   = { 16, 32, 64, 128 };

eh77_embed *
eh77_embed_load (const char *path)
{
  FILE *f = fopen (path, "rb");
  if (!f)
    return NULL;

  fseek (f, 0, SEEK_END);
  long len = ftell (f);
  fseek (f, 0, SEEK_SET);
  if (len < 128)
    { fclose (f); return NULL; }
  unsigned char *blob = malloc ((size_t) len);
  if (!blob || fread (blob, 1, (size_t) len, f) != (size_t) len)
    { free (blob); fclose (f); return NULL; }
  fclose (f);

  long zero = -1;
  for (long i = 0; i + 3 < len; i++)
    if (!blob[i] && !blob[i + 1] && !blob[i + 2] && !blob[i + 3])
      { zero = i; break; }
  if (zero < 0)
    { free (blob); return NULL; }

  char *hdr = malloc ((size_t) zero + 1);
  if (!hdr)
    { free (blob); return NULL; }
  memcpy (hdr, blob, (size_t) zero);
  hdr[zero] = 0;

  int want_total = 0;
  for (int i = 0; i < EH77_N_TENSORS; i++)
    want_total += EXPECT_N[i];

  int have_total = 0, fields = 0;
  for (char *line = hdr, *nl; line && *line; line = nl ? nl + 1 : NULL)
    {
      nl = strchr (line, '\n');
      if (nl)
        *nl = 0;
      if (!*line)
        continue;
      if (fields == 0)
        {
          if (strcmp (line, EH77_HEADER_MAGIC) != 0)
            { free (hdr); free (blob); return NULL; }
          fields = 1;
          continue;
        }
      if (fields > EH77_N_TENSORS)
        { free (hdr); free (blob); return NULL; }
      char name[64];
      int n = 0;
      if (sscanf (line, "%63s %d", name, &n) != 2
          || strcmp (name, EXPECT_NAME[fields - 1]) != 0
          || n != EXPECT_N[fields - 1])
        { free (hdr); free (blob); return NULL; }
      have_total += n;
      fields++;
    }
  free (hdr);

  if (fields != EH77_N_HEADER || have_total != want_total)
    { free (blob); return NULL; }

  const float *data = (const float *) (blob + zero + 4);
  if ((len - zero - 4) / (long) sizeof (float) < want_total)
    { free (blob); return NULL; }

  eh77_embed *m = calloc (1, sizeof *m);
  if (!m)
    { free (blob); return NULL; }

  long off = 0;
  for (int i = 0; i < 4; i++)
    {
      m->w[i] = malloc (sizeof (float) * (size_t) CONV_N[i]);
      memcpy (m->w[i], data + off, sizeof (float) * (size_t) CONV_N[i]);
      off += CONV_N[i];
      int c = BN_N[i];
      m->bn_w[i] = malloc (sizeof (float) * (size_t) c);
      m->bn_b[i] = malloc (sizeof (float) * (size_t) c);
      m->bn_m[i] = malloc (sizeof (float) * (size_t) c);
      m->bn_v[i] = malloc (sizeof (float) * (size_t) c);
      for (int ch = 0; ch < c; ch++)
        m->bn_w[i][ch] = data[off + ch];
      for (int ch = 0; ch < c; ch++)
        m->bn_b[i][ch] = data[off + c + ch];
      for (int ch = 0; ch < c; ch++)
        m->bn_m[i][ch] = data[off + 2 * c + ch];
      for (int ch = 0; ch < c; ch++)
        m->bn_v[i][ch] = data[off + 3 * c + ch];
      off += 4 * c;
    }
  m->fc = malloc (sizeof (float) * 128 * 128);
  memcpy (m->fc, data + off, sizeof (float) * 128 * 128);

  int maxsz = EH77_EMBED_H * EH77_EMBED_W;
  for (int i = 0; i < 4; i++)
    {
      int s = LAYERS[i].cout * LAYERS[i].oh * LAYERS[i].ow;
      if (s > maxsz)
        maxsz = s;
    }
  m->buf_a = malloc (sizeof (float) * (size_t) maxsz);
  m->buf_b = malloc (sizeof (float) * (size_t) maxsz);
  if (!m->buf_a || !m->buf_b)
    { eh77_embed_free (m); free (blob); return NULL; }

  free (blob);
  return m;
}

void
eh77_embed_free (eh77_embed *m)
{
  if (!m)
    return;
  for (int i = 0; i < 4; i++)
    {
      free (m->w[i]);
      free (m->bn_w[i]); free (m->bn_b[i]);
      free (m->bn_m[i]); free (m->bn_v[i]);
    }
  free (m->fc);
  free (m->buf_a);
  free (m->buf_b);
  free (m);
}

/* conv 3x3 pad 1 -> BN(eval, fused with ReLU) */
static void
conv_bn_relu (const eh77_embed *m, int li, const float *in, float *out)
{
  const eh77_layer *L = &LAYERS[li];
  const float *W = m->w[li];
  const int ih = L->ih, iw = L->iw, oh = L->oh, ow = L->ow;
  const int cin = L->cin, cout = L->cout;

  for (int co = 0; co < cout; co++)
    {
      const float *wp = W + (size_t) co * cin * 9;
      for (int oy = 0; oy < oh; oy++)
        for (int ox = 0; ox < ow; ox++)
          {
            float acc = 0.0f;
            for (int ci = 0; ci < cin; ci++)
              {
                const float *ip = in + (size_t) ci * ih * iw;
                const float *wk = wp + (size_t) ci * 9;
                for (int ky = 0; ky < 3; ky++)
                  {
                    int iy = oy + ky - 1;
                    if (iy < 0 || iy >= ih)
                      continue;
                    for (int kx = 0; kx < 3; kx++)
                      {
                        int ix = ox + kx - 1;
                        if (ix < 0 || ix >= iw)
                          continue;
                        acc += wk[ky * 3 + kx] * ip[iy * iw + ix];
                      }
                  }
              }
            out[((size_t) co * oh + oy) * ow + ox] = acc;
          }
    }

  const float eps = 1e-5f;
  for (int co = 0; co < cout; co++)
    {
      float k = m->bn_w[li][co] / sqrtf (m->bn_v[li][co] + eps);
      float b = m->bn_b[li][co] - m->bn_m[li][co] * k;
      float *plane = out + (size_t) co * oh * ow;
      for (int i = 0; i < oh * ow; i++)
        {
          float v = plane[i] * k + b;
          plane[i] = v > 0.0f ? v : 0.0f;
        }
    }
}

/* non-overlapping 2x2 max, floor dims (torch MaxPool2d(2) semantics) */
static void
pool2 (const float *in, float *out, int c, int ih, int iw)
{
  const int oh = ih / 2, ow = iw / 2;
  for (int ch = 0; ch < c; ch++)
    for (int y = 0; y < oh; y++)
      for (int x = 0; x < ow; x++)
        {
          const float *p = in + ((size_t) ch * ih + y * 2) * iw + x * 2;
          float t1 = p[0] > p[1] ? p[0] : p[1];
          float t2 = p[iw] > p[iw + 1] ? p[iw] : p[iw + 1];
          out[((size_t) ch * oh + y) * ow + x] = t1 > t2 ? t1 : t2;
        }
}

void
eh77_embed_run (const eh77_embed *m,
                const uint8_t frame[EH77_EMBED_H * EH77_EMBED_W],
                float out[EH77_EMBED_DIM])
{
  float *cur = m->buf_a;
  for (int i = 0; i < EH77_EMBED_H * EH77_EMBED_W; i++)
    cur[i] = (((float) frame[i] / 255.0f) - 0.5019f) / 0.29f;

  for (int li = 0; li < 4; li++)
    {
      const eh77_layer *L = &LAYERS[li];
      float *other = (cur == m->buf_a) ? m->buf_b : m->buf_a;
      conv_bn_relu (m, li, cur, other);
      cur = other;
      if (li < 3)
        {
          float *after = (cur == m->buf_a) ? m->buf_b : m->buf_a;
          pool2 (cur, after, L->cout, L->oh, L->ow);
          cur = after;
        }
    }

  /* global average pool over the final 128 planes */
  float gap[EH77_EMBED_DIM];
  const int plane = LAYERS[3].oh * LAYERS[3].ow;
  for (int c = 0; c < EH77_EMBED_DIM; c++)
    {
      float s = 0.0f;
      const float *p = cur + (size_t) c * plane;
      for (int i = 0; i < plane; i++)
        s += p[i];
      gap[c] = s / (float) plane;
    }

  float z[EH77_EMBED_DIM];
  for (int o = 0; o < EH77_EMBED_DIM; o++)
    {
      float s = 0.0f;
      const float *wp = m->fc + (size_t) o * EH77_EMBED_DIM;
      for (int i = 0; i < EH77_EMBED_DIM; i++)
        s += wp[i] * gap[i];
      z[o] = s;
    }

  float norm = 0.0f;
  for (int i = 0; i < EH77_EMBED_DIM; i++)
    norm += z[i] * z[i];
  norm = sqrtf (norm + 1e-12f);
  for (int i = 0; i < EH77_EMBED_DIM; i++)
    out[i] = z[i] / norm;
}
