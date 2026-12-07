/* embed.h — EH577 deep-descriptor embedding runtime (no deps, C11).
 *
 * Runs the 4-conv embedding exported by training/export.py directly from
 * its fp32 weight blob. Fixed shapes, plain ops — this file IS the
 * deployment runtime for the deep matcher backend.
 *
 * Copyright (C) 2026 Tiberiu Rezus — LGPL-2.1-or-later.
 */
#ifndef EH577_EMBED_H
#define EH577_EMBED_H
#include <stdint.h>

#define EH77_EMBED_W   70
#define EH77_EMBED_H   57
#define EH77_EMBED_DIM 128

typedef struct eh77_embed eh77_embed;

/* Load weights from an .f32.bin file produced by training/export.py.
 * Returns NULL on any format/shape mismatch. */
eh77_embed *eh77_embed_load (const char *path);

/* Free a loaded model. */
void eh77_embed_free (eh77_embed *m);

/* Compute the L2-normalized embedding of one flattened 57x70 frame.
 * out must hold EH77_EMBED_DIM floats. Score two embeddings with a
 * plain dot product (cosine similarity). */
void eh77_embed_run (const eh77_embed *m, const uint8_t frame[EH77_EMBED_H*EH77_EMBED_W],
                     float out[EH77_EMBED_DIM]);

#endif
