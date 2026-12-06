/* eh577_matcher.h — pluggable matcher API for the open EH577 driver.
 *
 * Self-authored (Tiberiu Rezus, 2026), LGPL-2.1-or-later. This replaces the
 * vendor engine seam (eg_engine.h / ft_engine_*) with an open interface so
 * matcher backends can be swapped without touching the capture driver.
 *
 * Contract mirrors the vendor wrapper 1:1 (single device, global matcher
 * state, same return codes), so the driver diff stays minimal:
 *
 *   enroll:  eh577_matcher_enroll_begin()
 *            eh577_matcher_enroll_update(frame)   per captured frame
 *            eh577_matcher_enroll_commit(&blob, &len)
 *   verify:  eh577_matcher_verify(blob, len, frame)
 *
 * `frame` is always a raw 70x57 8bpp capture (EH577_FRAME_LEN bytes).
 * The template blob is opaque, malloc'd, versioned, and stored via the
 * standard libfprint FpPrint "fpi-data" channel.
 */
#ifndef EH577_MATCHER_H
#define EH577_MATCHER_H

#include <stddef.h>
#include <stdint.h>

/* Begin an enrollment session. Clears any pending enroll state. */
void eh577_matcher_enroll_begin (void);

/* Feed one raw frame into the active enrollment.
 * Returns: 0 = enrollment COMPLETE (commit is ready),
 *          1 = frame folded, need more samples,
 *          2 = frame rejected (duplicate of stored position / low quality). */
int eh577_matcher_enroll_update (const uint8_t *frame);

/* Finalize the enrollment. On success *out / *outlen receive a malloc'd
 * template blob the caller must free. Returns 0 on success. */
int eh577_matcher_enroll_commit (uint8_t **out, size_t *outlen);

/* Verify a raw probe frame against a committed template blob.
 * Returns 1 = MATCH, 0 = no match, -1 = malformed template. */
int eh577_matcher_verify (const uint8_t *blob, size_t len,
                          const uint8_t *frame);

#endif /* EH577_MATCHER_H */
