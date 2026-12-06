# EH577 protocol notes (working summary)

Condensed from the reverse-engineering published by
[championswimmer/libfprint-eh577](https://github.com/championswimmer/libfprint-eh577)
(research log, June 2026) and the proven implementation in
[OMGrant/eh577-libfprint](https://github.com/OMGrant/eh577-libfprint).
Primary source for details; this page is the fast orientation.

## Identity

- USB: `1c7a:0577` (LighTuning Technology / EgisTec EH577)
- Chassis-mounted (often the power button) — **cannot be unplugged to recover**:
  `usb_reset()` and `set_configuration()` both WEDGE the device. Never call them.
- Scan type: PRESS (one ~snapshot frame per touch), not swipe.

## Transport

- EGIS/SIGE bulk protocol, EH575-family wire-compatible.
- Bulk OUT `0x01` (commands), bulk IN `0x82` (responses). Interrupt endpoints
  `0x83`/`0x84` exist but are not needed for the Linux capture path.
- Every command: bulk-OUT, then bulk-IN **drain to short packet**. A leftover
  response desyncs the next command — the key device lesson.
- Commands are 7–18 bytes starting `45 47 49 53` ("EGIS").

## Initialization

- 99-command deterministic init (`driver/eh577_init.h`, captured from the
  vendor driver), sent as OUT/drain pairs on open. **Pre-init is required**:
  without it, GRAB returns all-zero idle frames.

## Capture wrapper (per frame)

| step | command | bytes |
|---|---|---|
| ARM    | `45 47 49 53 61 2d 13` | 7 |
| STATUS | `45 47 49 53 60 00 13` | 7 |
| (wait ~100 ms — integration) | | |
| GRAB   | `45 47 49 53 64 0f 96` | 7 → **3990-byte frame** (70×57 8bpp) |
| DISARM | `45 47 49 53 61 2d 20` | 7 |

- Finger presence by frame mean: idle ~78–84, finger ~200–253 (gate at >150;
  driver uses >120 conservatively).
- **Gentle cadence**: the analog capture-arm degrades under rapid
  arm/grab/disarm cycling (hundreds of cycles). Poll at ~700 ms intervals
  while waiting for a finger (~20 cycles per 15 s wait is safe).
- State probes: `60 01 fc` byte5 `0x00`=armed `0x05`=idle; `60 40 fc` byte5
  `0x00`=armed `0x80`=idle.

## Frame

- 3990 bytes = 70×57 px, 8 bpp grayscale, ~6–8 ridges (~10 mm² partial).
- The small size is what makes matching hard — see matcher-roadmap.md.
