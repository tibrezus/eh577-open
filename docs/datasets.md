# Local training datasets (never committed)

Everything here is gitignored and additionally blocked by
tools/check-no-biometrics.sh (pre-commit hook + the CI privacy-guard job):
biometric images and raw archives must never enter git history.

## FVC set B (public, 12 DBs)
Downloaded zips `FVC*_DB?_B.zip`; extracted on demand by
`training/simulate_crops.load_fvc_pool`.

## NIST Special Database 302 (licenced, request-gated)
`sd302/` holds what the NIST request process delivered. Acquired by filing the
human-reviewed request at https://nigos.nist.gov/datasets/sd302/request;
NIST replies with time-limited links and binds the recipient to its terms:

 * use only for biometrics research, development and training;
 * no external redistribution, publication or copying in any form;
 * subsets may be used where consistent with those terms;
 * no attempts to defeat de-identification;
 * NIST may later ask that images be deleted and no copies retained;
 * acknowledge the Nail-to-Nail (N2N) Fingerprint Challenge in any published
   results.

We keep `sd302a` (challenger rolls), `sd302d` (auxiliary-device plain prints),
`metadata.csv` and `errata.txt` **in the training tree**. 302b — the operator-
assisted baseline — had NO link in NIST's reply (11 items listed, 10 links) and
needs a fresh request before we can use it.

**Full archive off-machine.** All nine delivered parts — 133.1 GB decimal (124 GB binary, same bytes) —
are mirrored byte-for-byte to the NAS share `Research/NIST/Special_Database_302`, each
SHA-256 re-verified after transfer:

| part | size | role for us |
|---|---|---|
| 302a 2.05 GB | challenger rolls | measured: one impression per device |
| 302b 4.79 GB | baseline U/V rolls + R/S pre-segmented slaps | measured: same-device copies are dpi re-renders of one scan (corr 0.978) |
| 302c 11.7 GB | **palms** (devices J/N/Q) + segmented upper-palm prints | not platen anatomy |
| 302d 0.49 GB | aux-device plain prints | measured: every image unique per device |
| 302e 24.2 GB | latent prints, 1200 ppi | measured: 4 render variants (original/enhanced × masked/unmasked) of 9 990 scans |
| 302f 66.6 GB | finger **photographs** (.jpg), not impressions | unusable |
| 302g/h/i 1.6/8.9/17.6 GB | EBTS transaction formats (.irr/.lffs/.comp) | card data, not images |

Only the two useful parts live locally; the rest exists solely as the NAS
archive (kept because NIST may later revoke access — the terms allow NIST to
request deletion, so an off-machine copy is ours to manage under those same
terms, never redistributed). The share is writable only via a privileged mount
(`sudo mount -t cifs -o username=anonymous,password= ...` then `sudo cp`);
plain anonymous SMB writes fail silently, which is easy to mistake for success.

Integrity: every file's SHA-256 was checked against NIST's manifest
(`training/datasets/sd302/manifest.tsv`) on arrival; 302b additionally against
NIST's per-file checksum manifests inside the archive (11 796 files, 0
mismatches — note one of those headers reads `checksum,filename` while the rest
read `sha256,filename`). Where a locally recorded digest and the archive disagree,
`manifest-full.tsv` (NIST's declared digests) is the record; a stray
`sd302b.sha256` written before the download completed is a probe artifact and
was superseded. The errata file lists known mislabelled
fingers; `training/load_sd302.py` EXCLUDES subjects it names, since a wrong
same-class label actively teaches the model that two different fingers are
one finger.

What the parts are worth for this project is measured in `training/STATUS.md`
and reproducible with `training/measure_labels.py`: SD 302 contains no genuine
same-device repeat press of a finger in any part, so its same-class pairs are
always cross-sensor, and both retrains it enables measured negative.

Results computed on this data stay aggregate-only (docs/matcher-roadmap.md
cites the N2N challenge where relevant).
