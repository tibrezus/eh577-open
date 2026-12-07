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
`metadata.csv` and `errata.txt`. Other parts (palms, latents, photographs,
EBTS transactions) were skipped: wrong degradation model for a contact platen,
and 51 GB of it. 302b — the operator-assisted baseline — had NO link in the
reply (11 items, 10 links) and needs a fresh request before we can use it.

Integrity: every file's SHA-256 was checked against NIST's manifest
(`sd302/manifest.tsv`) on arrival. The errata file lists known mislabelled
fingers; `training/load_sd302.py` EXCLUDES subjects it names, since a wrong
same-class label actively teaches the model that two different fingers are
one finger.

Results computed on this data stay aggregate-only (docs/matcher-roadmap.md
cites the N2N challenge where relevant).
