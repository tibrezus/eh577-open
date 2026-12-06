#!/usr/bin/env python3
"""corpus_eval.py — evaluate the open BLPOC matcher on a local EH577 corpus.

Pairs frames from a captures/ tree (capture_frames layout:
<corpus>/<finger>-s<session>/<label>_NNN.pgm) into three cells:

  intra    genuine, same press session          (enroll-duplicate regime)
  cross    genuine, same finger, other sessions (the real verify regime)
  impostor different fingers                    (attack regime)

Scores come from tools/score_poc (driver-identical matcher path). This
script is stdlib-only; no biometric data leaves the machine.

Usage:
  python3 eval/corpus_eval.py [--corpus captures] [--score tools/score_poc]
        [--max-pairs N] [--band N] [--no-flatten] [--out report.md]
        [--sweep "8,12,16,24,32,48"] [--selftest]

--sweep runs the whole comparison once per band and tabulates separation,
so the operating band is chosen from data, not vibes.
"""
import argparse
import math
import os
import re
import subprocess
import sys
import tempfile

SESS_RE = re.compile(r"^([a-z]+)-s(\d+)$")


def log(msg):
    print(msg, file=sys.stderr)


# ---------------------------------------------------------------- corpus

def discover(corpus_dir):
    """-> {(finger, session): [pgm paths sorted]}"""
    sessions = {}
    for name in sorted(os.listdir(corpus_dir)):
        m = SESS_RE.match(name)
        if not m:
            continue
        d = os.path.join(corpus_dir, name)
        pgms = sorted(os.path.join(d, f) for f in os.listdir(d)
                      if f.endswith(".pgm"))
        if pgms:
            sessions[(m.group(1), int(m.group(2)))] = pgms
    return sessions


def stride_sample(pairs, cap):
    """Deterministic down-sample: evenly strided, stable order."""
    if cap <= 0 or len(pairs) <= cap:
        return pairs
    step = len(pairs) / cap
    return [pairs[int(i * step)] for i in range(cap)]


def build_pairs(sessions, cap):
    """Three cells of (path_a, path_b) pairs."""
    intra, cross, impostor = [], [], []
    keys = sorted(sessions)
    for i, k in enumerate(keys):
        frames = sessions[k]
        intra += [(frames[a], frames[b])
                  for a in range(len(frames))
                  for b in range(a + 1, len(frames))]
        for k2 in keys[i + 1:]:
            if k[0] != k2[0]:
                for fa in sessions[k]:
                    for fb in sessions[k2]:
                        impostor.append((fa, fb))
            elif k[1] < k2[1]:
                for fa in sessions[k]:
                    for fb in sessions[k2]:
                        cross.append((fa, fb))
    return (stride_sample(intra, cap),
            stride_sample(cross, cap),
            stride_sample(impostor, cap))


# ---------------------------------------------------------------- scoring

def score_pairs(score_bin, pairs, band=None, flatten=True):
    """Run score_poc over all pairs; -> [float] aligned with pairs (nan on error)."""
    if not pairs:
        return []
    env = dict(os.environ)
    if band is not None:
        env["EH577_OPEN_BAND"] = str(band)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as pf:
        for a, b in pairs:
            pf.write(f"{a} {b}\n")
        pf.flush()
        proc = subprocess.run(
            [score_bin] + ([] if flatten else ["--no-flatten"]),
            stdin=open(pf.name), capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"score_poc failed: {proc.stderr}")
    out = []
    for line in proc.stdout.splitlines():
        try:
            out.append(float(line))
        except ValueError:
            out.append(float("nan"))
    if len(out) != len(pairs):
        raise RuntimeError(f"expected {len(pairs)} scores, got {len(out)}")
    return out


# ---------------------------------------------------------------- stats

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def std(xs):
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def quantile(xs, q):
    ys = sorted(xs)
    if not ys:
        return float("nan")
    idx = min(len(ys) - 1, max(0, int(round(q * (len(ys) - 1)))))
    return ys[idx]


def dprime(genuine, impostor):
    pooled = math.sqrt((std(genuine) ** 2 + std(impostor) ** 2) / 2)
    return (mean(genuine) - mean(impostor)) / pooled if pooled > 1e-12 else float("nan")


def error_rates(genuine, impostor, th):
    far = sum(1 for s in impostor if s >= th) / len(impostor) if impostor else float("nan")
    frr = sum(1 for s in genuine if s < th) / len(genuine) if genuine else float("nan")
    return far, frr


def eer(genuine, impostor):
    """Threshold where FAR == FRR (linear interpolation between candidates)."""
    cands = sorted(set(impostor) | set(genuine))
    best = None
    for i, t in enumerate(cands):
        far, frr = error_rates(genuine, impostor, t)
        if best is None or abs(far - frr) < best[3]:
            best = (t, far, frr, abs(far - frr))
        if i and i % 512 == 0:
            pass
    t, far, frr, _ = best
    return (far + frr) / 2, t


def far_at_frr(genuine, impostor, frr_target):
    """Highest threshold with FRR <= target; returns (threshold, far, frr)."""
    cands = sorted(set(impostor) | set(genuine), reverse=True)
    best = None
    for t in cands:
        far, frr = error_rates(genuine, impostor, t)
        if frr <= frr_target:
            best = (t, far, frr)   # keep the highest such t
    return best or (float("nan"),) * 3


def roc_points(genuine, impostor, targets=(1e-1, 3e-2, 1e-2, 3e-3, 1e-3)):
    rows = []
    for ft in targets:
        t, far, frr = far_at_frr(genuine, impostor, ft)
        rows.append((ft, t, far, frr))
    return rows


# ---------------------------------------------------------------- report

def cell_table(intra, cross, imp):
    def row(name, xs):
        return (f"| {name} | {len(xs)} | {mean(xs):.4f} | {std(xs):.4f} "
                f"| {quantile(xs, .05):.4f} | {quantile(xs, .5):.4f} "
                f"| {quantile(xs, .95):.4f} |")
    head = ("| cell | n | mean | std | p05 | p50 | p95 |\n"
            "|---|---|---|---|---|---|---|")
    return "\n".join([head, row("intra-session genuine", intra),
                      row("cross-session genuine", cross),
                      row("impostor", imp)])


def analyze(intra, cross, imp, label):
    genuine = intra + cross
    e, _ = eer(genuine, imp)
    dp_cross = dprime(cross, imp)
    dp_intra = dprime(intra, imp)
    t_match, far_m, frr_m = far_at_frr(genuine, imp, 1e-2)
    dup_th = quantile(intra, 0.05)   # enroll-dup: reject if score >= p05 of intra
    return {
        "label": label, "eer": e, "dp_cross": dp_cross, "dp_intra": dp_intra,
        "t_match": t_match, "far_match": far_m, "frr_match": frr_m,
        "dup_th": dup_th,
    }


def report_section(intra, cross, imp, title):
    a = analyze(intra, cross, imp, title)
    lines = [f"## {title}", "",
             cell_table(intra, cross, imp), "",
             f"- **d-prime** (cross vs impostor): **{a['dp_cross']:.3f}** "
             f"(intra vs impostor: {a['dp_intra']:.3f})",
             f"- **EER** (all genuine vs impostor): **{a['eer']:.4f}**",
             f"- operating point @ FRR<=1%: threshold **{a['t_match']:.4f}** "
             f"-> FAR {a['far_match']:.4f}, FRR {a['frr_match']:.4f}",
             f"- suggested **MATCH_TH = {a['t_match']:.2f}**, "
             f"**DUP_TH = {a['dup_th']:.2f}** (p05 intra)", ""]
    lines.append("| target FRR | threshold | measured FAR | measured FRR |")
    lines.append("|---|---|---|---|")
    for ft, t, far, frr in roc_points(intra + cross, imp):
        lines.append(f"| {ft:.0e} | {t:.4f} | {far:.4f} | {frr:.4f} |")
    lines.append("")
    return "\n".join(lines), a


# ---------------------------------------------------------------- sweep

def run_eval(args, band=None, flatten=True, title_suffix=""):
    sessions = discover(args.corpus)
    intra, cross, imp = build_pairs(sessions, args.max_pairs)
    log(f"[band={band} flatten={flatten}] pairs: intra={len(intra)} "
        f"cross={len(cross)} impostor={len(imp)}")
    s_intra = score_pairs(args.score, intra, band, flatten)
    s_cross = score_pairs(args.score, cross, band, flatten)
    s_imp = score_pairs(args.score, imp, band, flatten)
    s_intra = [s for s in s_intra if s == s]
    s_cross = [s for s in s_cross if s == s]
    s_imp = [s for s in s_imp if s == s]
    title = (f"band={band if band is not None else 'default(48)'}, "
             f"flatten={'on' if flatten else 'off'}{title_suffix}")
    return report_section(s_intra, s_cross, s_imp, title)


# ---------------------------------------------------------------- selftest

def selftest():
    """Synthetic corpus end-to-end: 2 fingers x 3 sessions x 4 frames.
    Finger texture = distinct spatial frequencies; verify the plumbing
    (discovery, pairing, scoring, stats) works without biometrics."""
    rng_state = 12345

    def rnd():
        nonlocal rng_state
        rng_state = (1103515245 * rng_state + 12345) % (1 << 31)
        return rng_state / (1 << 31)

    tmp = tempfile.mkdtemp(prefix="eh577-eval-selftest-")
    for finger, freq in (("alpha", 5), ("beta", 11)):
        for sess in (1, 2, 3):
            d = os.path.join(tmp, f"{finger}-s{sess}")
            os.makedirs(d)
            for n in range(4):
                dx, dy = (n - 2) * 2, (sess - 2)
                img = bytearray(70 * 57)
                for y in range(57):
                    for x in range(70):
                        ph = 2 * math.pi * ((x + dx) * freq / 70.0
                                            + (y + dy) * freq / 57.0)
                        v = 128 + 60 * math.sin(ph) + 10 * (rnd() - 0.5)
                        img[y * 70 + x] = max(0, min(255, int(v)))
                with open(os.path.join(d, f"{finger}-s{sess}_{n:03d}.pgm"),
                          "wb") as f:
                    f.write(f"P5\n70 57\n255\n".encode() + bytes(img))
    ns = argparse.Namespace(corpus=tmp, score=os.environ.get(
        "SCORE_POC", os.path.join(os.path.dirname(__file__), "..",
                                  "tools", "score_poc")),
        max_pairs=200, band=24, out=None)
    md, _ = run_eval(ns, band=24, title_suffix=" (selftest)")
    assert "EER" in md and "d-prime" in md
    print("selftest OK: pipeline discovery->pairs->scores->stats round-trips")
    import shutil
    shutil.rmtree(tmp)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="captures")
    ap.add_argument("--score", default=os.path.join(
        os.path.dirname(__file__), "..", "tools", "score_poc"))
    ap.add_argument("--max-pairs", type=int, default=800,
                    help="cap per cell (stride-sampled)")
    ap.add_argument("--band", type=int, default=None,
                    help="EH577_OPEN_BAND for the scorer")
    ap.add_argument("--no-flatten", action="store_true")
    ap.add_argument("--out", default=None, help="write markdown report here")
    ap.add_argument("--sweep", default=None,
                    help="comma band list: run comparison per band")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    sections, summaries = [], []
    if args.sweep:
        for band in (int(b) for b in args.sweep.split(",")):
            md, a = run_eval(args, band=band)
            sections.append(md)
            summaries.append((band, a))
        # flatten comparison at the last band
        md, _ = run_eval(args, band=None, flatten=False,
                         title_suffix=" (no-flatten control)")
        sections.append(md)
    else:
        md, a = run_eval(args, band=args.band, flatten=not args.no_flatten)
        sections.append(md)
        summaries.append((args.band, a))

    body = ("\n".join(sections) +
            "\n## band sweep summary\n\n"
            "| band | EER | d'(cross) | MATCH_TH@FRR1% | FAR at it | DUP_TH |\n"
            "|---|---|---|---|---|---|\n")
    for band, a in summaries:
        body += (f"| {band} | {a['eer']:.4f} | {a['dp_cross']:.3f} "
                 f"| {a['t_match']:.2f} | {a['far_match']:.4f} "
                 f"| {a['dup_th']:.2f} |\n")
    body += ("\n---\n*Generated by eval/corpus_eval.py from a LOCAL corpus; "
             "no biometric data is included — only score statistics.*\n")

    print(body)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write("# EH577 open-matcher corpus evaluation\n\n" + body)
        log(f"report written to {args.out}")


if __name__ == "__main__":
    main()
