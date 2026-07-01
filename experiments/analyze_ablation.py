#!/usr/bin/env python3
"""Seed-aggregating E2 ablation analysis (sound passive adversary).

Runs the sound sender-linking attack (predecessor + smoothed timing/volume, no
shuffle-ignoring backtrace) on every run directory under a trace folder, then
groups runs that share a base name (stripping ``_seed_<n>``) and reports the
mean and standard deviation across seeds.

Usage:
    python experiments/analyze_ablation.py metrics_ablation/e2_trace
    python experiments/analyze_ablation.py metrics_ablation/e2_trace --out abl.csv --max-targets 400

This is the conservative attack used in the paper: it keeps the full
configuration at the random baseline (consistent with Theorem 1) rather than the
unsound backtrace variant that beats the shuffle.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Sound attack (same scoring as experiments/e2_attack.py)
# ---------------------------------------------------------------------------
def _load(d):
    meta, obs, relays, deliv = {}, [], [], []
    for p in sorted(glob.glob(os.path.join(d, "node_*.jsonl"))):
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = r.get("ev")
            if ev == "meta":
                if not meta or r.get("node") == 0:
                    meta = r
            elif ev == "obs":
                obs.append((r["t"], r["frm"], r["to"]))
            elif ev == "relay":
                relays.append((r["t"], r.get("frm")))
            elif ev == "deliver":
                deliv.append(r)
    obs.sort()
    return meta, obs, relays, deliv


def _cwin(t, lo, hi):
    if t.size == 0:
        return 0
    return int(np.searchsorted(t, hi, "right") - np.searchsorted(t, lo, "left"))


def attack(d, max_targets=400):
    meta, obs, relays, deliv = _load(d)
    if not obs or not deliv:
        return None
    nodes = set()
    pred = collections.defaultdict(set)
    st = collections.defaultdict(list)
    for t, f, to in obs:
        nodes.add(f)
        nodes.add(to)
        pred[to].add(f)
        st[f].append(t)
    send = {u: np.array(sorted(v)) for u, v in st.items()}
    rp = collections.defaultdict(list)
    for t, f in relays:
        rp[f].append(t)
    rp = {u: np.array(sorted(v)) for u, v in rp.items()}
    span = (obs[0][0], obs[-1][0])
    T = max(1e-6, span[1] - span[0])
    K = int(meta.get("max_hops") or 2)
    mu = float(meta.get("mix_mu") or 0.1)
    sig = float(meta.get("mix_std") or 0.001)
    mix = bool(meta.get("mix_enabled", True))
    Wt = max(3 * sig, 0.5 * mu, 0.05)
    vw = K * mu + Wt
    eps = 1e-6

    def up(dest):
        fr, seen = {dest}, {dest}
        for _ in range(max(1, K)):
            nx = set()
            for v in fr:
                nx |= pred.get(v, set())
            seen |= nx
            fr = nx
        c = (seen - {dest}) & nodes
        return c or (nodes - {dest})

    tg = [x for x in deliv if x.get("origin") is not None]
    step = max(1, len(tg) // max_targets)
    tg = tg[::step][:max_targets]
    cor, n, bl, pl = 0, 0, [], []
    for t_ in tg:
        dest, ta, pla, o = t_["dest"], t_["t"], t_.get("frm"), t_["origin"]
        cand = sorted(up(dest) | ({o} if o in nodes else set()))
        if not cand:
            continue
        lp = {}
        for u in cand:
            s = send.get(u, np.empty(0))
            br = (s.size + eps) / T
            l = 1.0
            if pla is not None and u == pla and (not mix or K <= 1):
                l *= 50
            ru = rp.get(u)
            if ru is not None and _cwin(ru, ta - vw, ta) > 0:
                l *= 8
            cnt = 0
            for h in range(1, K + 1):
                c0 = ta - h * mu
                cnt += _cwin(s, c0 - Wt, c0 + Wt)
            et = br * (K * 2 * Wt)
            lt = (cnt + et + eps) / (2 * et + eps)
            vol = _cwin(s, ta - vw, ta)
            ev = br * vw
            lv = (vol + ev + eps) / (2 * ev + eps)
            lp[u] = math.log(l) + math.log(lt) + math.log(lv)
        m = max(lp.values())
        pr = {u: math.exp(v - m) for u, v in lp.items()}
        z = sum(pr.values())
        g = max(pr, key=pr.get)
        cor += int(g == o)
        n += 1
        bl.append(1 / len(cand))
        pl.append(pr[g] / z)
    if n == 0:
        return None
    return dict(K=K, O=int(meta.get("outbox") or 0), c=len(meta.get("compromised") or []),
                acc=cor / n, base=float(np.mean(bl)), adv=cor / n - float(np.mean(bl)),
                plink=float(np.mean(pl)), n=n)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace_dir", help="folder of run subdirectories (each with node_*.jsonl).")
    ap.add_argument("--out", help="CSV output path for the per-arm aggregate.")
    ap.add_argument("--max-targets", type=int, default=400)
    args = ap.parse_args(argv)

    runs = [d for d in sorted(glob.glob(os.path.join(args.trace_dir, "*")))
            if os.path.isdir(d) and glob.glob(os.path.join(d, "node_*.jsonl"))]
    if not runs:
        ap.error("no run directories with node_*.jsonl found")

    # arm = run name with the trailing _seed_<n> removed
    by_arm = collections.defaultdict(list)
    for d in runs:
        name = os.path.basename(d)
        arm = re.sub(r"_seed_\d+$", "", name)
        r = attack(d, max_targets=args.max_targets)
        if r:
            by_arm[arm].append(r)
            print(f"  [{name}] acc={r['acc']:.3f} adv={r['adv']:+.3f} (n={r['n']})", file=sys.stderr)

    cols = ["arm", "seeds", "K", "O", "c", "acc_mean", "acc_std", "base_mean", "adv_mean", "adv_std", "plink_mean"]
    print(f"\n{'arm':22s} {'seeds':>5s} {'acc':>14s} {'adv':>14s} {'baseline':>9s}")
    rows = []
    for arm in sorted(by_arm):
        rs = by_arm[arm]
        accs = [x["acc"] for x in rs]
        advs = [x["adv"] for x in rs]
        row = dict(arm=arm, seeds=len(rs), K=rs[0]["K"], O=rs[0]["O"], c=rs[0]["c"],
                   acc_mean=np.mean(accs), acc_std=np.std(accs),
                   base_mean=np.mean([x["base"] for x in rs]),
                   adv_mean=np.mean(advs), adv_std=np.std(advs),
                   plink_mean=np.mean([x["plink"] for x in rs]))
        rows.append(row)
        print(f"{arm:22s} {len(rs):>5d}   {row['acc_mean']:.3f} +/- {row['acc_std']:.3f}   "
              f"{row['adv_mean']:+.3f} +/- {row['adv_std']:.3f}   {row['base_mean']:.3f}")

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
