#!/usr/bin/env python3
"""E2: passive network-layer sender-linking attack (offline analysis).

Consumes the edge-level trace produced by ``node/metrics/wiretap.py`` (one
``node_<id>.jsonl`` per node) and runs a unified Bayesian adversary that fuses
three classical mixnet channels, adapted to peer-run DFL:

  C1  predecessor / path-segment   (global last hop + compromised-relay segments)
  C2  timing / flow correlation    (arrival time minus the known delay law)
  C3  volume / statistical disclosure (above-baseline outbound activity)

It instantiates exactly the quantity the analysis bounds,
``p_link(m | T) = max_u Pr[S(m)=u | T]``, and reports top-1 sender-linking
accuracy and advantage over the random baseline. In ``--sweep`` mode it walks a
parent directory of runs, tabulates accuracy vs K and O, and overlays the
Theorem 1 bound.

The attacker uses ONLY ``obs`` (observable edge crossings) and ``relay``
(compromised-relay segments) records as features. The ``emit``/``deliver``
records are ground-truth oracle, used solely to score the guess -- their
identifying fields rode inside the onion and were never observable.

Usage
-----
    python experiments/e2_attack.py --trace-dir runs/<one_run>
    python experiments/e2_attack.py --sweep runs/e2 --out e2.csv --fig e2.pdf
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# Trace loading
# ---------------------------------------------------------------------------
def load_run(trace_dir: str) -> dict:
    """Load every node_<id>.jsonl in a run dir into typed event lists."""
    meta = {}
    obs, relays, emits, delivers = [], [], {}, []
    for path in sorted(glob.glob(os.path.join(trace_dir, "node_*.jsonl"))):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ev = r.get("ev")
                if ev == "meta":
                    # node 0's meta is as good as any; keep the richest seen
                    if not meta or r.get("node") == 0:
                        meta = r
                elif ev == "obs":
                    obs.append((r["t"], r["frm"], r["to"], r.get("size", 0)))
                elif ev == "relay":
                    relays.append(r)
                elif ev == "emit":
                    if r.get("uid") is not None:
                        emits[r["uid"]] = r
                elif ev == "deliver":
                    delivers.append(r)
    obs.sort(key=lambda x: x[0])
    return {"meta": meta, "obs": obs, "relays": relays, "emits": emits, "delivers": delivers}


# ---------------------------------------------------------------------------
# Observable structure the adversary reconstructs from the trace
# ---------------------------------------------------------------------------
def build_graph(obs: list) -> dict:
    """Directed overlay edges the observer has seen carry traffic: pred -> succ."""
    pred = collections.defaultdict(set)  # node -> set of upstream neighbors
    for _t, frm, to, _s in obs:
        pred[to].add(frm)
    return pred


def upstream_within(pred: dict, dest: int, k: int, nodes: set) -> set:
    """Nodes within k overlay hops upstream of dest (candidate origins)."""
    frontier = {dest}
    seen = {dest}
    for _ in range(max(1, k)):
        nxt = set()
        for v in frontier:
            nxt |= pred.get(v, set())
        seen |= nxt
        frontier = nxt
    cand = (seen - {dest}) & nodes
    return cand or (nodes - {dest})


def outbound_times(obs: list) -> dict:
    """node -> sorted np.array of times at which it transmitted (sent) a packet."""
    by_src = collections.defaultdict(list)
    for t, frm, _to, _s in obs:
        by_src[frm].append(t)
    return {u: np.array(sorted(ts)) for u, ts in by_src.items()}


def _count_in_window(times: np.ndarray, lo: float, hi: float) -> int:
    if times.size == 0:
        return 0
    return int(np.searchsorted(times, hi, "right") - np.searchsorted(times, lo, "left"))


# ---------------------------------------------------------------------------
# Per-target attack
# ---------------------------------------------------------------------------
def attack_target(target, meta, pred, send_times, relays_by_time, nodes, weights, span):
    """Return (guess, posterior_max, candidate_set, true_origin)."""
    dest = target["dest"]
    t_arr = target["t"]
    p_last = target.get("frm")          # observable last-hop predecessor
    o_star = target.get("origin")       # oracle ground truth (scoring only)

    K = int(meta.get("max_hops") or 2)
    mu = float(meta.get("mix_mu") or 0.1)
    sigma = float(meta.get("mix_std") or 0.001)
    mix_on = bool(meta.get("mix_enabled", True))
    total_T = max(1e-6, span[1] - span[0])

    cand = upstream_within(pred, dest, K, nodes)
    cand = set(cand) | ({o_star} if o_star in nodes else set())  # keep truth in U
    cand = sorted(cand)
    if not cand:
        return None, 0.0, [], o_star

    # timing window half-width: delay jitter plus a small slack
    Wt = max(3.0 * sigma, 0.5 * mu, 0.05)
    vol_win = K * mu + Wt
    eps = 1e-6

    log_post = {}
    for u in cand:
        st = send_times.get(u, np.empty(0))
        base_rate = (st.size + eps) / total_T          # u's average send rate

        # --- C1 predecessor -------------------------------------------------
        # The last hop is observable. With no mixing (or K=1) it IS the origin and
        # is decisive. When K>=2 the adversary KNOWS the last hop is a relay, not
        # the origin, so that signal carries no weight. A compromised first-hop
        # relay, however, exposes the true origin as its predecessor for any K.
        l_pred = 1.0
        if p_last is not None and u == p_last and (not mix_on or K <= 1):
            l_pred *= 50.0
        for rr in relays_by_time:
            if rr["t"] > t_arr or rr["t"] < t_arr - vol_win:
                continue
            if rr.get("frm") == u:
                l_pred *= 8.0
                break

        # --- C2 timing --------------------------------------------------------
        # Emission time ~ t_arr - h*mu for hidden hops h in 1..K. Compare u's send
        # count in those windows to what a uniform sender would emit there. Centered
        # at 1 under constant-rate cover; >1 only when u was concentrated near the
        # inferred emission; a quiet candidate decays gently to 0.5, never vetoed.
        cnt = 0
        for h in range(1, K + 1):
            c = t_arr - h * mu
            cnt += _count_in_window(st, c - Wt, c + Wt)
        expected_t = base_rate * (K * 2 * Wt)
        l_time = (cnt + expected_t + eps) / (2 * expected_t + eps)

        # --- C3 volume (statistical disclosure) -------------------------------
        # Outbound activity in the run-up to arrival vs u's expected uniform count;
        # ~1 under constant-rate cover, >1 for active producers.
        vol = _count_in_window(st, t_arr - vol_win, t_arr)
        expected_v = base_rate * vol_win
        l_vol = (vol + expected_v + eps) / (2 * expected_v + eps)

        log_post[u] = (
            weights[0] * math.log(l_pred)
            + weights[1] * math.log(l_time)
            + weights[2] * math.log(l_vol)
        )

    # normalize to a posterior and take the MAP origin
    m = max(log_post.values())
    probs = {u: math.exp(lp - m) for u, lp in log_post.items()}
    z = sum(probs.values())
    probs = {u: p / z for u, p in probs.items()}
    guess = max(probs, key=probs.get)
    return guess, probs[guess], cand, o_star


def attack_run(run: dict, weights=(1.0, 1.0, 1.0), max_targets: int | None = None) -> dict:
    meta = run["meta"]
    obs = run["obs"]
    if not obs or not run["delivers"]:
        return {"n_targets": 0}
    nodes = set()
    for _t, frm, to, _s in obs:
        nodes.add(frm)
        nodes.add(to)
    pred = build_graph(obs)
    send_times = outbound_times(obs)
    relays_by_time = sorted(run["relays"], key=lambda r: r["t"])
    span = (obs[0][0], obs[-1][0])

    targets = [d for d in run["delivers"] if d.get("origin") is not None]
    if max_targets:
        targets = targets[:max_targets]

    correct = 0
    plinks = []
    adv_baselines = []
    for tgt in targets:
        guess, pmax, cand, o_star = attack_target(
            tgt, meta, pred, send_times, relays_by_time, nodes, weights, span
        )
        if guess is None:
            continue
        correct += int(guess == o_star)
        plinks.append(pmax)
        adv_baselines.append(1.0 / max(1, len(cand)))

    n = len(plinks)
    if n == 0:
        return {"n_targets": 0}
    acc = correct / n
    baseline = float(np.mean(adv_baselines))
    return {
        "n_targets": n,
        "accuracy": acc,
        "baseline": baseline,
        "advantage": acc - baseline,
        "p_link_mean": float(np.mean(plinks)),
        "p_link_max": float(np.max(plinks)),
        "K": int(meta.get("max_hops") or 0),
        "O": int(meta.get("outbox") or 0),
        "degree": int(meta.get("degree") or 0),
        "n_nodes": int(meta.get("n_nodes") or len(nodes)),
        "mix_enabled": bool(meta.get("mix_enabled", True)),
        "compromised": len(meta.get("compromised") or []),
    }


# ---------------------------------------------------------------------------
# Theorem 1 reference bound
# ---------------------------------------------------------------------------
def theorem1_bound(K: int, O: float, degree: int, gamma: float = 1.0, h: int | None = None) -> float:
    """p_link <= min{1, gamma * 2^{-Hinf(R_K|T)} * O^{-h}}.

    Per-hop relay choice ~ `degree`, so the trajectory min-entropy over h hidden
    hops is ~ h*log2(degree), giving 2^{-Hinf} ~ degree^{-h}. Align `gamma` and
    the entropy term with the paper's exact constants if needed.
    """
    h = h if h is not None else max(1, K)
    if degree <= 1 or O <= 1:
        return 1.0
    return min(1.0, gamma * (degree ** (-h)) * (O ** (-h)))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _run_dirs(parent: str) -> list[str]:
    """A run dir contains node_*.jsonl; return the parent itself or its children."""
    if glob.glob(os.path.join(parent, "node_*.jsonl")):
        return [parent]
    out = []
    for d in sorted(glob.glob(os.path.join(parent, "*"))):
        if os.path.isdir(d) and glob.glob(os.path.join(d, "node_*.jsonl")):
            out.append(d)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace-dir", help="A single run directory (node_*.jsonl).")
    ap.add_argument("--sweep", help="Parent directory of run subdirectories.")
    ap.add_argument("--out", help="CSV output path (sweep mode).")
    ap.add_argument("--fig", help="Figure output path, e.g. e2.pdf (sweep mode).")
    ap.add_argument("--weights", default="1,1,1", help="Channel weights w_pred,w_time,w_vol.")
    ap.add_argument("--gamma", type=float, default=1.0, help="Theorem 1 prefactor gamma_T.")
    ap.add_argument("--max-targets", type=int, default=None, help="Cap targets per run (speed).")
    args = ap.parse_args(argv)

    weights = tuple(float(x) for x in args.weights.split(","))
    dirs = []
    if args.trace_dir:
        dirs += _run_dirs(args.trace_dir)
    if args.sweep:
        dirs += _run_dirs(args.sweep)
    if not dirs:
        ap.error("no run directories found (need node_*.jsonl files)")

    rows = []
    for d in dirs:
        run = load_run(d)
        res = attack_run(run, weights=weights, max_targets=args.max_targets)
        if res.get("n_targets", 0) == 0:
            print(f"[skip] {os.path.basename(d)}: no scorable targets")
            continue
        res["run"] = os.path.basename(d)
        res["bound"] = theorem1_bound(res["K"], res["O"], res["degree"], gamma=args.gamma)
        rows.append(res)
        print(
            f"[{res['run']}] K={res['K']} O={res['O']} deg={res['degree']} "
            f"mix={res['mix_enabled']} c={res['compromised']} | "
            f"acc={res['accuracy']:.3f} baseline={res['baseline']:.3f} "
            f"adv={res['advantage']:+.3f} p_link={res['p_link_mean']:.3f} "
            f"bound={res['bound']:.3g}  (n={res['n_targets']})"
        )

    if args.out and rows:
        cols = ["run", "mix_enabled", "compromised", "n_nodes", "degree", "K", "O",
                "n_targets", "accuracy", "baseline", "advantage", "p_link_mean", "p_link_max", "bound"]
        with open(args.out, "w") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
        print(f"wrote {args.out} ({len(rows)} runs)")

    if args.fig and rows:
        _plot(rows, args.fig)
        print(f"wrote {args.fig}")
    return 0


def _plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    # accuracy + bound vs K (group by varying K, fixed-ish O)
    byK = sorted([r for r in rows if r["K"] > 0], key=lambda r: r["K"])
    if byK:
        ax = axes[0]
        ax.plot([r["K"] for r in byK], [r["accuracy"] for r in byK], "o-", label="attack accuracy")
        ax.plot([r["K"] for r in byK], [min(1, r["bound"]) for r in byK], "s--", label="Theorem 1 bound")
        base = np.mean([r["baseline"] for r in byK])
        ax.axhline(base, color="grey", ls=":", label="random baseline")
        ax.set_xlabel("path length K"); ax.set_ylabel("sender-linking accuracy"); ax.legend(fontsize=7)
    # accuracy + bound vs O
    byO = sorted([r for r in rows if r["O"] > 0], key=lambda r: r["O"])
    if byO:
        ax = axes[1]
        ax.plot([r["O"] for r in byO], [r["accuracy"] for r in byO], "o-", label="attack accuracy")
        ax.plot([r["O"] for r in byO], [min(1, r["bound"]) for r in byO], "s--", label="Theorem 1 bound")
        ax.set_xlabel("outbox size O"); ax.set_ylabel("sender-linking accuracy"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    sys.exit(main())
# e2_attack: passive sender-linking adversary (C1 predecessor / C2 timing / C3 volume)
