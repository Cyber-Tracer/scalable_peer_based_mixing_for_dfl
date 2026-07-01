#!/usr/bin/env python3
"""Headless experiment driver (no React frontend, no Docker).

Drives the manager HTTP API:
  POST /nodes/start  (ExperimentConfig)        -> launch a run
  GET  /metrics/all-completed                  -> True when every node passed n_rounds
  GET  /nodes/status                           -> poll current_round (stall detection)
  GET  /metrics/clear?output_dir=<name>        -> save CSV to metrics/<name>/ and clear
  POST /nodes/stop                             -> stop the run

Usage:
  ./run_manager.sh &                  # start the manager first
  python experiments/run_batch.py utility            # run a suite
  python experiments/run_batch.py utility k o mu     # several suites
  python experiments/run_batch.py --list             # list suites
Runs whose metrics/<name>/ already has a CSV are skipped (resumable).
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MGR = os.environ.get("MGR_URL", "http://127.0.0.1:8000")
METRICS_DIR = Path(os.environ.get("METRICS_DIR", "./metrics"))
SEEDS = [int(s) for s in os.environ.get("RUN_SEEDS", "0,1,2,3,9").split(",")]
POLL = int(os.environ.get("RUN_POLL", "10"))                 # seconds between polls
STALL_TIMEOUT = int(os.environ.get("RUN_STALL", "1800"))     # no round progress -> abort
RUN_DEADLINE = int(os.environ.get("RUN_DEADLINE", "21600"))  # hard cap per run (s)

# Paper default operating point.
DEFAULT = dict(
    model_name="lenet5", dataset="mnist", n_nodes=32, n_rounds=10, batch_size=64,
    torch_threads=1, dirichlet_alpha=10.0, mix_enabled=True, mix_mu=0.1, max_hops=2,
    topology_type="circulant", graph_degree=4, mix_outbox_size=100,
    aggregation_algorithm="fedavg", quantization_bits=8, attack_type="none",
    n_byzantine=0, attack_noise_sigma=0.1, partial_update_ratio=1.0,
    n_join_late=0, n_exit_early=0, mix_std=0.001, mix_shuffle=True,
    nr_cover_bytes=100, sphinx_body_len=10240, local_epochs=1,
    e2_trace=False, e2_compromised="", e2_trace_dir="",
)


def _req(method, path, body=None, timeout=180):
    url = MGR + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode()
    return json.loads(raw) if raw else None


def start(cfg):
    return _req("POST", "/nodes/start", cfg)


def stop():
    try:
        return _req("POST", "/nodes/stop")
    except Exception as e:
        print("  stop error:", e)


def all_completed():
    try:
        r = _req("GET", "/metrics/all-completed")
        # endpoint returns {"completed": bool}; a bare dict is always truthy, so
        # read the field explicitly.
        return bool(r.get("completed")) if isinstance(r, dict) else bool(r)
    except Exception:
        return False


def status():
    try:
        return _req("GET", "/nodes/status") or []
    except Exception:
        return []


def save(name):
    q = urllib.parse.quote(name, safe="")
    return _req("GET", f"/metrics/clear?output_dir={q}")


def _max_round(st):
    return max([s.get("current_round", 0) for s in st] or [0])


def run_one(name, overrides):
    out = METRICS_DIR / name
    if out.exists() and any(out.glob("*_metrics.csv")):
        print(f"[skip] {name}")
        return
    cfg = {**DEFAULT, **overrides}
    print(f"[run ] {name}  {overrides}", flush=True)
    try:
        start(cfg)
    except Exception as e:
        print(f"[fail] {name}: start error {e}")
        stop()
        return

    last_round, last_change, t0 = -1, time.time(), time.time()
    while True:
        time.sleep(POLL)
        if all_completed():
            break
        r = _max_round(status())
        if r != last_round:
            last_round, last_change = r, time.time()
        if time.time() - last_change > STALL_TIMEOUT:
            print(f"  [stall] {name} stuck at round {r}, aborting")
            break
        if time.time() - t0 > RUN_DEADLINE:
            print(f"  [deadline] {name} exceeded {RUN_DEADLINE}s")
            break

    try:
        save(name)
    except Exception as e:
        print(f"  [warn] {name} save failed: {e}")
    stop()
    time.sleep(3)


# ----------------------------------------------------------------------------
# Suites: each yields (run_name, overrides)
# ----------------------------------------------------------------------------

def s_utility():
    for ds, model in [("mnist", "lenet5"), ("fashion_mnist", "lenet5"), ("cifar10", "squeezenet")]:
        for n in [16, 32, 64, 100]:
            for mix in [True, False]:
                tag = "mix" if mix else "nomix"
                for s in SEEDS:
                    yield (f"util_{ds}_n{n:03d}_{tag}_seed_{s}",
                           dict(dataset=ds, model_name=model, n_nodes=n, mix_enabled=mix))


def s_k():
    for k in [1, 2, 3, 4, 5]:
        for s in SEEDS:
            yield (f"k_{k}_seed_{s}", dict(max_hops=k))


def s_o():
    for o in [10, 25, 50, 100, 200]:
        for s in SEEDS:
            yield (f"o_{o}_seed_{s}", dict(mix_outbox_size=o))


def s_mu():
    for mu in [0.04, 0.10, 0.32]:
        for s in SEEDS:
            yield (f"mu_{str(mu).replace('.', 'p')}_seed_{s}", dict(mix_mu=mu))


def s_partial():
    for r in [0.10, 0.25, 0.50, 0.75, 1.00]:
        for s in SEEDS:
            yield (f"partial_{str(r).replace('.', 'p')}_seed_{s}", dict(partial_update_ratio=r))


def s_quant():
    for q in [8, 32]:
        for s in SEEDS:
            yield (f"quant_{q}_seed_{s}", dict(quantization_bits=q))


def s_attack():
    # Byzantine robustness, N=20 full mesh, FragFedAvg vs FragKrum
    for agg in ["fedavg", "krum"]:
        for atk in ["label_flip", "gaussian_noise", "sign_flip"]:
            for b in range(0, 11):
                for s in SEEDS:
                    ov = dict(n_nodes=20, topology_type="full_mesh", aggregation_algorithm=agg,
                              attack_type=("none" if b == 0 else atk), n_byzantine=b)
                    yield (f"atk_{agg}_{atk}_b{b:02d}_seed_{s}", ov)


def s_churn():
    for kind, ov in [("join", dict(n_join_late=1)), ("exit", dict(n_exit_early=1))]:
        for s in SEEDS:
            yield (f"churn_{kind}_seed_{s}", ov)


def s_ablation():
    # Mechanism ablation substrate (the E2 linking metric itself still needs the new
    # edge-resolved instrumentation; these runs only toggle the defenses).
    arms = {
        "direct":   dict(mix_enabled=False),
        "noshuffle": dict(mix_shuffle=False),
        "k1":       dict(max_hops=1),
        "full":     dict(),
    }
    for arm, ov in arms.items():
        for s in SEEDS:
            yield (f"abl_{arm}_seed_{s}", ov)


def s_smoke():
    # Quick local sanity: 6 nodes, 3 rounds, degree-4 circulant.
    # MNIST (LeNet-5, 1 epoch) and CIFAR10 (MobileNetV2, 3 epochs), each across
    # mix on/off x E2 trace on/off (node 0 compromised when E2 is on).
    datasets = [("mnist", "lenet5", 1), ("cifar10", "lenet5", 3)]
    for ds, model, ep in datasets:
        for mix in (False, True):
            for e2 in (False, True):
                tag = f"{ds}_{'mix' if mix else 'nomix'}_{'e2' if e2 else 'noe2'}"
                cfg = dict(n_nodes=6, dataset=ds, model_name=model, n_rounds=3,
                           topology_type="circulant", graph_degree=4,
                           local_epochs=ep, mix_enabled=mix, e2_trace=e2)
                if e2:
                    cfg["e2_compromised"] = "0"
                    cfg["e2_trace_dir"] = os.path.abspath(os.path.join("./e2_trace", f"smoke_{tag}"))
                yield (f"smoke_{tag}", cfg)


def s_e2():
    # E2 network-layer sender-linking attack runs. Each enables the edge-level
    # trace and writes it to ./e2_trace/<name>/; analyze afterwards with
    #   python experiments/e2_attack.py --sweep ./e2_trace --out e2.csv --fig e2.pdf
    # Note: run_one() saves the node-aggregate metrics CSV for EVERY run too, so each
    # E2 run also yields utility/cost data in metrics/<name>/. The 'abl_full' arm uses
    # the canonical operating point with no weakened defense, so its accuracy doubles
    # as the headline utility number (accuracy is identical with tracing on; only
    # timing/CPU/disk are mildly perturbed, so take headline COST from a trace-off run).
    base = dict(n_nodes=32, topology_type="circulant", graph_degree=4,
                mix_outbox_size=100, mix_mu=0.1, max_hops=2, e2_trace=True)

    def run(tag, ov):
        name = f"e2_{tag}"
        merged = {**base, **ov}
        merged["e2_trace_dir"] = os.path.abspath(os.path.join("./e2_trace", name))
        return name, merged

    # path-length sweep (O fixed at 100)
    for k in [1, 2, 3, 4, 5]:
        for s in SEEDS:
            yield run(f"K{k}_seed_{s}", dict(max_hops=k, mix_outbox_size=100))
    # outbox sweep (K fixed at 2)
    for o in [10, 25, 50, 100, 200]:
        for s in SEEDS:
            yield run(f"O{o}_seed_{s}", dict(max_hops=2, mix_outbox_size=o))
    # (defense ablation arms live in the ablation32 suite, run separately.)
    # compromised-relay fraction c (adds the predecessor channel C1)
    n = base["n_nodes"]
    for c in [0.1, 0.25]:
        m = max(1, int(c * n + 0.999))
        comp = ",".join(str(i) for i in range(m))
        for s in SEEDS:
            yield run(f"c{int(c * 100)}_seed_{s}", dict(e2_compromised=comp))


# --- Paper run set (aligned with the Nebula baseline) ------------------------
# Same operating point as DEFAULT: degree-4 circulant, O=100, mu=0.1, 8-bit quant,
# 10 rounds, FragFedAvg. All datasets use lenet5 (cifar10 lenet5 is size-adaptive).
PAPER_SCALES = [16, 32, 64, 100]
PAPER_DATASETS = [("mnist", "lenet5"), ("fashion_mnist", "lenet5"), ("cifar10", "lenet5")]


def _epochs_for(ds):
    # CIFAR-10 (MobileNetV2) underfits at 1 local epoch, so it uses 3; the rest use 1.
    return 3 if ds == "cifar10" else 1


def s_pmixoff():
    # Clean mix-off utility baseline (apples-to-apples with Nebula), all datasets/scales.
    for ds, model in PAPER_DATASETS:
        for n in PAPER_SCALES:
            for s in SEEDS:
                yield (f"util_mixoff_{ds}_n{n:03d}_seed_{s}",
                       dict(dataset=ds, model_name=model, n_nodes=n, mix_enabled=False,
                            local_epochs=_epochs_for(ds)))


def s_pmixon():
    # Mix-on runs missing from the existing data: mnist/fashion_mnist at N=100, and
    # cifar10 (mobilenetv2) at every scale (no cifar10 in the prior dataset).
    for ds in ["mnist", "fashion_mnist"]:
        for s in SEEDS:
            yield (f"util_mixon_{ds}_n100_seed_{s}",
                   dict(dataset=ds, model_name="lenet5", n_nodes=100, mix_enabled=True, local_epochs=1))
    for n in PAPER_SCALES:
        for s in SEEDS:
            yield (f"util_mixon_cifar10_n{n:03d}_seed_{s}",
                   dict(dataset="cifar10", model_name="lenet5", n_nodes=n, mix_enabled=True, local_epochs=3))


def s_ablation32():
    # Linking-attack ablation at N=32 (paper arms), with the E2 trace on so sender-linking
    # accuracy can be measured per arm. node 0 is the compromised relay.
    arms = {
        "direct":  dict(mix_enabled=False),       # no mixnet
        "nocover": dict(cache_covers=False),      # no cover packets
        "nodelay": dict(mix_mu=0.001),            # no randomized delay (min mean delay)
        "k1":      dict(max_hops=1),              # single hop
        "full":    dict(),                        # full UnlinkableDFL
    }
    for arm, ov in arms.items():
        for s in SEEDS:
            name = f"abl32_{arm}_seed_{s}"
            cfg = {"n_nodes": 32, "dataset": "mnist", "model_name": "lenet5",
                   "mix_enabled": True, "e2_trace": True, "e2_compromised": "0", **ov}
            cfg["e2_trace_dir"] = os.path.abspath(os.path.join("./e2_trace", name))
            yield (name, cfg)


SUITES = {
    "smoke": s_smoke,
    "utility": s_utility, "k": s_k, "o": s_o, "mu": s_mu, "partial": s_partial,
    "quant": s_quant, "attack": s_attack, "churn": s_churn, "ablation": s_ablation,
    "e2": s_e2,
    "pmixoff": s_pmixoff, "pmixon": s_pmixon, "ablation32": s_ablation32,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suites", nargs="*", help="suites to run: " + ", ".join(SUITES))
    ap.add_argument("--list", action="store_true", help="list suites and run counts")
    ap.add_argument("--dry-run", action="store_true", help="print runs without launching")
    args = ap.parse_args()

    if args.list or not args.suites:
        for name, fn in SUITES.items():
            print(f"{name:10s} {sum(1 for _ in fn())} runs")
        return

    for suite in args.suites:
        if suite not in SUITES:
            print(f"unknown suite {suite}; choose from {list(SUITES)}")
            continue
        for name, ov in SUITES[suite]():
            if args.dry_run:
                print(f"[dry ] {name}  {ov}")
            else:
                run_one(name, ov)


if __name__ == "__main__":
    main()
