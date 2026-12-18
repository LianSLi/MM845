"""Paired evaluation: every method starts from an identical, seeded scrambled triangulation.

Real mode : Dehn-filled held-out manifolds (configs/instances.json -> held_out); start = pooled closed
            triangulation (isosig) + K growth-biased random Pachner moves; success = reach <= best known.
Synth mode: scrambles (depth d) of minimal census manifolds whose minimal size is known; success = reach the size.

Methods (every method gets the whole move budget and the corrected action list, see pachner/env.py):
  rl_v3_s0..2    the v3 agents (Double DQN, look-ahead features, tabu) learned from scratch, three seeds, eps = 0
  rl_v3p_s0..2   the v3 agents with the look-ahead prior (residual Q-learning), three seeds, eps = 0
  rl_v3p_ens     average Q of the three rl_v3p seeds (the main v3 agent: best validation score)
  rl_v3_ens      average Q of the three rl_v3 seeds
  (each v3 agent uses the tabu weight chosen on the validation set, checkpoints/v3/selection.json)
  rl_v2          the original Fitted-Q agent (checkpoints/ver2_checkpoint.pkl), eps = 0.05 as in the original study
  greedy         3-2 if possible, otherwise a uniformly random move (flat fallback)
  greedy_bal     3-2 if possible, otherwise a random move of a uniformly drawn type
  greedy_plateau 3-2 if possible, otherwise a random 4-4 move
  greedy_look    look-ahead greedy (same information and anti-cycling device as v3, hand-written scores)
  random         biased random walk
The scrambles (start triangulations) are exactly those of the original study for the same seeds.
Results are appended to results/paired_<mode>.jsonl (resumable); --shard i/n splits the work over processes.

usage: python scripts/evaluate_paired.py real|synth [--seeds 50] [--shard 0/4] [--out results/paired_real.jsonl]
       python scripts/evaluate_paired.py real|synth --merge [--out ...]   (collect the shard files into --out)
With --shard i/n (n > 1) each process writes <out>.shard<i> and --merge concatenates them (sorted, de-duplicated).
"""
import argparse
import json
import os
import pathlib
import pickle
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import snappy  # noqa: E402

import pachner_agent  # noqa: E402,F401  (module name stored in the v2 pickle)
from pachner.baselines import greedy_run, lookahead_greedy_run, random_walk_run, rl_run, rl_v3_run  # noqa: E402
from pachner.data import load_instances, triangulation_from_isosig  # noqa: E402
from pachner.env import build_mcomplex, env_from_mcomplex  # noqa: E402
from pachner.train import SCRAMBLE_SHRINK_BIAS, SYNTHETIC_MANIFOLDS, _apply_moves  # noqa: E402
from scripts.select_v3 import load_v3  # noqa: E402

REAL_K = [5, 10, 20]
SYNTH_DEPTHS = [5, 10, 20, 30]
V2_CKPT = ROOT / "checkpoints" / "ver2_checkpoint.pkl"
V3_SELECTION = ROOT / "checkpoints" / "v3" / "selection.json"   # checkpoint and tabu of each v3 agent (scripts/select_v3.py)
V3_CKPTS = ["rl_v3p_ens", "rl_v3_ens"] + [f"rl_v3p_s{s}" for s in range(3)] + [f"rl_v3_s{s}" for s in range(3)]
BASELINES = ["greedy", "greedy_bal", "greedy_plateau", "greedy_look", "random"]


def signature(mc):
    return (len(mc.Tetrahedra), tuple(sorted(e.valence() for e in mc.Edges)))


def load_agents(names):
    agents = {}
    sel = json.load(open(V3_SELECTION)) if V3_SELECTION.exists() else {}
    for n in names:
        if n == "rl_v2":
            agents[n] = pickle.load(open(V2_CKPT, "rb"))["agent"]
        elif n in V3_CKPTS:
            agents[n] = load_v3(n, sel)
    return agents


def run_method(name, env, seed, agents):
    if name.startswith("rl_v3"):
        trace = rl_v3_run(env, agents[name], epsilon=0.0, seed=60_000 + seed)
    elif name == "rl_v2":
        trace = rl_run(env, agents[name], epsilon=0.05, seed=10_000 + seed)
    elif name == "greedy":
        trace = greedy_run(env, random.Random(20_000 + seed), "flat")
    elif name == "random":
        trace = random_walk_run(env, 30_000 + seed, shrink_bias=0.3)
    elif name == "greedy_bal":
        trace = greedy_run(env, random.Random(40_000 + seed), "balanced")
    elif name == "greedy_plateau":
        trace = greedy_run(env, random.Random(50_000 + seed), "plateau")
    elif name == "greedy_look":
        trace = lookahead_greedy_run(env, random.Random(70_000 + seed))
    else:
        raise ValueError(name)
    return env.best_count, len(trace) - 1


def one_trial(base, K, seed, target, max_steps, methods, agents):
    rec, sigs = {"target": target}, []
    for name in methods:
        mc = build_mcomplex(base)                     # fresh Mcomplex of the same pinned triangulation
        _apply_moves(mc, K, random.Random(seed), shrink_bias=SCRAMBLE_SHRINK_BIAS)
        sigs.append(signature(mc))
        env = env_from_mcomplex(mc, max_steps)
        rec["start"] = env.start_count
        t0 = time.time()
        best, steps = run_method(name, env, seed, agents)
        rec[name], rec[name + "_steps"] = best, steps
        rec[name + "_moves"] = dict(env.move_counts)
        rec[name + "_secs"] = round(time.time() - t0, 3)
    rec["same_start"] = all(s == sigs[0] for s in sigs)
    rec["trivial"] = rec["start"] <= target
    return rec


def jobs(mode, n_seeds, inst):
    if mode == "real":
        for seed in range(n_seeds):
            for key, e in inst["held_out"].items():
                for K in REAL_K:
                    yield dict(mode="real", instance=key, K=K, seed=seed, target=e["best_known"],
                               max_steps=40 + 3 * K, isosig=e["isosigs"][seed % len(e["isosigs"])])
    else:
        for seed in range(n_seeds):
            for name in SYNTHETIC_MANIFOLDS:
                for d in SYNTH_DEPTHS:
                    yield dict(mode="synth", instance=name, K=d, seed=seed, target=None,
                               max_steps=min(45, d * 3 + 10), isosig=None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["real", "synth"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=list(V3_CKPTS) + ["rl_v2"] + BASELINES)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: run only jobs with index = i mod n")
    ap.add_argument("--time-limit", type=float, default=None, help="stop after this many seconds (resumable)")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    out = a.out or str(ROOT / "results" / f"paired_{a.mode}.jsonl")
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    if a.merge:
        recs = {}
        for f in [out] + sorted(str(x) for x in pathlib.Path(out).parent.glob(pathlib.Path(out).name + ".shard*")):
            if os.path.exists(f):
                for r in map(json.loads, open(f)):
                    recs[(r["seed"], r["instance"], r["K"])] = r
        order = {j_key: i for i, j_key in enumerate((j["seed"], j["instance"], j["K"]) for j in jobs(a.mode, 10 ** 4, load_instances())
                                                   if j["seed"] <= max(k[0] for k in recs))}
        with open(out, "w") as f:
            for k in sorted(recs, key=lambda k: order[k]):
                f.write(json.dumps(recs[k]) + "\n")
        for x in pathlib.Path(out).parent.glob(pathlib.Path(out).name + ".shard*"):
            x.unlink()
        print(f"merged {len(recs)} trials -> {out}")
        sys.exit(0)
    si, sn = map(int, a.shard.split("/"))
    if sn > 1:
        out = f"{out}.shard{si}"
    agents = load_agents(a.methods)
    inst = load_instances()
    done = set()
    if os.path.exists(out):
        done = {(r["instance"], r["K"], r["seed"]) for r in map(json.loads, open(out))}
    t0, n_new = time.time(), 0
    for idx, j in enumerate(jobs(a.mode, a.seeds, inst)):
        if idx % sn != si or (j["instance"], j["K"], j["seed"]) in done:
            continue
        if a.time_limit and time.time() - t0 > a.time_limit:
            break
        if j["mode"] == "real":
            base = triangulation_from_isosig(j["isosig"])
            target = j["target"]
        else:
            base = snappy.Manifold(j["instance"])
            target = len(build_mcomplex(base.copy()).Tetrahedra)   # known minimal size of the census manifold
        rec = one_trial(base, j["K"], j["seed"], target, j["max_steps"], a.methods, agents)
        rec.update({k: j[k] for k in ("mode", "instance", "K", "seed", "max_steps")})
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        n_new += 1
        if n_new % 25 == 0:
            print(f"{n_new} trials  [{time.time()-t0:.0f}s]", flush=True)
    print(f"done: {n_new} new trials in {time.time()-t0:.0f}s -> {out}")
