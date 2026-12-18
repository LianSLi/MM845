"""100-tetrahedron stress test.

Start: a pinned minimal-ish closed triangulation of a Dehn filling (configs/instances.json -> large), grown to exactly
100 tetrahedra with random 2-3 (and some 4-4) moves (the same scrambles as the original study for the same seeds).
Target = the size of the original triangulation. All methods start from identical scrambles. The final triangulations
of the first `--checked` scrambles of every method are checked to still be the same manifold (homology + volume).

  python scripts/large_scale.py compete    # all methods, two manifolds, budgets 180 and 600 -> results/large_compete.jsonl
  python scripts/large_scale.py finetune   # (original study) warm-start fine-tuning of the v2 agent on 20..100-tet scrambles
  python scripts/large_scale.py summary    # results/large_compete.jsonl -> results/large_summary.json

Methods: rl_v3p_ens / rl_v3_ens (three-seed ensembles), rl_v3p_s0..2 and rl_v3_s0..2 (v3 agents with the look-ahead
prior / from scratch, eps 0), rl_v2 (original agent, zero-shot, eps 0.05), rl_v2_ft (original agent after
the 200-episode fine-tuning, eps 0.05), greedy, greedy_bal, greedy_look.
"""
import argparse
import copy
import hashlib
import json
import os
import pathlib
import pickle
import random
import sys
import time
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import snappy  # noqa: E402

import pachner_agent  # noqa: E402,F401  (module name stored in the v2 pickle)
from pachner.baselines import greedy_run, lookahead_greedy_run, rl_run, rl_v3_run  # noqa: E402
from pachner.data import load_instances, triangulation_from_isosig  # noqa: E402
from pachner.env import env_from_mcomplex  # noqa: E402
from scripts.select_v3 import load_v3  # noqa: E402
from pachner.large import (check_manifold, grow_to_exact_tets, print_training_summary,  # noqa: E402
                           run_large_training, save_large_checkpoint, start_signature)

CKPT_VER2 = ROOT / "checkpoints" / "ver2_checkpoint.pkl"
CKPT_LARGE = ROOT / "checkpoints" / "large100_checkpoint.pkl"
V3_SELECTION = ROOT / "checkpoints" / "v3" / "selection.json"   # checkpoint and tabu of each v3 agent (scripts/select_v3.py)
V3 = ["rl_v3p_ens", "rl_v3_ens"] + [f"rl_v3p_s{s}" for s in range(3)] + [f"rl_v3_s{s}" for s in range(3)]
METHODS = V3 + ["rl_v2", "rl_v2_ft", "greedy", "greedy_bal", "greedy_look"]
N = 100


def load_agent(path=CKPT_VER2):
    return pickle.load(open(path, "rb"))["agent"]


def load_finetuned():
    ag = copy.deepcopy(load_agent())
    st = pickle.load(open(CKPT_LARGE, "rb"))
    ag.model, ag.target_model, ag.n_updates = st["model"], st["target_model"], st["n_updates"]
    ag.fitted = True
    return ag, st["episode"], st["log"]


def problem(key):
    e = load_instances()["large"][key]
    M = snappy.Manifold(e["knot"]); M.dehn_fill(tuple(e["pq"]))
    return triangulation_from_isosig(e["isosig"]), e["target"], float(M.volume()), str(M.homology())


def run_one(base_T, method, agents, seed, budget):
    mc, _ = grow_to_exact_tets(base_T, N, seed=seed)
    env = env_from_mcomplex(mc, budget)
    sig = start_signature(mc)
    if method.startswith("rl_v3"):
        rl_v3_run(env, agents[method], epsilon=0.0, seed=seed)
    elif method.startswith("rl_v2"):
        rl_run(env, agents[method], epsilon=0.05, seed=seed)
    elif method == "greedy_look":
        lookahead_greedy_run(env, random.Random(seed))
    else:
        greedy_run(env, random.Random(seed), "balanced" if method == "greedy_bal" else "flat")
    return env, sig


def cmd_compete(a):
    agents = {}
    sel = json.load(open(V3_SELECTION)) if V3_SELECTION.exists() else {}
    for m in a.methods:
        if m in V3:
            agents[m] = load_v3(m, sel)
        elif m == "rl_v2":
            agents[m] = load_agent()
        elif m == "rl_v2_ft":
            agents[m], ep, _ = load_finetuned()
            assert ep >= 200, f"fine-tuning incomplete ({ep} episodes)"
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    si, sn = map(int, a.shard.split("/"))
    if sn > 1:
        out = out.with_name(out.name + f".shard{si}")
    done = set()
    if out.exists():
        done = {(r["manifold"], r["budget"], r["scramble"], r["method"]) for r in map(json.loads, open(out))}
    jobs = [(key, b, k) for key in a.manifolds for b in a.budgets for k in range(a.scrambles)]
    probs = {key: problem(key) for key in a.manifolds}
    t0 = time.time()
    for idx, (key, budget, k) in enumerate(jobs):
        if idx % sn != si:
            continue
        base_T, target, vol, h1 = probs[key]
        for m in a.methods:
            if (key, budget, k, m) in done:
                continue
            t1 = time.time()
            env, sig = run_one(base_T, m, agents, a.seed0 + k, budget)
            rec = dict(manifold=key, budget=budget, scramble=k, method=m, target=target, start=env.start_count,
                       start_sig=hashlib.sha1(str(sig).encode()).hexdigest()[:16], best=env.best_count, steps=env.steps, secs=round(time.time() - t1, 2))
            if k < a.checked:
                rec["check"] = check_manifold(env.mc, vol, h1)
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        print(f"{key} budget {budget} scramble {k} done [{time.time() - t0:.0f}s]", flush=True)


def cmd_summary(a):
    out = pathlib.Path(a.out)
    shards = sorted(out.parent.glob(out.name + ".shard*"))
    if shards:   # collect the files written by parallel `compete --shard i/n` runs
        recs = {}
        for f in ([out] if out.exists() else []) + shards:
            for r in map(json.loads, open(f)):
                recs[(r["manifold"], r["budget"], r["scramble"], r["method"])] = r
        with open(out, "w") as f:
            for k in sorted(recs):
                f.write(json.dumps(recs[k]) + "\n")
        for f in shards:
            f.unlink()
    rows = [json.loads(l) for l in open(out)]
    res = defaultdict(lambda: defaultdict(dict))
    for key in sorted({r["manifold"] for r in rows}):
        for b in sorted({r["budget"] for r in rows}):
            sel = [r for r in rows if r["manifold"] == key and r["budget"] == b]
            starts = defaultdict(set)
            for r in sel:
                starts[r["scramble"]].add(r["start_sig"])
            assert all(len(v) == 1 for v in starts.values()), "methods did not start from the same triangulation"
            for m in sorted({r["method"] for r in sel}):
                v = [r for r in sel if r["method"] == m]
                best = np.array([r["best"] for r in v])
                res[key][str(b)][m] = dict(n=len(v), reached=int((best <= v[0]["target"]).sum()), mean_best=float(best.mean()),
                                           median_best=float(np.median(best)), secs_per_run=float(np.mean([r["secs"] for r in v])),
                                           checks=dict(Counter(r["check"] for r in v if "check" in r)), target=v[0]["target"])
            print(f"{key} budget {b}:")
            for m, s in res[key][str(b)].items():
                print(f"   {m:12s} reached {s['reached']:2d}/{s['n']}  mean best {s['mean_best']:5.1f}  {s['secs_per_run']:.1f} s/run  {s['checks']}")
    json.dump(res, open(out.parent / "large_summary.json", "w"), indent=1)


def cmd_finetune(a):
    ag = copy.deepcopy(load_agent())
    ag.gamma, ag.replay, ag.target_model, ag.n_updates = 0.99, [], None, 0
    ep_done, log = 0, []
    if CKPT_LARGE.exists():
        st = pickle.load(open(CKPT_LARGE, "rb"))
        ag.model, ag.target_model, ag.n_updates = st["model"], st["target_model"], st["n_updates"]
        ag.fitted = True; ag.rng.setstate(st["rng_state"]); ag.replay = st["replay"]
        ep_done, log = st["episode"], st["log"]
        print(f"resuming at episode {ep_done}/{a.episodes}")
    base_T, target, _, _ = problem(a.manifold)
    if ep_done < a.episodes:
        ep_done = run_large_training(ag, base_T, target, ep_done, a.episodes, log, str(CKPT_LARGE), time_limit=a.time_limit)
        save_large_checkpoint(ag, ep_done, log, str(CKPT_LARGE))
    print(f"done {ep_done}/{a.episodes} episodes")
    print_training_summary(log, a.episodes)
    json.dump(log, open(ROOT / "results" / "large_finetune_log.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compete"); c.add_argument("--manifolds", nargs="+", default=["4_1(5,1)", "5_2(7,1)"])
    c.add_argument("--budgets", nargs="+", type=int, default=[180, 600])
    c.add_argument("--scrambles", type=int, default=15); c.add_argument("--seed0", type=int, default=777000)
    c.add_argument("--methods", nargs="+", default=METHODS); c.add_argument("--checked", type=int, default=3)
    c.add_argument("--shard", default="0/1"); c.add_argument("--out", default=str(ROOT / "results" / "large_compete.jsonl"))
    c.set_defaults(f=cmd_compete)
    s = sub.add_parser("summary"); s.add_argument("--out", default=str(ROOT / "results" / "large_compete.jsonl"))
    s.set_defaults(f=cmd_summary)
    f = sub.add_parser("finetune"); f.add_argument("--manifold", default="4_1(5,1)"); f.add_argument("--episodes", type=int, default=200)
    f.add_argument("--time-limit", type=float, default=None); f.set_defaults(f=cmd_finetune)
    args = ap.parse_args(); args.f(args)
