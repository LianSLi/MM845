"""v3 training: one Double-DQN agent (pachner.dqn) on a mixed curriculum.

Episode kinds (the held-out test fillings are never used):
  synthetic : a minimal census triangulation (m003, m004, m015, m032, s912) scrambled by 2..35 moves; target = its size
  real      : a pooled start triangulation of a training filling plus K = 0..25 growth-biased moves; target = best known
  grow      : a pooled start of a training filling grown by 2-3/4-4 moves to up to 60 tetrahedra (the 100-tetrahedron
              benchmark generator); target = best known; budget 2-6 moves per excess tetrahedron (at most 300)
The kinds and sizes follow a curriculum over the first 60% of the episodes. Model selection uses a fixed
validation set built from the *training* fillings only (different seeds), never the test instances.
"""
import os
import pickle
import random
import time

import numpy as np
import snappy

from pachner.data import load_instances, triangulation_from_isosig
from pachner.dqn import DQNAgent
from pachner.env import build_mcomplex, env_from_mcomplex
from pachner.large import grow_to_exact_tets
from pachner.train import SCRAMBLE_SHRINK_BIAS, SYNTHETIC_MANIFOLDS, _apply_moves

DEFAULTS = dict(episodes=1500, seed=0, hidden=(64, 64), gamma=0.97, lr=5e-4, n_step=3, batch_size=64,
                buffer_size=20000, warmup=1000, target_sync=400, tabu=0.5, success_bonus=2.0,
                eps_start=0.5, eps_end=0.05, mix=(0.25, 0.5, 0.25), val_every=250, train_every=2, prior_w=0.0,
                grow_max=60, budget_max=300, terminate_at_target=True)


class Pools:
    def __init__(self):
        inst = load_instances()
        self.train = [(k, e) for k, e in sorted(inst["train"].items())]
        self.synth = {}
        for name in SYNTHETIC_MANIFOLDS:
            M = snappy.Manifold(name)
            self.synth[name] = (M, len(build_mcomplex(M.copy()).Tetrahedra))


def curriculum(ep, total):
    return min(1.0, ep / (0.6 * total))


def make_episode(kind, f, rng, pools, grow_max=60, budget_max=300):
    if kind == "synth":
        name = rng.choice(SYNTHETIC_MANIFOLDS)
        M, target = pools.synth[name]
        d = rng.randint(2, int(round(8 + f * 27)))
        mc = build_mcomplex(M.copy())
        _apply_moves(mc, d, rng, SCRAMBLE_SHRINK_BIAS)
        return env_from_mcomplex(mc, min(45, 3 * d + 10)), target, f"syn {name} d{d}"
    key, e = rng.choice(pools.train)
    base = triangulation_from_isosig(rng.choice(e["isosigs"]))
    if kind == "real":
        K = rng.randint(0, int(round(5 + f * 20)))
        mc = build_mcomplex(base)
        _apply_moves(mc, K, rng, SCRAMBLE_SHRINK_BIAS)
        return env_from_mcomplex(mc, 40 + 3 * K), e["best_known"], f"real {key} K{K}"
    n0 = base.num_tetrahedra()
    N = rng.randint(n0 + 5, max(n0 + 6, int(round(25 + f * (grow_max - 25)))))
    mc, _ = grow_to_exact_tets(base, N, seed=rng.randrange(10 ** 9), four_four_probability=0.2)
    excess = N - e["best_known"]
    budget = int(min(budget_max, max(40, rng.choice((2, 4, 6)) * excess)))
    return env_from_mcomplex(mc, budget), e["best_known"], f"grow {key} N{N}"


def run_episode(agent, env, target, eps, rng, train=True, bonus=2.0, tabu=None, train_every=2, terminate=True):
    """One episode. With terminate=True the episode ends with a bonus when the target size is reached (the original
    design); with terminate=False there is no bonus and the episode runs to its budget, so the return depends only on
    what the agent observes (the target itself is never part of the state)."""
    traj = []
    acts, X, hashes = env.obs_v3()
    succeeded = env.tet_count() <= target
    while acts and not (succeeded and terminate):
        i = agent.choose(acts, X, hashes, env.visits, eps, rng, tabu=tabu)
        r, done, ok = env.step(acts[i])
        if env.tet_count() <= target:
            succeeded = True
            if terminate:
                r += bonus; done = True
        acts2, X2, hashes2 = env.obs_v3() if not done else ([], None, [])
        if train:
            traj.append((X[i].copy(), r, X2 if acts2 else None, done or not acts2))
            if env.steps % train_every == 0:
                agent.train_step()
        acts, X, hashes = acts2, X2, hashes2
        if done:
            break
    if train and traj:
        agent.push_episode(traj)
    return succeeded


# ------------------------------------------------------------------ validation (training fillings only)
def validation_set(pools, n_seeds=2):
    jobs = []
    for key, e in pools.train:
        for K in (10, 20):
            for s in range(n_seeds):
                jobs.append(("real", key, K, 7000 + s))
    for key, e in pools.train[::2]:
        jobs.append(("grow", key, 45, 8000))
    return jobs


def validate(agent, pools, jobs, eps=0.0, tabu=None):
    train = dict(pools.train)
    succ, excess = [], []
    for kind, key, size, seed in jobs:
        e = train[key]
        base = triangulation_from_isosig(e["isosigs"][seed % len(e["isosigs"])])
        if kind == "real":
            mc = build_mcomplex(base)
            _apply_moves(mc, size, random.Random(seed), SCRAMBLE_SHRINK_BIAS)
            env = env_from_mcomplex(mc, 40 + 3 * size)
        else:
            mc, _ = grow_to_exact_tets(base, size, seed=seed)
            env = env_from_mcomplex(mc, 4 * (size - e["best_known"]))
        rng = random.Random(seed)
        acts, X, hashes = env.obs_v3()
        while acts:
            i = agent.choose(acts, X, hashes, env.visits, eps, rng, tabu=tabu)
            _, done, _ = env.step(acts[i])
            if done or env.best_count <= e["best_known"]:
                break
            acts, X, hashes = env.obs_v3()
        succ.append(env.best_count <= e["best_known"])
        excess.append(env.best_count - e["best_known"])
    return float(np.mean(succ)), float(np.mean(excess))


# ------------------------------------------------------------------ main loop
def save(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def train(cfg, out_path, time_limit=None, log_every=25):
    cfg = {**DEFAULTS, **cfg}
    rng = random.Random(cfg["seed"])
    pools = Pools()
    val_jobs = validation_set(pools)
    agent = DQNAgent(hidden=tuple(cfg["hidden"]), gamma=cfg["gamma"], lr=cfg["lr"], seed=cfg["seed"],
                     n_step=cfg["n_step"], batch_size=cfg["batch_size"], buffer_size=cfg["buffer_size"],
                     warmup=cfg["warmup"], target_sync=cfg["target_sync"], tabu=cfg["tabu"], prior_w=cfg["prior_w"])
    log, val_log = [], []
    best = (-1.0, 0.0)
    t0 = time.time()
    total = cfg["episodes"]
    for ep in range(total):
        if time_limit is not None and time.time() - t0 > time_limit:
            break
        f = curriculum(ep, total)
        eps = cfg["eps_start"] + f * (cfg["eps_end"] - cfg["eps_start"])
        ps, pr, pg = cfg["mix"]
        pg_now = pg * min(1.0, 0.3 + f)                # fewer large episodes at the start
        u = rng.random() * (ps + pr + pg_now)
        kind = "synth" if u < ps else ("real" if u < ps + pr else "grow")
        env, target, tag = make_episode(kind, f, rng, pools, cfg["grow_max"], cfg["budget_max"])
        start = env.start_count
        te = time.time()
        ok = run_episode(agent, env, target, eps, rng, train=True, bonus=cfg["success_bonus"], train_every=cfg["train_every"],
                         terminate=cfg["terminate_at_target"])
        log.append(dict(ep=ep, kind=kind, tag=tag, start=start, best=env.best_count, target=target,
                        success=int(ok), steps=env.steps, eps=round(eps, 3), secs=round(time.time() - te, 2)))
        if (ep + 1) % log_every == 0:
            last = log[-log_every:]
            by = {k: [r["success"] for r in last if r["kind"] == k] for k in ("synth", "real", "grow")}
            print(f"ep {ep + 1:5d} eps {eps:.2f} | " + " ".join(f"{k} {np.mean(v):.2f} ({len(v)})" for k, v in by.items() if v)
                  + f" | updates {agent.n_updates} | {time.time() - t0:.0f}s", flush=True)
        if (ep + 1) % cfg["val_every"] == 0 or ep + 1 == total:
            sv, ex = validate(agent, pools, val_jobs)
            val_log.append(dict(ep=ep + 1, success=sv, excess=ex, secs=round(time.time() - t0)))
            print(f"   validation after {ep + 1}: success {sv:.3f}, mean excess {ex:.2f}", flush=True)
            if (sv, -ex) > best:
                best = (sv, -ex)
                save({"agent": agent.lightweight(), "episode": ep + 1, "config": cfg, "validation": val_log[-1]},
                     out_path.replace(".pkl", "_best.pkl"))
            save({"agent": agent.lightweight(), "episode": ep + 1, "config": cfg, "log": log, "val_log": val_log},
                 out_path)
    return agent, log, val_log
