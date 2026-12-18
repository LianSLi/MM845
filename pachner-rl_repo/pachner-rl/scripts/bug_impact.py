"""How often did the original action list offer moves that cannot be performed?

Replays the original evaluation (legacy action list, original greedy patience 6 and random-walk patience 40) on the
first --seeds seeds of the held-out real trials and counts, per method, the attempted moves that t3mlite refused.
-> results/bug_impact.json

usage: python scripts/bug_impact.py [--seeds 10]
"""
import argparse
import json
import pathlib
import pickle
import random
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pachner_agent  # noqa: E402,F401
from pachner.baselines import greedy_run, random_walk_run, rl_run  # noqa: E402
from pachner.data import load_instances, triangulation_from_isosig  # noqa: E402
from pachner.env import build_mcomplex, env_from_mcomplex, legal_actions  # noqa: E402
from pachner.train import SCRAMBLE_SHRINK_BIAS, _apply_moves  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    agent = pickle.load(open(ROOT / "checkpoints" / "ver2_checkpoint.pkl", "rb"))["agent"]
    inst = load_instances()
    att, fail = Counter(), Counter()
    states, states_bad = 0, 0
    for seed in range(a.seeds):
        for key, e in inst["held_out"].items():
            for K in (5, 10, 20):
                base = triangulation_from_isosig(e["isosigs"][seed % len(e["isosigs"])])
                for m in ("rl", "greedy", "greedy_bal", "greedy_plateau", "random"):
                    mc = build_mcomplex(base)
                    _apply_moves(mc, K, random.Random(seed), SCRAMBLE_SHRINK_BIAS)
                    env = env_from_mcomplex(mc, 40 + 3 * K, legacy=True)
                    step = env.step

                    def counted(action, step=step, m=m):
                        global states, states_bad
                        if m == "greedy":    # how many visited states offer a move that cannot succeed
                            acts = legal_actions(env.mc, legacy=True)
                            states += 1
                            states_bad += len(acts) != len(legal_actions(env.mc)) - sum(x[0] == '4-4' for x in legal_actions(env.mc)) // 2
                        r, d, ok = step(action)
                        att[m, action[0]] += 1
                        fail[m, action[0]] += not ok
                        return r, d, ok
                    env.step = counted
                    if m == "rl":
                        rl_run(env, agent, 0.05, 10_000 + seed)
                    elif m == "random":
                        random_walk_run(env, 30_000 + seed, patience=40, shrink_bias=0.3)
                    else:
                        fb = {"greedy": "flat", "greedy_bal": "balanced", "greedy_plateau": "plateau"}[m]
                        greedy_run(env, random.Random({"greedy": 20_000, "greedy_bal": 40_000, "greedy_plateau": 50_000}[m] + seed),
                                   fb, patience=6)
    out = {"seeds": a.seeds, "states_with_impossible_moves": states_bad / max(1, states), "per_method": {}}
    for m in ("rl", "greedy", "greedy_bal", "greedy_plateau", "random"):
        tot = sum(v for (mm, _), v in att.items() if mm == m)
        bad = sum(v for (mm, _), v in fail.items() if mm == m)
        out["per_method"][m] = {"attempted": tot, "failed": bad, "failed_frac": bad / max(1, tot),
                                **{f"failed_{k}": fail[m, k] for k in ("3-2", "4-4", "2-3")}}
        print(f"{m:15s} {bad:5d}/{tot:5d} attempted moves failed ({100 * bad / max(1, tot):.1f}%)  "
              f"3-2: {fail[m, '3-2']}  4-4: {fail[m, '4-4']}  2-3: {fail[m, '2-3']}")
    print(f"greedy visited {states} states; {100 * out['states_with_impossible_moves']:.1f}% offered an impossible move")
    json.dump(out, open(ROOT / "results" / "bug_impact.json", "w"), indent=1)
