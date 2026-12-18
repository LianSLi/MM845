"""Model selection for the v3 agents on the validation set (training fillings only; the held-out test fillings are never
used for any choice) -> checkpoints/v3/selection.json.

For every trained agent (and for the ensemble of the three seeds of each family) it chooses the decision-time tabu
weight from --tabus. It also scores the look-ahead greedy baseline and the two untrained agents on the same set
-> results/validation_baselines.json.

usage: python scripts/select_v3.py [--tabus 0 0.25 0.5 1 2] [--only rl_v3p_s0 ...]
"""
import argparse
import json
import pathlib
import pickle
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pachner.baselines import _DN, _N3, LOOK_TABU  # noqa: E402
from pachner.dqn import DQNAgent, EnsembleAgent  # noqa: E402
from pachner.train_v3 import Pools, validate, validation_set  # noqa: E402

V3 = ROOT / "checkpoints" / "v3"
AGENTS = {f"rl_v3_s{s}": f"v3_seed{s}_best.pkl" for s in range(3)}
AGENTS.update({f"rl_v3p_s{s}": f"v3_prior_seed{s}_best.pkl" for s in range(3)})
ENSEMBLES = {"rl_v3_ens": [f"rl_v3_s{s}" for s in range(3)], "rl_v3p_ens": [f"rl_v3p_s{s}" for s in range(3)]}


class LookaheadGreedy:
    """The look-ahead greedy baseline behind the agent interface used by validate()."""
    def choose(self, actions, X, hashes, visits, eps, rng, tabu=None):
        score = -3.0 * X[:, _DN] + 2.0 * X[:, _N3] - LOOK_TABU * np.array([visits.get(h, 0) for h in hashes])
        best = np.flatnonzero(score >= score.max() - 1e-9)
        return int(rng.choice(list(best)))


def load_v3(name, sel):
    """The agent called `name` in selection.json (a single checkpoint or an ensemble), with its chosen tabu."""
    e = sel[name]
    if name in ENSEMBLES:
        agent = EnsembleAgent([pickle.load(open(V3 / f, "rb"))["agent"] for f in e["checkpoint"]])
    else:
        agent = pickle.load(open(V3 / e["checkpoint"], "rb"))["agent"]
    agent.tabu = e["tabu"]
    return agent


def select(name, checkpoint, agent, episode, tabus, pools, jobs):
    t0 = time.time()
    res = {str(tb): validate(agent, pools, jobs, eps=0.0, tabu=tb) for tb in tabus}
    best = max(res, key=lambda k: (res[k][0], -res[k][1], -abs(float(k) - agent.tabu)))
    print(f"{name:11s} episode {episode}  " + "  ".join(f"tabu {k}: {v[0]:.2f}/{v[1]:.2f}" for k, v in res.items())
          + f"  -> tabu {best}  [{time.time() - t0:.0f}s]", flush=True)
    return dict(checkpoint=checkpoint, episode=episode, tabu=float(best), validation=res[best], all=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabus", nargs="+", type=float, default=[0.0, 0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=str(V3 / "selection.json"), help="(parallel runs: write elsewhere, then --merge)")
    ap.add_argument("--merge", nargs="*", default=None, help="merge these partial selection files into selection.json and exit")
    a = ap.parse_args()
    if a.merge:
        sel = {}
        for f in a.merge:
            sel.update(json.load(open(f)))
        json.dump(sel, open(V3 / "selection.json", "w"), indent=1)
        sys.exit(0)
    pools = Pools()
    jobs = validation_set(pools)
    base_path = ROOT / "results" / "validation_baselines.json"
    if not base_path.exists():
        vb = {"greedy_look": validate(LookaheadGreedy(), pools, jobs),
              "untrained": {"rl_v3": validate(DQNAgent(tabu=0.5), pools, jobs)[0],
                            "rl_v3p": validate(DQNAgent(tabu=1.0, prior_w=1.0), pools, jobs)[0]}}
        json.dump(vb, open(base_path, "w"), indent=1)
        print("validation baselines:", vb, flush=True)
    out_path = pathlib.Path(a.out)
    sel = json.load(open(out_path)) if out_path.exists() else {}
    if out_path != V3 / "selection.json" and (V3 / "selection.json").exists():
        sel = {**json.load(open(V3 / "selection.json")), **sel}
    for name, fn in AGENTS.items():
        if (a.only and name not in a.only) or not (V3 / fn).exists():
            continue
        st = pickle.load(open(V3 / fn, "rb"))
        sel[name] = select(name, fn, st["agent"], st["episode"], a.tabus, pools, jobs)
        json.dump(sel, open(out_path, "w"), indent=1)
    for name, members in ENSEMBLES.items():
        if (a.only and name not in a.only) or not all(m in sel for m in members):
            continue
        files = [sel[m]["checkpoint"] for m in members]
        agent = EnsembleAgent([pickle.load(open(V3 / f, "rb"))["agent"] for f in files])
        sel[name] = select(name, files, agent, None, a.tabus, pools, jobs)
        json.dump(sel, open(out_path, "w"), indent=1)
