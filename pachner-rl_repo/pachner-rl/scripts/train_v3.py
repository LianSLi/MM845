"""Train a v3 agent (Double DQN with look-ahead features; see pachner/dqn.py and pachner/train_v3.py).

usage: python scripts/train_v3.py --out checkpoints/v3_seed0.pkl [--seed 0] [--episodes 1500] [--set tabu=1.0 gamma=0.99]
Writes <out> (last state, with the training log) and <out>_best.pkl (best validation score; this is the one to use).
A training run takes about 25-40 minutes on one CPU core. Several seeds can run in parallel.
"""
import argparse
import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pachner.train_v3 import DEFAULTS, train  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=DEFAULTS["episodes"])
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (python literals)")
    a = ap.parse_args()
    if pathlib.Path(a.out).resolve().parent == (ROOT / "checkpoints").resolve() and pathlib.Path(a.out).name.startswith("ver2"):
        sys.exit("refusing to overwrite the shipped v2 checkpoint")
    cfg = {"seed": a.seed, "episodes": a.episodes}
    for kv in a.set:
        k, v = kv.split("=", 1)
        assert k in DEFAULTS, f"unknown config key {k}"
        cfg[k] = ast.literal_eval(v)
    print("config:", json.dumps({**DEFAULTS, **cfg}))
    agent, log, val_log = train(cfg, str(pathlib.Path(a.out).resolve()), time_limit=a.time_limit)
    print("validation log:", val_log)
