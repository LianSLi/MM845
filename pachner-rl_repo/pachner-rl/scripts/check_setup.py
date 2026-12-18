"""Sanity check of the environment (~15 s): imports, checkpoint loading, isosig round trip, one rollout per method,
and a spot check that the exact move look-ahead matches real moves (the full check is tests/test_env.py)."""
import pathlib
import pickle
import random
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy, sklearn, snappy  # noqa: E401,E402

import pachner_agent  # noqa: E402,F401  (module name stored in the v2 pickle)
from pachner.baselines import greedy_run, lookahead_greedy_run, rl_run, rl_v3_run  # noqa: E402
from pachner.data import load_instances, triangulation_from_isosig  # noqa: E402
from pachner.env import apply_action, build_mcomplex, env_from_mcomplex, legal_actions, move_effect  # noqa: E402
from pachner.train import SCRAMBLE_SHRINK_BIAS, _apply_moves  # noqa: E402

print(f"snappy {snappy.__version__}  numpy {numpy.__version__}  scikit-learn {sklearn.__version__}  python {sys.version.split()[0]}")
inst = load_instances()
e = inst["large"]["4_1(5,1)"]
T = triangulation_from_isosig(e["isosig"])
assert T.num_tetrahedra() == e["target"] and T.num_cusps() == 0, "isosig round trip failed"

# look-ahead spot check on a scrambled start
mc = build_mcomplex(T); _apply_moves(mc, 10, random.Random(1), SCRAMBLE_SHRINK_BIAS)
for a in legal_actions(mc)[::3]:
    dn, ch, newv, removed = move_effect(a)
    pred = Counter(x.valence() + ch.get(x, 0) for x in mc.Edges if x is not removed)
    if newv:
        pred[newv] += 1
    cp = mc.copy(); cp.rebuild()
    k = a[0]
    b = (k, cp.Tetrahedra[a[1].Index], a[2]) if k == "2-3" else (k, cp.Edges[mc.Edges.index(a[1])], *([a[2].copy()] if k == "4-4" else []))
    if k == "4-4":
        b[2].Tetrahedron = cp.Tetrahedra[a[2].Tetrahedron.Index]
    assert apply_action(cp, b), "a listed move failed"
    assert Counter(x.valence() for x in cp.Edges) == pred, "look-ahead mismatch"

agents = {"rl_v2": pickle.load(open(ROOT / "checkpoints" / "ver2_checkpoint.pkl", "rb"))["agent"]}
v3 = ROOT / "checkpoints" / "v3" / "v3_seed0_best.pkl"
if v3.exists():
    agents["rl_v3"] = pickle.load(open(v3, "rb"))["agent"]
else:
    print("note: no v3 checkpoint found (run scripts/train_v3_all.sh)")
res = {}
for name in list(agents) + ["greedy", "greedy_look"]:
    mc = build_mcomplex(T); _apply_moves(mc, 10, random.Random(1), SCRAMBLE_SHRINK_BIAS)
    env = env_from_mcomplex(mc, 70)
    if name == "rl_v2":
        rl_run(env, agents[name], 0.05, 1)
    elif name == "rl_v3":
        rl_v3_run(env, agents[name], 0.0, 1)
    elif name == "greedy":
        greedy_run(env, random.Random(1))
    else:
        lookahead_greedy_run(env, random.Random(1))
    res[name] = (env.start_count, env.best_count)
print("scramble start -> best reached (target %d): " % e["target"], res)
print("OK")
