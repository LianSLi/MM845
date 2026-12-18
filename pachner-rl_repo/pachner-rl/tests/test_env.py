"""Checks of the environment. Run:  python tests/test_env.py   (or pytest tests/)

1. every action returned by legal_actions() succeeds;
2. move_effect() predicts the exact multiset of edge valences after every legal move;
3. the two 4-4 moves on an edge give different triangulations (both diagonals are offered);
4. the light rebuild used by the environment gives the same action list as Mcomplex.rebuild();
5. the legacy action list still reproduces the original scramble generator.
"""
import pathlib
import random
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import snappy  # noqa: E402
from snappy.snap.t3mlite.arrow import Arrow  # noqa: E402

from pachner.data import load_instances, triangulation_from_isosig  # noqa: E402
from pachner.env import apply_action, build_mcomplex, legal_actions, move_effect  # noqa: E402
from pachner.train import SCRAMBLE_SHRINK_BIAS, _apply_moves  # noqa: E402


def _translate(action, mc_from, mc_to):
    """The same move on a copy of the complex (copies keep the order of tetrahedra and edges)."""
    k = action[0]
    if k == '2-3':
        return ('2-3', mc_to.Tetrahedra[action[1].Index], action[2])
    e = mc_to.Edges[mc_from.Edges.index(action[1])]
    if k == '3-2':
        return ('3-2', e)
    a = action[2]
    return ('4-4', e, Arrow(a.Edge, a.Face, mc_to.Tetrahedra[a.Tetrahedron.Index]))


def predicted_valences(mc, action):
    dn, ch, newv, removed = move_effect(action)
    vals = Counter()
    for e in mc.Edges:
        if e is removed:
            continue
        vals[e.valence() + ch.get(e, 0)] += 1
    if newv is not None:
        vals[newv] += 1
    return len(mc.Tetrahedra) + dn, vals


def starts():
    inst = load_instances()
    for key, e in list(inst["held_out"].items())[:3] + list(inst["train"].items())[:3]:
        for seed in range(2):
            mc = build_mcomplex(triangulation_from_isosig(e["isosigs"][seed]))
            _apply_moves(mc, 12, random.Random(seed), SCRAMBLE_SHRINK_BIAS)
            yield mc
    for name in ("m004", "s912"):
        mc = build_mcomplex(snappy.Manifold(name))
        _apply_moves(mc, 10, random.Random(3), SCRAMBLE_SHRINK_BIAS)
        yield mc


def test_move_effect_and_legality():
    n_checked = Counter()
    for mc in starts():
        for a in legal_actions(mc):
            if a[0] == '2-3' and n_checked['2-3'] > 400 and random.random() < 0.7:
                continue
            n_pred, v_pred = predicted_valences(mc, a)
            cp = mc.copy(); cp.rebuild()
            assert apply_action(cp, _translate(a, mc, cp)), f"legal move failed: {a[0]}"
            assert len(cp.Tetrahedra) == n_pred
            assert Counter(e.valence() for e in cp.Edges) == v_pred, f"valence prediction wrong for {a[0]}"
            n_checked[a[0]] += 1
    assert min(n_checked.values()) > 10, n_checked
    print("move_effect exact on", dict(n_checked))


def test_both_diagonals():
    found = 0
    for mc in starts():
        acts = [a for a in legal_actions(mc) if a[0] == '4-4']
        for a, b in zip(acts[::2], acts[1::2]):
            assert a[1] is b[1]
            sigs = []
            for x in (a, b):
                cp = mc.copy(); cp.rebuild(); apply_action(cp, _translate(x, mc, cp)); sigs.append(cp.isosig())
            found += sigs[0] != sigs[1]
    assert found > 0
    print("4-4 pairs giving different triangulations:", found)


def _describe(actions):
    out = []
    for a in actions:
        if a[0] == '2-3':
            out.append(('2-3', a[1].Index, a[2]))
        else:
            out.append((a[0], a[1].Index) + ((a[2].Tetrahedron.Index, a[2].Edge, a[2].Face) if len(a) > 2 else ()))
    return out


def test_light_rebuild_matches_full():
    e = load_instances()["held_out"]["5_2(7,1)"]
    full = build_mcomplex(triangulation_from_isosig(e["isosigs"][0]))
    light = build_mcomplex(triangulation_from_isosig(e["isosigs"][0]))
    rng = random.Random(5)
    for step in range(80):
        A, B = legal_actions(full), legal_actions(light)
        assert _describe(A) == _describe(B), f"action lists differ at step {step}"
        i = rng.randrange(len(A))
        assert apply_action(full, A[i], rebuild=True) and apply_action(light, B[i], rebuild="light")
    print("light rebuild ok over 80 random moves; final size", len(light.Tetrahedra))


def test_legacy_scramble_unchanged():
    # the first start of the stored real-trial results: 4_1(7,2), K=5, seed 0 -> 13 tetrahedra
    e = load_instances()["held_out"]["4_1(7,2)"]
    mc = build_mcomplex(triangulation_from_isosig(e["isosigs"][0]))
    _apply_moves(mc, 5, random.Random(0), SCRAMBLE_SHRINK_BIAS)
    assert len(mc.Tetrahedra) == 13, len(mc.Tetrahedra)


if __name__ == "__main__":
    test_move_effect_and_legality()
    test_both_diagonals()
    test_light_rebuild_matches_full()
    test_legacy_scramble_unchanged()
    print("OK")
