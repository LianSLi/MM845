"""Pachner-move environment built on SnapPy's t3mlite Mcomplex (moves 2-3, 3-2, 4-4).

Action tuples:  ('2-3', tet, face)   ('3-2', edge)   ('4-4', edge, arrow)
The arrow of a 4-4 move fixes which of the two diagonals of the octahedron becomes the new edge
(t3mlite convention: the head of the arrow is an endpoint of the new diagonal).

`legal_actions(mc)` lists only moves that t3mlite will actually perform. The original code
(`legacy=True`) also listed 3-2 and 4-4 moves on edges whose surrounding tetrahedra are not distinct;
those moves always fail, so greedy searches could spend many steps retrying an impossible 3-2 move.
It also offered only one of the two 4-4 diagonals. The legacy list is kept for one purpose: replaying
the original scramble generator, so that every evaluation starts from the same triangulations as before.

`move_effect(action)` computes, without applying the move, exactly how every edge valence changes.
This gives the agent (and the look-ahead greedy baseline) an exact one-move look-ahead at the cost of a
few dictionary updates per move; tests/test_env.py checks it against the real moves.
"""
import random
from collections import Counter

import numpy as np
from snappy.snap import t3mlite as t3m
from snappy.snap.t3mlite import Mcomplex
from snappy.snap.t3mlite.arrow import Arrow
from snappy.snap.t3mlite.simplex import LeftFace, OneSubsimplices, RightFace, ZeroSubsimplices

STEP_COST = 0.02
MAX_VALENCE_BUCKET = 10


def build_mcomplex(snappy_triangulation):
    mc = Mcomplex(snappy_triangulation)
    mc.rebuild()
    return mc


# ----------------------------------------------------------------------------------------------- actions
def legal_actions(mc, legacy=False):
    actions = []
    seen_faces = set()
    for tet in mc.Tetrahedra:
        for F in t3m.TwoSubsimplices:
            face_obj = tet.Class[F]
            if face_obj.Index in seen_faces:
                continue
            seen_faces.add(face_obj.Index)
            if tet.Neighbor[F] is tet:
                continue
            actions.append(('2-3', tet, F))
    for e in mc.Edges:
        val = e.valence()
        if val not in (3, 4):
            continue
        if legacy:
            actions.append(('3-2', e) if val == 3 else ('4-4', e))
            continue
        if e.IntOrBdry != 'int' or not e.distinct():
            continue
        if val == 3:
            actions.append(('3-2', e))
        else:
            c = e.Corners[0]
            s, tet = c.Subsimplex, c.Tetrahedron
            actions.append(('4-4', e, Arrow(s, RightFace[s], tet)))
            actions.append(('4-4', e, Arrow(s, LeftFace[s], tet)))
    return actions


def light_rebuild(mc):
    """Rebuild the face and edge classes only (what the moves, legal_actions and the features use).

    Mcomplex.rebuild() also rebuilds vertex classes, the one-skeleton and vertex-link genera, which take about half
    its time and are not needed here; faces and edges come out in the same order as with rebuild().
    Call mc.rebuild() before using anything vertex-related (e.g. snappy_manifold()).
    """
    for tet in mc.Tetrahedra:
        tet.clear_Class()
    for face in mc.Faces:
        face.erase()
    for edge in mc.Edges:
        edge.erase()
    for vertex in mc.Vertices:
        vertex.erase()
    mc.Faces, mc.Edges, mc.Vertices = [], [], []
    for i, tet in enumerate(mc.Tetrahedra):
        tet.Index = i
    mc.build_face_classes()
    mc.build_edge_classes()


def apply_action(mc, action, rebuild=True):
    """Apply a move in place. Returns True if t3mlite performed it.
    rebuild: True = full Mcomplex.rebuild(), "light" = light_rebuild(), False = none."""
    kind = action[0]
    try:
        if kind == '2-3':
            ok = mc.two_to_three(action[2], action[1], must_succeed=False)
        elif kind == '3-2':
            ok = mc.three_to_two(action[1].get_arrow(), must_succeed=False)
        else:
            arrow = action[2] if len(action) > 2 else action[1].get_arrow()
            ok = mc.four_to_four(arrow.copy(), must_succeed=False)
    except Exception:
        ok = False
    if ok and rebuild:
        if rebuild == "light":
            light_rebuild(mc)
        else:
            mc.rebuild()
    return bool(ok)


def _vertices(mask):
    return [v for v in ZeroSubsimplices if mask & v]


def move_effect(action):
    """Exact effect of a move on the edge valences, computed without applying it.

    Returns (dn, changes, new_valence, removed): dn is the change in the number of tetrahedra, changes maps
    each existing Edge whose valence changes to the change, new_valence is the valence of the edge the move
    creates (None for 3-2) and removed is the Edge the move destroys (None for 2-3).
    Bookkeeping is per corner (tetrahedron, edge), so it is exact even when edges of the star are identified.
    """
    kind = action[0]
    ch = {}
    if kind == '2-3':
        # tets dabc, eabc -> abde, bcde, cade: each face-edge corner pair becomes one corner (-1),
        # each of the six side corners becomes two (+1), and the new edge de has valence 3.
        tet, F = action[1], action[2]
        other, g = tet.Neighbor[F], tet.Gluing[F]
        opp = 15 ^ F
        opp2 = g.image(opp)
        for v in _vertices(F):
            e = tet.Class[F ^ v]; ch[e] = ch.get(e, 0) - 1
            e = tet.Class[opp | v]; ch[e] = ch.get(e, 0) + 1
            e = other.Class[opp2 | g.image(v)]; ch[e] = ch.get(e, 0) + 1
        return 1, ch, 3, None
    edge = action[1]
    if kind == '3-2':
        # inverse of the above: the edge opposite the axis in each tet gains a corner (+1),
        # each side position (two corners now, one after) loses one; counted in half-units.
        for c in edge.Corners:
            T, m = c.Tetrahedron, c.Subsimplex
            o = 15 ^ m
            e = T.Class[o]; ch[e] = ch.get(e, 0) + 2
            for s in OneSubsimplices:
                if s != m and s != o:
                    e = T.Class[s]; ch[e] = ch.get(e, 0) - 1
        ch.pop(edge, None)
        return -1, {e: d // 2 for e, d in ch.items() if d}, None, edge
    # 4-4 around axis tb with equator v0 v1 v2 v3 and new diagonal v0 v2: every equator corner
    # gains one corner (+1), side positions at v1, v3 lose one (-1), side positions at v0, v2 are unchanged.
    a = (action[2] if len(action) > 2 else edge.get_arrow()).copy()
    for i in range(4):
        T, h, t = a.Tetrahedron, a.head(), a.tail()
        e = T.Class[h | t]; ch[e] = ch.get(e, 0) + 2
        off = t if i % 2 == 0 else h            # the equator vertex of this tet that is not on the new diagonal
        for x in _vertices(a.Edge):
            e = T.Class[x | off]; ch[e] = ch.get(e, 0) - 1
        a.next()
    ch.pop(edge, None)
    return 0, {e: d // 2 for e, d in ch.items() if d}, 4, edge


# ----------------------------------------------------------------------------------------------- features
# v2 features (used by the original agent, checkpoints/ver2_checkpoint.pkl)
def _face_edge_valences(tet, F):
    verts_on_face = [v for v in (1, 2, 4, 8) if F & v]
    edge_masks = [F ^ v for v in verts_on_face]
    return [tet.Class[em].valence() for em in edge_masks]


def action_features(action):
    kind = action[0]
    is23 = float(kind == '2-3'); is32 = float(kind == '3-2'); is44 = float(kind == '4-4')
    if kind == '2-3':
        delta = 1.0; vals = _face_edge_valences(action[1], action[2])
    elif kind == '3-2':
        delta = -1.0; vals = [3]
    else:
        delta = 0.0; vals = [4]
    vmean = min(np.mean(vals), MAX_VALENCE_BUCKET) / MAX_VALENCE_BUCKET
    vmax = min(np.max(vals), MAX_VALENCE_BUCKET) / MAX_VALENCE_BUCKET
    return np.array([is23, is32, is44, delta / 3.0, vmean, vmax], dtype=np.float32)


def state_features(mc, start_count, steps_left, max_steps):
    n = len(mc.Tetrahedra)
    valences = [e.valence() for e in mc.Edges]
    m = max(len(valences), 1)
    frac_le3 = sum(v <= 3 for v in valences) / m
    frac_4 = sum(v == 4 for v in valences) / m
    frac_ge6 = sum(v >= 6 for v in valences) / m
    return np.array([n / start_count, steps_left / max_steps, frac_le3, frac_4,
                      frac_ge6, len(valences) / max(1, start_count)], dtype=np.float32)


# v3 features: valence histogram of the state and the exact valence changes of each move.
# Buckets: valence 1, 2, 3, 4, 5, 6, >=7.
N_BUCKETS = 7
_ZOB = [random.Random(1234 + v).getrandbits(62) for v in range(256)]
_ZOB_N = random.Random(99).getrandbits(62)
_MASK = (1 << 62) - 1


def _bucket(v):
    return min(v, N_BUCKETS) - 1


def valence_hash(n, valences):
    """Order-independent hash of (number of tetrahedra, multiset of edge valences)."""
    h = n * _ZOB_N
    for v in valences:
        h += _ZOB[min(v, 255)]
    return h & _MASK


def observe_v3(mc, actions, start_count, steps_left, max_steps, best_count):
    """Feature matrix (one row per action) for the v3 agent, and the valence hash of each after-state.

    State part (11): valence histogram (fractions of edges, 7 buckets), n/n0, n/best-so-far, steps left,
                     10/(n+10) (a bounded absolute size).
    Move part (14):  type one-hot (3), change in n, change of the edge count in each valence bucket (7),
                     number of 3-2 moves after the move (capped, /4) and whether there is one,
                     smallest valence created (/10).
    """
    n = len(mc.Tetrahedra)
    val = {e: e.valence() for e in mc.Edges}
    hist = np.zeros(N_BUCKETS, dtype=np.float32)
    for v in val.values():
        hist[_bucket(v)] += 1
    m = max(1, len(val))
    s = np.concatenate([hist / m, np.array([n / start_count, n / max(1, best_count), steps_left / max_steps,
                                            10.0 / (n + 10.0)], dtype=np.float32)])
    h0 = valence_hash(n, val.values())
    n3 = int(hist[2])
    zob, zn, nb = _ZOB, _ZOB_N, N_BUCKETS
    rows, hashes = [], []
    for a in actions:
        dn, ch, newv, removed = move_effect(a)
        d = [0, 0, 0, 0, 0, 0, 0]
        h = h0 + dn * zn
        vmin = 99
        for e, dv in ch.items():
            old = val[e]; new = old + dv
            d[(old if old < nb else nb) - 1] -= 1; d[(new if new < nb else nb) - 1] += 1
            h += zob[new if new < 255 else 255] - zob[old if old < 255 else 255]
            if new < vmin:
                vmin = new
        if newv is not None:
            d[newv - 1] += 1; h += zob[newv]
            if newv < vmin:
                vmin = newv
        if removed is not None:
            old = val[removed]
            d[(old if old < nb else nb) - 1] -= 1; h -= zob[old if old < 255 else 255]
        k = a[0]
        n3_after = n3 + d[2]
        rows.append((k == '2-3', k == '3-2', k == '4-4', dn, d[0] / 3, d[1] / 3, d[2] / 3, d[3] / 3, d[4] / 3,
                     d[5] / 3, d[6] / 3, min(n3_after, 4) / 4, n3_after > 0, min(vmin, 10) / 10))
        hashes.append(h & _MASK)
    X = np.empty((len(actions), s.size + 14), dtype=np.float32)
    X[:, :s.size] = s
    if rows:
        X[:, s.size:] = np.array(rows, dtype=np.float32)
    return X, hashes


V3_DIM = 11 + 14


# ----------------------------------------------------------------------------------------------- env
class PachnerEnv:
    def __init__(self, snappy_triangulation, max_steps=40):
        self._init(build_mcomplex(snappy_triangulation), max_steps)

    def _init(self, mc, max_steps, legacy=False):
        self.mc = mc
        self.legacy = legacy             # True: the original (buggy) action list, only to replay old results
        self.start_count = len(mc.Tetrahedra)
        self.max_steps = max_steps
        self.steps = 0
        self.best_count = self.start_count
        self.move_counts = Counter()
        self.visits = Counter()          # valence hashes of the states visited in this episode
        self.visits[self.state_hash()] += 1

    def current_actions(self):
        return legal_actions(self.mc, legacy=self.legacy)

    def state_hash(self):
        return valence_hash(len(self.mc.Tetrahedra), (e.valence() for e in self.mc.Edges))

    def obs(self, actions=None):
        if actions is None:
            actions = self.current_actions()
        s = state_features(self.mc, self.start_count, self.max_steps - self.steps, self.max_steps)
        return s, actions

    def obs_v3(self, actions=None):
        if actions is None:
            actions = self.current_actions()
        X, hashes = observe_v3(self.mc, actions, self.start_count, self.max_steps - self.steps,
                               self.max_steps, self.best_count)
        return actions, X, hashes

    def step(self, action):
        prev = len(self.mc.Tetrahedra)
        self.move_counts[action[0]] += 1  # attempted moves, by type
        ok = apply_action(self.mc, action, rebuild="light")
        new = len(self.mc.Tetrahedra)
        self.best_count = min(self.best_count, new)
        self.steps += 1
        if ok:
            self.visits[self.state_hash()] += 1
        reward = (prev - new) - STEP_COST if ok else -1.0
        done = (self.steps >= self.max_steps) or (new > 3 * self.start_count + 10)
        return reward, done, ok

    def tet_count(self):
        return len(self.mc.Tetrahedra)

    def to_snappy(self):
        self.mc.rebuild()
        return self.mc.snappy_manifold()


def env_from_mcomplex(mc, max_steps=180, legacy=False):
    """Create a PachnerEnv from an already-built Mcomplex (the Mcomplex is used, not copied)."""
    env = PachnerEnv.__new__(PachnerEnv)
    env._init(mc, max_steps, legacy)
    return env
