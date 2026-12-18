"""v3 agent: Double DQN with n-step returns, a target network, exact one-move look-ahead features and an
anti-cycling (tabu) penalty.

Differences from the original Fitted-Q agent (pachner/agent.py, checkpoints/ver2_checkpoint.pkl):
* features: each candidate move is described by the exact change it makes to the edge-valence histogram
  (pachner.env.move_effect), so the network sees e.g. "this 2-3 move creates two new valence-3 edges",
  which is precisely what makes a temporary growth worthwhile;
* learning: Double-DQN targets from a frozen target network (re-synced every `target_sync` updates), n-step
  returns so that a 2-3 move is credited with the 3-2 moves it enables, clipped targets, and a vectorized
  minibatch update (the original evaluated every next state one by one);
* acting: Q(s, a) minus `tabu` times the number of times the after-state (by its valence hash) was already
  visited in the episode. This stops the 2-3 / 3-2 ping-pong that made the original agent cycle at eps = 0.
* optional prior (prior_w > 0): Q(s, a) = prior_w * h(s, a) + f(s, a), where h is the hand-written look-ahead score of
  the greedy baseline in reward units (tetrahedra removed + valence-3 edges after the move / 6) and the network f learns
  the correction (the Bellman targets are unchanged; f regresses on target - prior). The agent then starts from the
  heuristic instead of from a random policy ("residual" Q-learning); prior_w = 0 is learning from scratch.
"""
import copy
import random

import numpy as np
from sklearn.neural_network import MLPRegressor

from pachner.agent import biased_choice


class DQNAgent:
    version = 3

    def __init__(self, hidden=(64, 64), gamma=0.97, lr=5e-4, seed=0, n_step=3, batch_size=64,
                 buffer_size=20000, warmup=1000, target_sync=400, tabu=0.5, l2=1e-5, clip=(-15.0, 30.0), prior_w=0.0):
        self.gamma, self.n_step, self.batch_size, self.warmup = gamma, n_step, batch_size, warmup
        self.prior_w = prior_w
        self.target_sync, self.tabu, self.clip = target_sync, tabu, clip
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                                  learning_rate_init=lr, alpha=l2, max_iter=1, warm_start=True, random_state=seed)
        self.target = None
        self.fitted = False
        self.n_updates = 0
        self.buffer_size = buffer_size
        self.replay, self._pos = [], 0
        self.rng = random.Random(seed)

    # ------------------------------------------------------------------ acting
    def prior(self, X):
        if not self.prior_w or len(X) == 0:
            return np.zeros(len(X))
        return self.prior_w * (-X[:, 14] + X[:, 22] * (4.0 / 6.0))   # columns: change in n, capped valence-3 count / 4

    def q(self, X, model=None):
        model = model or self.model
        if not self.fitted or len(X) == 0:
            return self.prior(X)
        return self.prior(X) + model.predict(X)

    def choose(self, actions, X, hashes, visits, eps, rng, tabu=None):
        if rng.random() < eps:
            return biased_choice(actions, rng, shrink_bias=0.0)
        tabu = self.tabu if tabu is None else tabu
        score = self.q(X)
        if tabu:
            score = score - tabu * np.fromiter((visits.get(h, 0) for h in hashes), float, len(hashes))
        best = np.flatnonzero(score >= score.max() - 1e-9)
        return int(best[0]) if len(best) == 1 else int(rng.choice(list(best)))

    # ------------------------------------------------------------------ learning
    def push_episode(self, traj):
        """traj: list of (x, r, X_next, terminal): the chosen row, the reward, the feature matrix of the next
        state (None if it has no moves) and whether the episode ended there (success, blow-up or budget).
        Stores n-step transitions (x, R, gamma^m, X_boot)."""
        T = len(traj)
        for t in range(T):
            R, disc, boot = 0.0, 1.0, None
            for k in range(t, min(T, t + self.n_step)):
                _, r, Xn, term = traj[k]
                R += disc * r
                disc *= self.gamma
                if term or Xn is None:
                    boot = None
                    break
                boot = Xn
            self._add((traj[t][0], R, disc, boot))

    def _add(self, item):
        if len(self.replay) < self.buffer_size:
            self.replay.append(item)
        else:
            self.replay[self._pos] = item
            self._pos = (self._pos + 1) % self.buffer_size

    def train_step(self):
        if len(self.replay) < self.warmup:
            return False
        batch = [self.replay[i] for i in self.rng.sample(range(len(self.replay)), self.batch_size)]
        X = np.stack([b[0] for b in batch])
        y = np.array([b[1] for b in batch], dtype=float)
        boots = [(i, b[3]) for i, b in enumerate(batch) if b[3] is not None]
        if boots and self.fitted:
            big = np.vstack([B for _, B in boots])
            sizes = [len(B) for _, B in boots]
            starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            q_on = self.q(big)
            q_tg = self.q(big, self.target)
            for (i, _), s0, n in zip(boots, starts, sizes):
                j = s0 + int(np.argmax(q_on[s0:s0 + n]))          # Double DQN: online argmax, target value
                y[i] += batch[i][2] * q_tg[j]
        y = np.clip(y, *self.clip) - self.prior(X)
        first = not self.fitted
        self.model.partial_fit(X, y)
        if first and self.prior_w:
            # start the learned correction at exactly zero, so the initial policy is the prior itself
            self.model.coefs_[-1][:] = 0.0
            self.model.intercepts_[-1][:] = 0.0
        self.fitted = True
        self.n_updates += 1
        if self.n_updates % self.target_sync == 0:
            self.target = copy.deepcopy(self.model)
        return True

    # ------------------------------------------------------------------ persistence
    def lightweight(self):
        """A copy without the replay buffer (for checkpoints)."""
        replay, self.replay = self.replay, []
        try:
            return copy.deepcopy(self)
        finally:
            self.replay = replay


class EnsembleAgent:
    """Average of the Q-functions of several independently trained DQNAgents (e.g. the three training seeds).
    Averaging reduces the approximation noise that decides the ranking of nearly equivalent moves."""
    version = 3

    def __init__(self, members, tabu=0.5):
        self.members, self.tabu = list(members), tabu

    def q(self, X):
        return np.mean([m.q(X) for m in self.members], axis=0)

    choose = DQNAgent.choose
