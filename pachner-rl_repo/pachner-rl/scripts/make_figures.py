"""Figures for the report from results/*.json(l) and the training logs. usage: python scripts/make_figures.py"""
import json
import pathlib
import pickle
import random
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIG = ROOT / "report" / "figs"; FIG.mkdir(parents=True, exist_ok=True)

import pachner_agent  # noqa: E402,F401
from pachner.stats import cluster_bootstrap  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "font.family": "serif",
                     "mathtext.fontset": "cm"})
INK, MUTED, GRID = "#191919", "#666666", "#e0e0dc"
# categorical slots in the validated reference order (blue, orange, aqua, yellow, magenta, green); the two weakest
# baselines recede in hatched grey. Bars are also named on the axis, so identity never rests on colour alone.
COL = {"rl_v3p_ens": "#257de0", "rl_v3_ens": "#f47230", "rl_v3p": "#257de0", "rl_v3": "#f47230", "rl_v2": "#00b894", "greedy_look": "#f2a600", "greedy_bal": "#ee7fac",
       "greedy": "#008a17", "greedy_plateau": "#bdbdb8", "random": "#dcdcd7"}
HATCH = {"greedy_plateau": "//", "random": ".."}
NAME = {"rl_v3p_ens": "RL v3\n+prior", "rl_v3_ens": "RL v3\nscratch", "rl_v2": "RL v2\norig.", "greedy_look": "look-\nahead",
        "greedy_bal": "greedy\nbal.", "greedy": "greedy\nflat", "greedy_plateau": "greedy\n4-4", "random": "random\nwalk"}
M = ["rl_v3p_ens", "rl_v3_ens", "rl_v2", "greedy_look", "greedy_bal", "greedy", "greedy_plateau", "random"]
FAM = {"rl_v3": ["rl_v3_s0", "rl_v3_s1", "rl_v3_s2"], "rl_v3p": ["rl_v3p_s0", "rl_v3p_s1", "rl_v3p_s2"]}


def succ(r, m):
    if m in FAM:
        return float(np.mean([r[s] <= r["target"] for s in FAM[m]]))
    return float(r[m] <= r["target"])


def grid(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True, lw=0.3, color=GRID); ax.set_axisbelow(True)


# ---------- paired success ----------
S = json.load(open(ROOT / "results" / "paired_summary.json"))
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.15), sharey=True)
for ax, mode, title in zip(axes, ("real", "synth"), ("Held-out Dehn fillings", "Scrambled minimal triangulations")):
    s = S[mode]["success_nontrivial"]
    for i, m in enumerate(M):
        mean, lo, hi = (100 * x for x in s[m])
        ax.bar(i, mean, 0.74, color=COL[m], hatch=HATCH.get(m, ""), edgecolor="white" if m not in HATCH else MUTED, linewidth=0.4)
        ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], color=INK, lw=0.8, capsize=2)
        ax.text(i, hi + 1.5, f"{mean:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        fam = {"rl_v3p_ens": "rl_v3p", "rl_v3_ens": "rl_v3"}.get(m)
        if fam:   # the three single training seeds behind each ensemble
            v = [100 * x for x in S[mode]["seed_success"][fam].values()]
            ax.plot([i - 0.2, i, i + 0.2], v, ls="none", marker="o", ms=3.2, mfc="white", mec=INK, mew=0.7,
                    label="single seeds" if (i == 0 and mode == "real") else None)
    ax.set_xticks(range(len(M))); ax.set_xticklabels([NAME[m] for m in M], fontsize=6.3)
    ax.set_title(f"{title}  (n = {S[mode]['n_nontrivial']})", fontsize=8, color=INK, loc="left")
    ax.set_ylim(0, 108); grid(ax)
axes[0].set_ylabel("trials reaching target (%)")
axes[0].legend(frameon=False, fontsize=6.5, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig_paired.pdf"); plt.close(fig)

# ---------- v3 training: validation score of every run ----------
sel = json.load(open(ROOT / "checkpoints" / "v3" / "selection.json"))
look_val = json.load(open(ROOT / "results" / "validation_baselines.json"))
fig, ax = plt.subplots(figsize=(3.3, 2.0))
for fam, lab in (("rl_v3p", "RL v3 + prior"), ("rl_v3", "RL v3 (from scratch)")):
    for k, s in enumerate(range(3)):
        fn = ROOT / "checkpoints" / "v3" / (f"v3_prior_seed{s}.pkl" if fam == "rl_v3p" else f"v3_seed{s}.pkl")
        vl = pickle.load(open(fn, "rb"))["val_log"]
        ax.plot([0] + [v["ep"] for v in vl], [100 * look_val["untrained"][fam]] + [100 * v["success"] for v in vl],
                color=COL[fam], lw=1.2, alpha=0.9, marker="o", ms=2.5, label=lab if k == 0 else None)
ax.axhline(100 * look_val["greedy_look"][0], color=INK, lw=0.7, ls="--")
ax.text(30, 100 * look_val["greedy_look"][0] + 1.5, "look-ahead greedy", fontsize=6.5, color=MUTED, va="bottom")
ax.set_xlabel("training episode"); ax.set_ylabel("validation success (%)")
ax.set_ylim(0, 100); grid(ax); ax.legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig_training.pdf"); plt.close(fig)
print("figures: paired, training")

# ---------- data analysis: gap of SnapPy start triangulations, and excess after scrambling ----------
I = json.load(open(ROOT / "configs" / "instances.json"))
gaps = Counter(sz - e["best_known"] for g in ("held_out", "train") for e in I[g].values() for sz in e["pool_sizes"])
rows = [json.loads(l) for l in open(ROOT / "results" / "paired_real.jsonl")]
srows = [json.loads(l) for l in open(ROOT / "results" / "paired_synth.jsonl")]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.8))
ax = axes[0]
xs = sorted(gaps); tot = sum(gaps.values())
ax.bar(xs, [100 * gaps[x] / tot for x in xs], 0.6, color=COL["rl_v3p_ens"])
for x in xs:
    ax.text(x, 100 * gaps[x] / tot + 1.5, f"{100 * gaps[x] / tot:.0f}%", ha="center", fontsize=7.5)
ax.set_xticks(xs); ax.set_xlabel("start size minus best-known size (tetrahedra)"); ax.set_ylabel("pooled triangulations (%)")
ax.set_title("SnapPy's filled triangulations", fontsize=8, loc="left"); ax.set_ylim(0, 80)
ax = axes[1]
for j, K in enumerate((5, 10, 20)):
    ex = [r["start"] - r["target"] for r in rows if r["K"] == K]
    c = Counter(ex); xs2 = list(range(0, max(max(c), 1) + 2))
    ax.step(xs2, [100 * c.get(x, 0) / len(ex) for x in xs2], where="mid", color=["#9fc3ee", "#257de0", "#164b8a"][j], lw=1.6, label=f"$K$ = {K}")
ax.set_xlabel("start size minus best-known size after scrambling"); ax.set_ylabel("test trials (%)")
ax.set_title("Held-out test starts", fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=7)
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
for a in axes:
    grid(a)
fig.tight_layout(); fig.savefig(FIG / "fig_data.pdf"); plt.close(fig)


# ---------- per-instance differences, RL v3 (+prior) minus the two strongest baselines ----------
def mathname(n):
    """'4_1(7,2)' -> mathtext $4_1(7,2)$, as in the report; census names stay as they are."""
    if "_" in n:
        return f"${n}$"
    if "(" in n:   # m009(5,1) -> $\\mathrm{m009}(5,1)$
        name, args = n.split("(", 1)
        return f"$\\mathrm{{{name}}}({args}$"
    return n


def forest(ax, rws, title):
    names = sorted({r["instance"] for r in rws})
    specs = (("rl_v3p_ens", "greedy_look", "o", -0.14, "RL v3+prior minus look-ahead greedy"),
             ("rl_v3_ens", "greedy_look", "s", 0.0, "RL v3 scratch minus look-ahead greedy"),
             ("rl_v3p_ens", "greedy_bal", "D", 0.14, "RL v3+prior minus balanced greedy"))
    colors = {0: COL["rl_v3p"], 1: COL["rl_v3"], 2: COL["greedy_bal"]}
    for i, n in enumerate(names):
        sub = [r for r in rws if r["instance"] == n and not r["trivial"]]
        for k, (a, b, mk, off, lab) in enumerate(specs):
            mean, lo, hi = cluster_bootstrap(sub, lambda r, a=a, b=b: succ(r, a) - succ(r, b), lambda r: r["seed"], B=2000)
            ax.errorbar(100 * mean, i + off, xerr=[[100 * (mean - lo)], [100 * (hi - mean)]], fmt=mk, color=colors[k], ms=3.5,
                        lw=1, capsize=1.5, label=lab if i == 0 else None)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(range(len(names))); ax.set_yticklabels([mathname(n) for n in names], fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel("difference in success rate (points)"); ax.set_title(title, fontsize=8, loc="left")
    grid(ax, "x")


fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1), sharex=True)
forest(axes[0], rows, "Held-out fillings"); forest(axes[1], srows, "Scrambled minimal manifolds")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=6.5, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / "fig_perfilling.pdf"); plt.close(fig)
print("figures: data, perfilling")

# ---------- 100-tetrahedron trajectories (same scramble, five methods) ----------
from pachner.baselines import greedy_run, lookahead_greedy_run, rl_run, rl_v3_run  # noqa: E402
from pachner.data import load_instances, triangulation_from_isosig  # noqa: E402
from pachner.env import env_from_mcomplex  # noqa: E402
from pachner.large import grow_to_exact_tets  # noqa: E402

v2 = pickle.load(open(ROOT / "checkpoints" / "ver2_checkpoint.pkl", "rb"))["agent"]
from scripts.select_v3 import load_v3  # noqa: E402
v3 = {m: load_v3(m, sel) for m in ("rl_v3p_ens", "rl_v3_ens")}
e = load_instances()["large"]["4_1(5,1)"]; base = triangulation_from_isosig(e["isosig"])
SEED, BUDGET = 777000, 180
fig, ax = plt.subplots(figsize=(3.3, 2.0))
for name, label in (("greedy", "greedy"), ("rl_v2", "RL v2"), ("greedy_look", "look-ahead greedy"),
                    ("rl_v3_ens", "RL v3 scratch"), ("rl_v3p_ens", "RL v3+prior")):
    mc, _ = grow_to_exact_tets(base, 100, seed=SEED)
    env = env_from_mcomplex(mc, BUDGET)
    if name == "rl_v2":
        tr = rl_run(env, v2, 0.05, SEED)
    elif name in v3:
        tr = rl_v3_run(env, v3[name], 0.0, SEED)
    elif name == "greedy_look":
        tr = lookahead_greedy_run(env, random.Random(SEED))
    else:
        tr = greedy_run(env, random.Random(SEED), "flat" if name == "greedy" else "balanced")
    ax.plot(range(len(tr)), tr, color=COL[name], lw=1.1, label=f"{label} (best {env.best_count})")
ax.axhline(e["target"], color=INK, lw=0.7, ls="--"); ax.set_ylim(0, 105)
ax.text(2, e["target"] - 1.5, f"original size ({e['target']})", ha="left", va="top", fontsize=6.5, color=MUTED)
ax.set_xlabel("Pachner move"); ax.set_ylabel("tetrahedra"); ax.legend(frameon=False, fontsize=6)
grid(ax); fig.tight_layout(); fig.savefig(FIG / "fig_traj100.pdf"); plt.close(fig)
print("figure: traj100")
