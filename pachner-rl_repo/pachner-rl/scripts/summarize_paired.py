"""Summarize results/paired_{real,synth}.jsonl: success rates, mean excess, paired differences, bootstrap CIs, sign tests.

Success = best tetrahedron count reached <= target (best-known size for real instances, known minimum for synthetic).
Trivial trials (start already <= target) are reported separately and excluded from the "non-trivial" numbers.
"rl_v3" ("rl_v3p") is the average over the three training seeds of the v3 agent learned from scratch (with the
look-ahead prior): per trial, the share of the seeds that succeed.

usage: python scripts/summarize_paired.py [results_dir]          (default results/)
       python scripts/summarize_paired.py results/original --original   (the original study's files and method names)
"""
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pachner.stats import cluster_bootstrap, sign_test_p  # noqa: E402

FAMILIES = {"rl_v3": ["rl_v3_s0", "rl_v3_s1", "rl_v3_s2"], "rl_v3p": ["rl_v3p_s0", "rl_v3p_s1", "rl_v3p_s2"]}
ALL = ["rl_v3p_ens", "rl_v3_ens", "rl_v3p", "rl_v3", *FAMILIES["rl_v3p"], *FAMILIES["rl_v3"], "rl_v2", "rl",
       "greedy", "greedy_bal", "greedy_plateau", "greedy_look", "random"]
MAIN = ["rl_v3p_ens", "rl_v3_ens"]      # the two v3 ensembles (rl_v3p_ens: best validation score, the main agent)
BASE = ["greedy", "greedy_bal", "greedy_plateau", "greedy_look", "random"]


def load(res, mode):
    return [json.loads(l) for l in open(res / f"paired_{mode}.jsonl")]


def add_composite(rows):
    fams = {}
    for fam, seeds in FAMILIES.items():
        seeds = [k for k in seeds if k in rows[0]]
        if not seeds:
            continue
        fams[fam] = seeds
        for r in rows:
            r[fam] = None  # placeholder so that `m in r` works
            r[f"_{fam}_succ"] = float(np.mean([r[s] <= r["target"] for s in seeds]))
            r[f"_{fam}_excess"] = float(np.mean([r[s] - r["target"] for s in seeds]))
    return fams


def succ(r, m):
    return r[f"_{m}_succ"] if m in FAMILIES else float(r[m] <= r["target"])


def excess(r, m):
    return r[f"_{m}_excess"] if m in FAMILIES else float(r[m] - r["target"])


def unit(r):
    return (r["instance"], r["seed"])


def summarize(rows):
    fams = add_composite(rows)
    M = [m for m in ALL if m in rows[0]]
    out = {"methods": M, "families": fams, "n_trials": len(rows), "n_trivial": sum(r["trivial"] for r in rows),
           "all_same_start": all(r["same_start"] for r in rows)}
    nt = [r for r in rows if not r["trivial"]]
    out["n_nontrivial"] = len(nt)
    out["success_nontrivial"] = {m: cluster_bootstrap(nt, lambda r, m=m: succ(r, m), unit) for m in M}
    out["excess_nontrivial"] = {m: cluster_bootstrap(nt, lambda r, m=m: excess(r, m), unit) for m in M}
    out["below_target"] = {m: sum(r[m] < r["target"] for r in rows) for m in M if m not in FAMILIES}
    pairs = []
    for m in MAIN:
        if m in M:
            pairs += [(m, b) for b in BASE + ["rl_v2"] if b in M]
    if all(m in M for m in MAIN):
        pairs.append(("rl_v3p_ens", "rl_v3_ens"))
    for fam in fams:
        pairs += [(fam, b) for b in ("greedy_look", "rl_v2") if b in M]
    if "rl_v3p" in fams and "rl_v3" in fams:
        pairs.append(("rl_v3p", "rl_v3"))
    if not fams and "rl" in M:
        pairs += [("rl", b) for b in BASE if b in M]
    if "rl_v2" in M:
        pairs += [("rl_v2", b) for b in BASE if b in M]
    out["paired_nontrivial"] = {}
    for a, b in pairs:
        mean, lo, hi = cluster_bootstrap(nt, lambda r, a=a, b=b: succ(r, a) - succ(r, b), unit)
        emean, elo, ehi = cluster_bootstrap(nt, lambda r, a=a, b=b: excess(r, a) - excess(r, b), unit)
        d = dict(diff_pts=100 * mean, lo=100 * lo, hi=100 * hi, excess_diff=emean, excess_lo=elo, excess_hi=ehi)
        if a in fams:   # sign tests per seed (b may itself be a family: then seed i against seed i)
            d["per_seed"] = {}
            for i, s_ in enumerate(fams[a]):
                bb = fams[b][i] if b in fams else b
                w = sum(succ(r, s_) > succ(r, bb) for r in nt); l_ = sum(succ(r, s_) < succ(r, bb) for r in nt)
                d["per_seed"][s_] = dict(a_only=w, b_only=l_, p_sign=sign_test_p(w, l_))
            d["a_only"] = float(np.mean([v["a_only"] for v in d["per_seed"].values()]))
            d["b_only"] = float(np.mean([v["b_only"] for v in d["per_seed"].values()]))
            d["p_sign_max"] = max(v["p_sign"] for v in d["per_seed"].values())
        else:
            w = sum(succ(r, a) > succ(r, b) for r in nt); l_ = sum(succ(r, a) < succ(r, b) for r in nt)
            d.update(a_only=w, b_only=l_, p_sign=sign_test_p(w, l_))
        out["paired_nontrivial"][f"{a}-{b}"] = d
    # seed-to-seed spread of the families
    out["seed_success"] = {fam: {s_: float(np.mean([succ(r, s_) for r in nt])) for s_ in seeds} for fam, seeds in fams.items()}
    groups = (("per_instance", lambda r: r["instance"]), ("by_K", lambda r: str(r["K"])))
    for name, key in groups:
        g = defaultdict(list)
        for r in nt:
            g[key(r)].append(r)
        out[name] = {k: {"n": len(v), **{m: float(np.mean([succ(r, m) for r in v])) for m in M},
                         **{f"excess_{m}": float(np.mean([excess(r, m) for r in v])) for m in M}}
                     for k, v in sorted(g.items(), key=lambda kv: (len(kv[0]), kv[0]))}
    mix = {m: defaultdict(int) for m in M if m not in FAMILIES}
    for r in rows:
        for m in mix:
            for k, v in r[m + "_moves"].items():
                mix[m][k] += v
    out["move_mix"] = {m: {k: v / sum(d.values()) for k, v in sorted(d.items())} for m, d in mix.items()}
    out["secs_per_trial"] = {m: float(np.mean([r[m + "_secs"] for r in rows])) for m in M if m + "_secs" in rows[0]}
    for r in rows:
        for fam in fams:
            r.pop(f"_{fam}_succ", None); r.pop(f"_{fam}_excess", None); r.pop(fam, None)
    return out


def show(mode, s):
    print(f"\n===== {mode}: {s['n_trials']} trials ({s['n_trivial']} trivial, {s['n_nontrivial']} non-trivial); "
          f"same start in all: {s['all_same_start']}")
    print("success and mean excess over target (non-trivial, mean [95% CI]):")
    for m in s["methods"]:
        mean, lo, hi = s["success_nontrivial"][m]
        em, elo, ehi = s["excess_nontrivial"][m]
        print(f"  {m:15s} {100*mean:5.1f}% [{100*lo:5.1f},{100*hi:5.1f}]   excess {em:5.2f} [{elo:5.2f},{ehi:5.2f}]"
              f"   below target: {s['below_target'].get(m, '-')}")
    for k, v in s["paired_nontrivial"].items():
        p = v.get("p_sign", v.get("p_sign_max"))
        print(f"  {k:26s} {v['diff_pts']:+6.1f} pts [{v['lo']:+5.1f},{v['hi']:+5.1f}]  excess {v['excess_diff']:+.2f}"
              f"  only-first {v['a_only']:5.1f} only-second {v['b_only']:5.1f}  p={p:.3g}")
    for name in ("per_instance", "by_K"):
        print(name + ":")
        for k, v in s[name].items():
            print(f"   {k:10s} n={v['n']:4d} " + " ".join(f"{m}={100 * v[m]:.0f}" for m in s["methods"]))
    print("secs per trial:", {m: round(x, 2) for m, x in s.get("secs_per_trial", {}).items()})


if __name__ == "__main__":
    res_dir = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ROOT / "results"
    res = {}
    for mode in ("real", "synth"):
        if not (res_dir / f"paired_{mode}.jsonl").exists():
            continue
        res[mode] = summarize(load(res_dir, mode))
        show(mode, res[mode])
    json.dump(res, open(res_dir / "paired_summary.json", "w"), indent=1)
