"""LaTeX fragments and number macros for the report, generated from results/, configs/ and checkpoints/v3/selection.json
(never typed by hand).  usage: python scripts/make_tables.py  -> report/numbers.tex, report/tab_*.tex"""
import json
import pathlib
import pickle
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "report"
S = json.load(open(ROOT / "results" / "paired_summary.json"))
SO = json.load(open(ROOT / "results" / "original" / "paired_summary.json"))
T = json.load(open(ROOT / "results" / "training_stats.json"))
I = json.load(open(ROOT / "configs" / "instances.json"))
L = json.load(open(ROOT / "results" / "large_summary.json"))
SEL = json.load(open(ROOT / "checkpoints" / "v3" / "selection.json"))
VB = json.load(open(ROOT / "results" / "validation_baselines.json"))

NAME = {"rl_v3p_ens": "RL v3 + prior (ensemble)", "rl_v3_ens": "RL v3 from scratch (ensemble)",
        "rl_v3p": "\\quad single seeds, mean", "rl_v3": "\\quad single seeds, mean", "rl_v2": "RL v2 (original agent)",
        "greedy_look": "look-ahead greedy", "greedy_bal": "greedy (balanced fallback)", "greedy": "greedy (flat fallback)",
        "greedy_plateau": "greedy (4-4 fallback)", "random": "biased random walk", "rl": "RL v2 (original agent)"}
M = ["rl_v3p_ens", "rl_v3p", "rl_v3_ens", "rl_v3", "rl_v2", "greedy_look", "greedy_bal", "greedy", "greedy_plateau", "random"]
SHORT = ["rl_v3p_ens", "rl_v3_ens", "rl_v2", "greedy_look", "greedy_bal", "greedy", "greedy_plateau", "random"]
MAIN = "rl_v3p_ens"
pct = lambda x: f"{100 * x:.1f}"  # noqa: E731


def sgn(x):
    """Signed number for running text and tables: a real minus sign in both text and math mode."""
    return f"{x:+.1f}".replace("-", "\\ensuremath{-}")


def pfmt(p):
    """p-value for use inside $...$: 0.046, 0.4, 2\\times10^{-6}."""
    if p >= 1e-3:
        return f"{p:.2g}"
    e = int(np.floor(np.log10(p))); m = round(p / 10 ** e)
    if m == 10:
        m, e = 1, e + 1
    return f"{m}\\times10^{{{e}}}"


mac = {}


def wr(path, text):
    """Write table rows WITHOUT the final row terminator (the report adds `\\\\` after \\input; a file ending in `\\\\`
    makes booktabs rules fail after \\input)."""
    text = text.rstrip()
    if text.endswith("\\\\"):
        text = text[:-2].rstrip()
    pathlib.Path(path).write_text(text)


def fmt(name):
    """'4_1(7,2)' -> $4_1(7,2)$ ; 'm009(5,1)' -> $\\mathrm{m009}(5,1)$."""
    m = re.match(r"^(\d+)_(\d+)\((-?\d+),(-?\d+)\)$", name)
    if m:
        return f"${m.group(1)}_{m.group(2)}({m.group(3)},{m.group(4)})$"
    m = re.match(r"^([A-Za-z]+\d+)\((-?\d+),(-?\d+)\)$", name)
    if m:
        return f"$\\mathrm{{{m.group(1)}}}({m.group(2)},{m.group(3)})$"
    m = re.match(r"^([A-Za-z]+\d+)$", name)
    if m:
        return f"\\texttt{{{name}}}"
    return name


WORDS = "zero one two three four five six seven eight nine".split()
MANIFOLD_KEY = {"4_1(5,1)": "FigEight", "5_2(7,1)": "FiveTwo"}
BUDGET_KEY = {"180": "Short", "600": "Long"}


def key(m):
    """Letters-only macro fragment: 'rl_v3p' -> 'rlvthreep', '4_1(5,1)' -> 'FigEight', '180' -> 'Short'."""
    if m in MANIFOLD_KEY:
        return MANIFOLD_KEY[m]
    if m in BUDGET_KEY:
        return BUDGET_KEY[m]
    return re.sub(r"\d", lambda d: WORDS[int(d.group())], re.sub(r"[^A-Za-z0-9]", "", m))


# ---------- paired tables (corrected evaluation) ----------
for mode, tag in (("real", "Real"), ("synth", "Synth")):
    s = S[mode]
    mac[f"n{tag}"] = s["n_trials"]; mac[f"nNT{tag}"] = s["n_nontrivial"]; mac[f"nTriv{tag}"] = s["n_trivial"]
    rows = []
    for m in M:
        mean, lo, hi = s["success_nontrivial"][m]
        em = s["excess_nontrivial"][m][0]
        p = s["paired_nontrivial"].get(f"{MAIN}-{m}")
        if p is None:
            d = r"\multicolumn{2}{c}{--}"
        else:
            d = f"${p['diff_pts']:+.1f}$ $[{p['lo']:+.1f},{p['hi']:+.1f}]$ & {p['a_only']:.0f}/{p['b_only']:.0f}"
        rows.append(f"{NAME[m]} & {pct(mean)} [{pct(lo)}, {pct(hi)}] & {em:.2f} & {d} \\\\")
    wr(R / f"tab_paired_{mode}.tex", "\n".join(rows) + "\n")
    for m in M:
        mac[f"succ{key(m)}{tag}"] = pct(s["success_nontrivial"][m][0])
        mac[f"exc{key(m)}{tag}"] = f"{s['excess_nontrivial'][m][0]:.2f}"
    for a in ("rl_v3p_ens", "rl_v3_ens", "rl_v3p", "rl_v3", "rl_v2"):
        for b in ("greedy_look", "greedy_bal", "greedy", "greedy_plateau", "random", "rl_v2", "rl_v3", "rl_v3_ens"):
            p = s["paired_nontrivial"].get(f"{a}-{b}")
            if p is None:
                continue
            k = key(a) + key(b) + tag
            mac[f"diff{k}"] = sgn(p["diff_pts"]); mac[f"lo{k}"] = sgn(p["lo"]); mac[f"hi{k}"] = sgn(p["hi"])
            mac[f"p{k}"] = pfmt(p.get("p_sign", p.get("p_sign_max")))
            mac[f"aonly{k}"] = f"{p['a_only']:.0f}"; mac[f"bonly{k}"] = f"{p['b_only']:.0f}"
    mac[f"below{tag}"] = sum(s["below_target"].values())
    for fam in ("rl_v3", "rl_v3p"):
        v = list(s["seed_success"][fam].values())
        mac[f"seedMin{key(fam)}{tag}"] = pct(min(v)); mac[f"seedMax{key(fam)}{tag}"] = pct(max(v))
    mix = s["move_mix"]
    for m in ("rl_v3p_s0", "rl_v3_s0", "rl_v2", "greedy_look", "greedy_bal", "greedy"):
        mac[f"mix{key(m)}{tag}"] = "/".join(f"{100 * mix[m].get(k, 0):.0f}" for k in ("3-2", "2-3", "4-4"))
    st = s["secs_per_trial"]
    for m in ("rl_v3p_ens", "rl_v3p_s0", "rl_v2", "greedy_look", "greedy"):
        mac[f"secs{key(m)}{tag}"] = f"{st[m]:.2f}"

# ---------- corrected versus original evaluation, same starts, same methods ----------
rows = []
ORIG = {"rl_v2": "rl", "greedy": "greedy", "greedy_bal": "greedy_bal", "greedy_plateau": "greedy_plateau", "random": "random"}
for m, mo in ORIG.items():
    cells = []
    for mode in ("real", "synth"):
        cells += [pct(SO[mode]["success_nontrivial"][mo][0]), pct(S[mode]["success_nontrivial"][m][0])]
    rows.append(f"{NAME[m]} & " + " & ".join(cells) + r" \\")
    mac[f"orig{key(m)}Real"] = pct(SO["real"]["success_nontrivial"][mo][0])
    mac[f"orig{key(m)}Synth"] = pct(SO["synth"]["success_nontrivial"][mo][0])
wr(R / "tab_fix.tex", "\n".join(rows) + "\n")

# per-instance (real) and by K, success %
def table_rows(groups, label):
    out = []
    for k, v in groups.items():
        out.append(f"{label(k)} & {v['n']} & " + " & ".join(f"{100 * v[m]:.0f}" for m in SHORT) + r" \\")
    return out


wr(R / "tab_perinst.tex", "\n".join(table_rows(S["real"]["per_instance"], fmt)) + "\n")
rows = table_rows(S["real"]["by_K"], lambda k: f"fillings, $K$ {k}") + table_rows(S["synth"]["by_K"], lambda k: f"minimal, depth {k}")
wr(R / "tab_byK.tex", "\n".join(rows))
wr(R / "tab_persynth.tex", "\n".join(table_rows(S["synth"]["per_instance"], fmt)) + "\n")

# ---------- seeds and model selection ----------
rows = []
for fam, lab in (("rl_v3p", "RL v3 + prior"), ("rl_v3", "RL v3 from scratch")):
    for s_ in range(3):
        n = f"{fam}_s{s_}"
        e = SEL[n]
        rows.append(f"{lab} & seed {s_} & {e['episode']} & {e['tabu']:g} & {100 * e['validation'][0]:.0f} & "
                    f"{pct(S['real']['seed_success'][fam][n])} & {pct(S['synth']['seed_success'][fam][n])} \\\\")
    n = f"{fam}_ens"
    e = SEL[n]
    rows.append(f"{lab} & ensemble & -- & {e['tabu']:g} & {100 * e['validation'][0]:.0f} & "
                f"{pct(S['real']['success_nontrivial'][n][0])} & {pct(S['synth']['success_nontrivial'][n][0])} \\\\")
    for s_ in range(3):
        mac[f"valSel{key(fam)}{WORDS[s_]}"] = f"{100 * SEL[f'{fam}_s{s_}']['validation'][0]:.0f}"
        mac[f"tabuSel{key(fam)}{WORDS[s_]}"] = f"{SEL[f'{fam}_s{s_}']['tabu']:g}"
    mac[f"valSel{key(fam)}ens"] = f"{100 * SEL[n]['validation'][0]:.0f}"
    mac[f"tabuSel{key(fam)}ens"] = f"{SEL[n]['tabu']:g}"
    mac[f"valNoTabu{key(fam)}"] = f"{100 * np.mean([SEL[f'{fam}_s{s_}']['all']['0.0'][0] for s_ in range(3)]):.0f}"
wr(R / "tab_seeds.tex", "\n".join(rows) + "\n")
mac["valLook"] = f"{100 * VB['greedy_look'][0]:.0f}"
mac["valUntrainedScratch"] = f"{100 * VB['untrained']['rl_v3']:.0f}"
mac["valUntrainedPrior"] = f"{100 * VB['untrained']['rl_v3p']:.0f}"
mac["nVal"] = 50

# ---------- instances ----------
rows = []
for k, e in I["held_out"].items():
    ps = e["pool_sizes"]
    ident = fmt(e["identify"].strip("[]")) if e["identify"].strip("[]") else "--"
    rows.append(f"{fmt(k)} & {ident} & {e['homology']} & {e['best_known']} & {min(ps)}--{max(ps)} \\\\")
wr(R / "tab_instances.tex", "\n".join(rows) + "\n")
mac["trainList"] = ", ".join(fmt(k) for k in I["train"].keys())
mac["gapMax"] = max(max(e["pool_sizes"]) - e["best_known"] for g in ("held_out", "train") for e in I[g].values())
mac["nTrainInst"] = len(I["train"]); mac["nHeldInst"] = len(I["held_out"])
mac["restarts"] = I["restarts"]
mac["gapWithinOne"] = f"{100 * np.mean([sz - e['best_known'] <= 1 for g in ('held_out', 'train') for e in I[g].values() for sz in e['pool_sizes']]):.0f}"

# ---------- v2 training (original agent) ----------
mac["trSynth"] = f"{100 * T['synthetic']['success']:.0f}"; mac["trSynthN"] = T["synthetic"]["n"]
mac["trReal"] = f"{100 * T['real']['success']:.0f}"; mac["trRealN"] = T["real"]["n"]
mac["trMaxStart"] = T["max_start_overall"]

# ---------- 100 tets ----------
LM = ["rl_v3p_ens", "rl_v3p", "rl_v3_ens", "rl_v3", "rl_v2", "rl_v2_ft", "greedy_look", "greedy_bal", "greedy"]
LNAME = {**NAME, "rl_v2_ft": "RL v2 fine-tuned on 100 tets", "rl_v2": "RL v2 (zero-shot)"}
FAMS = {"rl_v3p": [f"rl_v3p_s{s}" for s in range(3)], "rl_v3": [f"rl_v3_s{s}" for s in range(3)]}
keys = list(L)
mac["cTargets"] = ", ".join(f"{fmt(k)}: {L[k]['180']['greedy']['target']}" for k in keys)
mac["cN"] = L[keys[0]]["180"]["greedy"]["n"]
rows = []
chk = {"ok": 0, "other": 0}
for m in LM:
    cells = []
    for k in keys:
        for b in ("180", "600"):
            if m in FAMS:
                rs = [L[k][b][x] for x in FAMS[m]]
                cells.append(f"{np.mean([r['reached'] for r in rs]):.1f} ({np.mean([r['mean_best'] for r in rs]):.1f})")
                mac[f"L{key(m)}{key(k)}{key(b)}"] = f"{np.mean([r['reached'] for r in rs]):.1f}"
                mac[f"Lmean{key(m)}{key(k)}{key(b)}"] = f"{np.mean([r['mean_best'] for r in rs]):.1f}"
            else:
                r = L[k][b][m]
                cells.append(f"{r['reached']} ({r['mean_best']:.1f})")
                mac[f"L{key(m)}{key(k)}{key(b)}"] = f"{r['reached']}"
                mac[f"Lmean{key(m)}{key(k)}{key(b)}"] = f"{r['mean_best']:.1f}"
    rows.append(f"{LNAME[m]} & " + " & ".join(cells) + r" \\")
wr(R / "tab_compete.tex", "\n".join(rows) + "\n")
for k in keys:
    for b in ("180", "600"):
        for m, r in L[k][b].items():
            for c, v in r["checks"].items():
                chk["ok" if c.startswith("ok") else "other"] += v
            if m in ("greedy_look", "rl_v3p_ens", "rl_v3p_s0", "greedy", "rl_v2"):
                mac[f"Lsecs{key(m)}{key(b)}"] = f"{r['secs_per_run']:.1f}"
mac["chkOk"] = chk["ok"]; mac["chkOther"] = chk["other"]
mac["chkTotal"] = chk["ok"] + chk["other"]
for m in ("rl_v3p", "rl_v3"):
    for b in ("180", "600"):
        mac[f"Lseeds{key(m)}{key(b)}"] = "/".join(str(L[k][b][x]["reached"]) for k in keys for x in FAMS[m])

# paired sign test at 100 tets, pooled over the four (manifold, budget) cells: who returns to the original size alone
from pachner.stats import sign_test_p  # noqa: E402

LC = [json.loads(l) for l in open(ROOT / "results" / "large_compete.jsonl")]
won = {(r["manifold"], r["budget"], r["scramble"], r["method"]): r["best"] <= r["target"] for r in LC}
cells = {k[:3] for k in won}
for a_, b_ in (("rl_v3p_ens", "greedy_look"), ("rl_v3_ens", "greedy_look"), ("rl_v3p_ens", "greedy")):
    ao = sum(won[c + (a_,)] and not won[c + (b_,)] for c in cells)
    bo = sum(won[c + (b_,)] and not won[c + (a_,)] for c in cells)
    k_ = key(a_) + key(b_)
    mac[f"Laonly{k_}"] = ao; mac[f"Lbonly{k_}"] = bo; mac[f"Lp{k_}"] = pfmt(sign_test_p(ao, bo))
mac["Ltotal"] = len(cells)
for m in ("rl_v3p_ens", "rl_v3_ens", "greedy_look", "greedy", "greedy_bal", "rl_v2"):
    for b in ("180", "600"):
        mac[f"Lsum{key(m)}{key(b)}"] = sum(L[k][b][m]["reached"] for k in keys)
mac["LsumN"] = sum(L[k]["180"]["greedy"]["n"] for k in keys)

# ---------- fine-tuning log (original study) ----------
FL = json.load(open(ROOT / "results" / "large_finetune_log.json"))
mac["ftEpisodes"] = len(FL)

# ---------- how often the original code hit the bugs (scripts/bug_impact.py) ----------
B = json.load(open(ROOT / "results" / "bug_impact.json"))
mac["bugStates"] = f"{100 * B['states_with_impossible_moves']:.0f}"
mac["bugSeeds"] = B["seeds"]
for m in ("rl", "greedy", "greedy_bal", "greedy_plateau", "random"):
    r = B["per_method"][m]
    mac[f"bugFail{key(m)}"] = f"{100 * r['failed_frac']:.1f}"
    mac[f"bugAtt{key(m)}"] = f"{r['attempted']}"
mac["bugMovesFull"] = B["per_method"]["rl"]["attempted"]

# ---------- training curves (validation logs stored in the final checkpoints) ----------
CK = ROOT / "checkpoints" / "v3"


VAL_LOGS = ROOT / "results" / "val_logs.json"   # validation curves of every training run (incl. ablations without checkpoints)


def val_log(stem):
    if (CK / f"{stem}.pkl").exists():
        with open(CK / f"{stem}.pkl", "rb") as f:
            return pickle.load(f)["val_log"]
    return json.load(open(VAL_LOGS))[stem]


rows = []
for stem, lab in (("v3_seed", "full v3 (bonus $+2$, stop at target)"), ("v3_prior_seed", "v3 + prior"),
                  ("v3_nobonus_seed", "no bonus, no early stop")):
    have = json.load(open(VAL_LOGS)) if VAL_LOGS.exists() else {}
    if not all((CK / f"{stem}{s}.pkl").exists() or f"{stem}{s}" in have for s in range(3)):
        continue
    logs = [val_log(f"{stem}{s}") for s in range(3)]
    best = [max(v["success"] for v in lg) for lg in logs]
    last = [lg[-1]["success"] for lg in logs]
    rows.append(f"{lab} & " + " / ".join(f"{100 * b:.0f}" for b in best) + " & " + " / ".join(f"{100 * x:.0f}" for x in last)
                + f" & {logs[0][-1]['ep']} \\\\")
    mac[f"abBest{key(stem)}"] = f"{100 * np.mean(best):.0f}"
    mac[f"abLast{key(stem)}"] = f"{100 * np.mean(last):.0f}"
wr(R / "tab_ablation.tex", "\n".join(rows) + "\n")
early = [val_log(f"v3_prior_seed{s}")[0]["success"] for s in range(3)]
mac["earlyPriorMin"] = f"{100 * min(early):.0f}"; mac["earlyPriorMax"] = f"{100 * max(early):.0f}"
mac["valGainPrior"] = f"{100 * (SEL['rl_v3p_ens']['validation'][0] - VB['greedy_look'][0]):.0f}"

with open(R / "numbers.tex", "w") as f:
    for k, v in mac.items():
        assert re.fullmatch(r"[A-Za-z]+", k), f"bad macro name {k}"
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(mac)} macros and tables to {R}")
