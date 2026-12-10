"""Generate scientific supplement tables from saved participant results."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np

from factorial_results import write as write_factorial, SEEDS

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
RESULTS = ROOT / "results"
FACTORIAL_SOURCE = Path(
    os.environ.get(
        "OPM_FACTORIAL_SOURCE",
        RESULTS / "corrected-2026-11-12/summary_phase4_nottingham_factorial_and_seeds.json",
    )
).resolve()
OUT = BASE / "supplement_tables.tex"

SINGLE_MODES = [
    ("default", r"Default (\texttt{MAG=1})"),
    ("opm_as_grad", r"Gradiometer tag (\texttt{GRAD=2})"),
    ("zero_orientation", "Zero orientation"),
    ("flip_orientation", "Reversed orientation"),
    ("scramble_channels", "Scrambled geometry"),
]
DEC_ARMS = [
    ("pretrained_linear_probe", "Pretrained probe"),
    ("control_a_linear_probe", "Random init (Control A)"),
    ("classical_bandpower", "Classical baseline"),
]
def bootstrap_ci(v: np.ndarray, n_boot: int = 20000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def exact_sign_flip_p(delta: np.ndarray) -> float:
    observed = abs(delta.mean())
    hits = sum(
        1
        for signs in itertools.product((1, -1), repeat=len(delta))
        if abs((delta * np.array(signs)).mean()) >= observed - 1e-15
    )
    return hits / 2 ** len(delta)


def contrast_row(label: str, delta: np.ndarray, positive: bool) -> str:
    lo, hi = bootstrap_ci(delta)
    n_dir = int((delta > 0).sum() if positive else (delta < 0).sum())
    return (
        f"{label} & ${delta.mean():+.4f}$ & $[{lo:+.4f}, {hi:+.4f}]$ & "
        f"{n_dir}/{len(delta)} & {exact_sign_flip_p(delta):.2e} \\\\"
    )


single = json.loads((RESULTS / "summary_phase3_ablations.json").read_text())
single = single["zero_shot_tokenizer_pcc_by_geometry_mode"]
sa = {k: np.asarray(v["per_subject_pcc"], dtype=float) for k, v in single.items()}

L: list[str] = []
A = L.append

RC = RESULTS / "reviewer-controls-2026-12-09"
facedec = json.loads((RC / "summary_facedec_recon_rerun.json").read_text())
facedec_sub_ids = sorted(facedec["results"]["softhfc"]["default"]["per_subject"])
assert len(facedec_sub_ids) == len(sa["default"])
for i, sid in enumerate(facedec_sub_ids):
    rerun_val = facedec["results"]["softhfc"]["default"]["per_subject"][sid]["historical_protocol_pcc"]
    assert abs(rerun_val - sa["default"][i]) < 2e-5, (i, sid, rerun_val, sa["default"][i])

# --- single-axis per-participant -------------------------------------------
A(r"\begin{table*}[htbp]\centering\footnotesize")
A(r"\setlength{\tabcolsep}{2.5pt}")
A(r"\begin{tabular}{ll" + "r" * len(SINGLE_MODES) + "}")
A(r"\toprule")
A("Index & Dataset ID & " + " & ".join(
    ["Default", "GRAD tag", "Zero ori.", "Rev. ori.", "Scrambled"]) + r" \\")
A(r"\midrule")
for i in range(len(sa["default"])):
    A(f"P{i + 1:02d} & \\texttt{{{facedec_sub_ids[i]}}} & " + " & ".join(f"{sa[m][i]:.4f}" for m, _ in SINGLE_MODES) + r" \\")
A(r"\midrule")
A("Mean & -- & " + " & ".join(f"{sa[m].mean():.4f}" for m, _ in SINGLE_MODES) + r" \\")
A(r"\bottomrule\end{tabular}")
A(r"\caption{Zero-shot reconstruction PCC per participant on FACE-DEC (ds005107), "
  r"50 shared channels, Soft-HFC $\alpha=0.25$. Each saved record index (P01--P21) is mapped "
  r"to its sorted OpenNeuro \texttt{ds005107} participant ID (the public release omits "
  r"\texttt{sub-05} and \texttt{sub-12}). Waveforms are identical across columns; only the "
  r"metadata supplied to the tokenizer differs.}")
A(r"\label{tab:s-single-per-subject}\end{table*}")
A("")

# --- single-axis contrasts --------------------------------------------------
A(r"\begin{table*}[htbp]\centering\small")
A(r"\begin{tabular}{lrrrr}")
A(r"\toprule")
A(r"Contrast vs default & Mean $\Delta$ & 95\% CI & Consistent & Exact $p$ \\")
A(r"\midrule")
A(contrast_row("Gradiometer tag", sa["opm_as_grad"] - sa["default"], True))
for mode, label in SINGLE_MODES[2:]:
    A(contrast_row(label, sa[mode] - sa["default"], False))
A(r"\bottomrule\end{tabular}")
A(r"\caption{Paired single-axis contrasts, 21 participants. Confidence intervals are "
  r"percentile bootstrap over participants, 20{,}000 resamples, seed 0. The consistency "
  r"column counts participants moving in the stated direction. $p$ is the exact "
  r"two-sided sign-flip permutation value enumerating all $2^{21}$ assignments.}")
A(r"\label{tab:s-single-contrasts}\end{table*}")
A("")

# Full-array factorial.
report, fx, delta = write_factorial()
data = json.loads(FACTORIAL_SOURCE.read_text())
subjects = sorted(data["per_subject"])
labels = {"monolithic": "Monolithic", "random": "Random", "axis_partitioned": "Axis"}

def start_table(columns, header):
    A(r"\begin{table*}[htbp]\centering\small")
    A(r"\begin{tabular}{" + columns + "}")
    A(r"\toprule")
    A(header + r" \\")
    A(r"\midrule")

def finish_table(caption, label):
    A(r"\bottomrule\end{tabular}")
    A(r"\caption{" + caption + "}")
    A(r"\label{" + label + r"}\end{table*}")
    A("")

start_table("lllrr", r"Filter & Tag & Partition & Mean PCC & 95\% CI")
for f in ("raw", "softhfc"):
    for t in ("mag", "grad"):
        for m, label in labels.items():
            v = report["cohort"][f"{f}_{t}_{m}"]
            A(f"{'Raw' if f == 'raw' else 'Soft-HFC'} & {t.upper()} & {label} & {v['mean']:.4f} & [{v['ci_low']:.4f}, {v['ci_high']:.4f}]" + r" \\")
finish_table(r"Full-array factorial reconstruction. Trial-weighted participant PCC; random scores average ten seeds within participant. All intervals use 20{,}000 participant bootstrap draws with seed 0. Neither seeds nor trials are treated as independent participants.", "tab:s-factorial-cohort")

start_table("llrrrr", r"Filter & Contrast & Mean $\Delta$ & 95\% CI & Positive & Exact $p$")
for f in ("raw", "softhfc"):
    rows = [(f"{f}_{t}_{c}", f"{t.upper()}: {lab}") for t in ("mag", "grad") for c, lab in (("grouping", "Axis minus random"), ("mono_to_random", "Random minus mono"))]
    rows += [(f"{f}_tag_{m}", f"GRAD minus MAG: {label}") for m, label in labels.items()]
    rows += [(f"{f}_interaction", "Grouping interaction")]
    for key, label in rows:
        A(("Raw" if f == "raw" else "Soft-HFC") + " & " + contrast_row(label, delta[key], True))
finish_table(r"Paired factorial contrasts. Positive counts strictly positive participant differences, including when the mean is negative. The grouping interaction is $(A-R)_{\mathrm{GRAD}}-(A-R)_{\mathrm{MAG}}$, with $R$ averaged across seeds within participant. Exact two-sided sign-flip tests are exploratory and unadjusted for multiplicity.", "tab:s-factorial-contrasts")

start_table("llrrrrrr", r"Filter & Participant & MAG mono & MAG rand & MAG axis & GRAD mono & GRAD rand & GRAD axis")
for f in ("raw", "softhfc"):
    for i, sub in enumerate(subjects):
        A(("Raw" if f == "raw" else "Soft-HFC") + f" & P{i+1:02d} & " + " & ".join(f"{fx[f'{f}_{t}_{m}'][i]:.4f}" for t in ("mag", "grad") for m in labels) + r" \\")
finish_table(r"Full-array factorial PCC per participant. Indices follow sorted dataset participant IDs. Random columns average the ten saved seeds; other columns use one condition per participant.", "tab:s-factorial-participants")

start_table("lrrrr", r"Seed & Raw MAG & Raw GRAD & Soft-HFC MAG & Soft-HFC GRAD")
for i, seed in enumerate(SEEDS):
    A(seed + " & " + " & ".join(f"{report['seed_sensitivity'][f'{f}_{t}']['means'][i]:+.4f}" for f in ("raw", "softhfc") for t in ("mag", "grad")) + r" \\")
A(r"\midrule")
A("SD & " + " & ".join(f"{report['seed_sensitivity'][f'{f}_{t}']['sd']:.4f}" for f in ("raw", "softhfc") for t in ("mag", "grad")) + r" \\")
finish_table(r"Seed-specific cohort axis-minus-random PCC contrasts, trial-weighted. SD is the descriptive population SD across the ten observed seed-specific means (divisor ten), not a standard error. Group sizes exactly match axis counts in the generating script. Every participant contrast is positive for every seed in all four tag/filter combinations.", "tab:s-factorial-seeds")

start_table("lllrrrr", r"Filter & Tag & Partition & Probe [95\% CI] & Ctrl A & Classical [95\% CI] & Cl. $>$ Pr.")
cl_vs_pr_ps = []
for f in ("raw", "softhfc"):
    for t in ("mag", "grad"):
        for m, label in labels.items():
            vals = []
            for arm, _ in DEC_ARMS:
                vals.append(100*np.asarray([data['per_subject'][sub][f][t]['random_partitions']['42']['braille_5fold_bacc'][arm] if m == 'random' else data['per_subject'][sub][f][t][m]['braille_5fold_bacc'][arm] for sub in subjects]))
            pr, ctrl, cl = vals
            pl, ph = bootstrap_ci(pr); cll, clh = bootstrap_ci(cl)
            assert pl <= 50 <= ph and cl.mean() > pr.mean()
            cl_vs_pr_ps.append(exact_sign_flip_p(cl - pr))
            A(f"{'Raw' if f == 'raw' else 'Soft-HFC'} & {t.upper()} & {label} & {pr.mean():.2f} [{pl:.2f}, {ph:.2f}] & {ctrl.mean():.2f} & {cl.mean():.2f} [{cll:.2f}, {clh:.2f}] & {int((cl > pr).sum())}/{len(subjects)}" + r" \\")
n_ge_05 = sum(p >= 0.05 for p in cl_vs_pr_ps)
p_min_cp, p_max_cp = min(cl_vs_pr_ps), max(cl_vs_pr_ps)
p_min_ge05 = min(p for p in cl_vs_pr_ps if p >= 0.05)
assert n_ge_05 == 11
finish_table(
    r"Full-array factorial tactile finger-stimulation (Braille) balanced accuracy (\%), with "
    r"participant bootstrap intervals. Ctrl A denotes the random-initialization control. "
    r"Random decoding is available only at seed 42, with group sizes exactly matched to the "
    r"axes; reconstruction averages ten seeds. Every pretrained-probe interval includes "
    r"chance; this does not establish equivalence. Paired exact two-sided sign-flip tests "
    f"of classical minus pretrained probe give $p \\ge {p_min_ge05:.3f}$ in {n_ge_05}/12 "
    f"configurations (up to $p = {p_max_cp:.3f}$; only Soft-HFC GRAD random reaches "
    f"$p = {p_min_cp:.4f}$ unadjusted).",
    "tab:s-factorial-decoding")

start_table("lllrrrr", r"Filter & Tag & Probe contrast & Mean $\Delta$ & 95\% CI & Positive & Exact $p$")
for f in ("raw", "softhfc"):
    for t in ("mag", "grad"):
        scores = {}
        for m in labels:
            scores[m] = 100*np.asarray([(data['per_subject'][sub][f][t]['random_partitions']['42'] if m == 'random' else data['per_subject'][sub][f][t][m])['braille_5fold_bacc']['pretrained_linear_probe'] for sub in subjects])
        for m, label in (("monolithic", "Axis minus mono"), ("random", "Axis minus random")):
            A(("Raw" if f == "raw" else "Soft-HFC") + " & " + t.upper() + " & " + contrast_row(label, scores['axis_partitioned']-scores[m], True))
finish_table(r"Paired pretrained-probe decoding contrasts in balanced-accuracy percentage points, ten participants. Random partitions use seed 42. Intervals use 20{,}000 participant bootstrap draws; exact two-sided sign-flip tests are exploratory and unadjusted for multiplicity. Positive counts strictly positive participant differences. Every interval includes zero; this does not establish equivalence.", "tab:s-decoding-contrasts")

# --- corrected-pipeline rerun and reviewer controls (2026-12-09) -------------
controls = json.loads((RC / "summary_nottingham_reviewer_controls.json").read_text())
ledger_cmp = facedec["comparison_to_historical_ledger_softhfc"]


def allpos_exact_p(d: np.ndarray) -> float:
    # With strictly one-signed paired differences, the only sign assignments
    # reaching |mean| >= observed are all-keep and all-flip.
    assert (d > 0).all() or (d < 0).all()
    return 2 / 2 ** len(d)


def fd_subject(filt: str, mode: str, metric: str) -> np.ndarray:
    block = facedec["results"][filt][mode]["per_subject"]
    return np.asarray([block[s][metric] for s in sorted(block)], dtype=float)


def nc_subject(filt: str, tag: str, mode: str, metric: str) -> np.ndarray:
    ps = controls["per_subject"]
    return np.asarray([ps[s][filt][tag][mode][metric] for s in sorted(ps)], dtype=float)


start_table("llrrrrr", r"Filter & Mode & Ledger PCC & Rerun PCC & NMSE & Amp.\ ratio & Evoked")
for f in ("softhfc", "raw"):
    for mode, label in SINGLE_MODES:
        v = facedec["results"][f][mode]
        if f == "softhfc":
            assert abs(ledger_cmp[mode]["delta"]) < 2e-6
            ledger = f"{ledger_cmp[mode]['ledger_pcc']:.4f}"
        else:
            ledger = "--"
        A(f"{'Soft-HFC' if f == 'softhfc' else 'Raw'} & {label} & {ledger} & "
          f"{v['historical_protocol_pcc']['mean']:.4f} & {v['nmse_trial_weighted']['mean']:.4f} & "
          f"{v['amp_ratio_trial_weighted']['mean']:.4f} & {v['evoked_score']['mean']:.4f}" + r" \\")
fd_tag = {}
for f in ("softhfc", "raw"):
    for metric in ("historical_protocol_pcc", "evoked_score"):
        d = fd_subject(f, "opm_as_grad", metric) - fd_subject(f, "default", metric)
        assert allpos_exact_p(d) < 1e-5 and (d > 0).all()
        fd_tag[(f, metric)] = (d.mean(), *bootstrap_ci(d))
fd_ceiling = facedec["results"]["softhfc"]["default"]["evoked_ceiling_target_split_half"]["mean"]
assert abs(facedec["results"]["raw"]["default"]["evoked_ceiling_target_split_half"]["mean"] - fd_ceiling) < 5e-4
ds, dsl, dsh = fd_tag[("softhfc", "historical_protocol_pcc")]
dr, drl, drh = fd_tag[("raw", "historical_protocol_pcc")]
es = fd_tag[("softhfc", "evoked_score")][0]
er = fd_tag[("raw", "evoked_score")][0]
finish_table(
    r"Corrected-pipeline FACE-DEC rerun, 21 participants. Ledger and rerun PCC use the original "
    r"evaluation protocol; every recomputed Soft-HFC value matches the ledger to within $2\times10^{-6}$. "
    r"NMSE, amplitude ratio and the evoked score are computed over all 256 trials per participant; "
    f"the evoked split-half ceiling of the target is ${fd_ceiling:.3f}$ in both filtering regimes. "
    r"The raw rows had no historical ledger entry. Tag-effect paired contrasts (gradiometer tag minus "
    f"default): PCC ${ds:+.4f}$ $[{dsl:+.4f}, {dsh:+.4f}]$ under Soft-HFC and ${dr:+.4f}$ "
    f"$[{drl:+.4f}, {drh:+.4f}]$ raw; evoked ${es:+.4f}$ and ${er:+.4f}$; each positive in all 21 "
    r"participants, exact two-sided sign-flip $p<10^{-5}$.",
    "tab:s-facedec-rerun")

mode_rows = [("monolithic", "Monolithic"), ("random_s42", "Random (seed 42)"),
             ("spatial_cluster", "Spatial cluster"), ("axis_partitioned", "Axis")]
start_table("llrrr", r"Filter & Partition & PCC [95\% CI] & NMSE & Evoked")
for f in ("raw", "softhfc"):
    for mode, label in mode_rows:
        v = controls["cohort_summary"][f]["mag"][mode]
        p = v["pcc_trial_weighted"]
        A(f"{'Raw' if f == 'raw' else 'Soft-HFC'} & {label} & "
          f"{p['mean']:.4f} [{p['ci_low']:.4f}, {p['ci_high']:.4f}] & "
          f"{v['nmse_trial_weighted']['mean']:.4f} & {v['evoked_score']['mean']:.4f}" + r" \\")
nc_pcc = {(f, t, m): nc_subject(f, t, m, "pcc_trial_weighted")
          for f in ("raw", "softhfc") for t in ("mag", "grad") for m, _ in mode_rows}
sp = {}
for f in ("raw", "softhfc"):
    for name, a, b in (("axis_vs_spatial", "axis_partitioned", "spatial_cluster"),
                       ("spatial_vs_random", "spatial_cluster", "random_s42")):
        d = nc_pcc[(f, "mag", a)] - nc_pcc[(f, "mag", b)]
        assert (d > 0).all()
        sp[(f, name)] = (d.mean(), *bootstrap_ci(d))
grad_sr = {f: (nc_pcc[(f, "grad", "spatial_cluster")] - nc_pcc[(f, "grad", "random_s42")]).mean()
           for f in ("raw", "softhfc")}
grad_as = {f: (nc_pcc[(f, "grad", "axis_partitioned")] - nc_pcc[(f, "grad", "spatial_cluster")]).mean()
           for f in ("raw", "softhfc")}
ceil_raw = controls["cohort_summary"]["raw"]["mag"]["monolithic"]["evoked_ceiling_target_split_half"]["mean"]
ceil_soft = controls["cohort_summary"]["softhfc"]["mag"]["monolithic"]["evoked_ceiling_target_split_half"]["mean"]
ev_ar = nc_subject("raw", "mag", "axis_partitioned", "evoked_score") - nc_subject("raw", "mag", "random_s42", "evoked_score")
assert (ev_ar > 0).all()
avs = sp[("raw", "axis_vs_spatial")]
avs_s = sp[("softhfc", "axis_vs_spatial")]
svr = sp[("raw", "spatial_vs_random")]
svr_s = sp[("softhfc", "spatial_vs_random")]
finish_table(
    r"Spatial-cluster control on the triaxial cohort, magnetometer tag, ten participants, with "
    r"participant bootstrap intervals. The evoked split-half ceiling of the target is "
    f"${ceil_raw:.4f}$ raw and ${ceil_soft:.4f}$ under Soft-HFC. Paired contrasts: axis minus spatial "
    f"${avs[0]:+.4f}$ $[{avs[1]:+.4f}, {avs[2]:+.4f}]$ raw and ${avs_s[0]:+.4f}$ "
    f"$[{avs_s[1]:+.4f}, {avs_s[2]:+.4f}]$ Soft-HFC; spatial minus random ${svr[0]:+.4f}$ raw and "
    f"${svr_s[0]:+.4f}$ Soft-HFC; each positive in all ten participants, as is the evoked axis-minus-random "
    f"contrast (${ev_ar.mean():+.4f}$ raw), so each exact two-sided sign-flip $p$ equals the $n{{=}}10$ "
    r"floor of $0.0020$. Under the gradiometer tag the spatial control falls below random "
    f"(${grad_sr['raw']:+.4f}$ raw, ${grad_sr['softhfc']:+.4f}$ Soft-HFC) while axis exceeds spatial by "
    f"${grad_as['raw']:+.4f}$ raw and ${grad_as['softhfc']:+.4f}$ Soft-HFC.",
    "tab:s-spatial-controls")


def alpha_subject(alpha: str, mode: str) -> np.ndarray:
    ps = controls["per_subject"]
    if alpha == "0.25":
        return nc_subject("softhfc", "mag", mode, "pcc_trial_weighted")
    return np.asarray([ps[s]["alpha_sweep_mag"][alpha][mode]["pcc_trial_weighted"] for s in sorted(ps)],
                      dtype=float)


start_table("lrrrrr", r"$\alpha$ & Monolithic & Axis & $\Delta$ (Axis $-$ Mono) & Positive & Exact $p$")
for alpha, label in (("0.1", "0.1"), ("0.25", "0.25 (main grid)"), ("0.5", "0.5"), ("1.0", "1.0 (full HFC)")):
    mono = alpha_subject(alpha, "monolithic")
    axis = alpha_subject(alpha, "axis_partitioned")
    d = axis - mono
    A(f"{label} & {mono.mean():.4f} & {axis.mean():.4f} & ${d.mean():+.4f}$ & "
      f"{int((d > 0).sum())}/{len(d)} & {exact_sign_flip_p(d):.2e}" + r" \\")
finish_table(
    r"Soft-HFC shrinkage sweep, magnetometer tag, mean PCC over ten participants. $\alpha=1.0$ is "
    r"standard full homogeneous field correction, which is rank-reducing; $\alpha=0.25$ is the value "
    r"used in the main grid. The axis-over-monolithic gain is stable across the shrinkage range and "
    r"largest under full HFC. The exact $p$ of $2.0\times10^{-3}$ is the $n=10$ floor.",
    "tab:s-alpha-sweep")

OUT.write_text("\n".join(L) + "\n")
print(f"wrote {OUT} ({len(L)} lines)")

ARXIV_OUT = BASE.parent / "arxiv" / "supplement_tables.tex"
ARXIV_OUT.write_text(("\n".join(L) + "\n").replace("{table*}", "{table}"))
print(f"wrote {ARXIV_OUT}")
