#!/usr/bin/env python3
"""Corrected-pipeline rerun of the FACE-DEC (ds005107) zero-shot reconstruction results.

Reviewer-requested rerun: recomputes the sensor-tag and geometry-ablation reconstruction
results on freshly streamed caches with the current (rank-aware SVD Soft-HFC, validated
event alignment) pipeline, under BOTH raw and Soft-HFC inputs, and adds per-trial NMSE,
amplitude ratio, band-power ratios, and a split-half evoked-preservation endpoint.

Two PCC computations are reported per (filter, mode):
  * `historical_protocol_pcc`: per-subject get_pcc over one batch of the first 64 trials,
    exactly as the published Table 2 numbers were produced (orchestrator protocol).
  * `pcc_trial_weighted`: mean per-trial PCC over all trials.

The output also compares `historical_protocol_pcc` (softhfc filter) against the stored
`results/summary_phase3_ablations.json` ledger mode by mode.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_nottingham_tag_partition_factorial import (  # noqa: E402
    compute_per_trial_pcc,
    package_versions,
    resolve_device,
    sha256_file,
)
from run_nottingham_reviewer_controls import (  # noqa: E402
    band_power_ratios,
    evoked_split_half,
    per_trial_amp_ratio,
    per_trial_nmse,
)

from opm_bridge.eval.metrics import (  # noqa: E402
    compute_paired_permutation_p_value,
    subject_bootstrap_ci,
)
from opm_bridge.models.vendor_brainomni.model_utils.loss import get_pcc  # noqa: E402
from opm_bridge.models.wrapper import load_brainomni_backbone  # noqa: E402
from opm_bridge.preprocessing.sensor_mapping import (  # noqa: E402
    align_subjects_by_sensor_geometry,
    apply_soft_hfc,
)

MODES = ["default", "opm_as_grad", "zero_orientation", "flip_orientation", "scramble_channels"]
BATCH_SIZE = 32
HIST_TRIALS = 64


def build_mode_inputs(mode: str, pos_al: Dict[str, np.ndarray], st_al: Dict[str, np.ndarray]):
    pos_m = {s: pos_al[s].copy() for s in pos_al}
    st_m = {s: st_al[s].copy() for s in st_al}
    if mode == "opm_as_grad":
        for s in st_m:
            st_m[s][:] = 2
    elif mode == "zero_orientation":
        for s in pos_m:
            pos_m[s][:, 3:] = 0.0
    elif mode == "flip_orientation":
        for s in pos_m:
            pos_m[s][:, 3:] = -pos_m[s][:, 3:]
    elif mode == "scramble_channels":
        rng = np.random.default_rng(42)
        perm = rng.permutation(next(iter(pos_m.values())).shape[0])
        for s in pos_m:
            pos_m[s] = pos_m[s][perm]
            st_m[s] = st_m[s][perm]
    return pos_m, st_m


@torch.no_grad()
def evaluate_subject(
    backbone: torch.nn.Module,
    x: np.ndarray,
    pos: np.ndarray,
    st: np.ndarray,
    device: torch.device,
) -> Dict:
    tok = backbone.tokenizer
    n_trials = x.shape[0]

    # Historical protocol: single batch, first 64 trials, batch-level get_pcc.
    xb = torch.from_numpy(x[:HIST_TRIALS]).float().to(device)
    b = len(xb)
    pb = torch.from_numpy(pos).float().unsqueeze(0).expand(b, -1, -1).to(device)
    sb = torch.from_numpy(st).long().unsqueeze(0).expand(b, -1).to(device)
    x_unf = tok.unfold(xb, overlap_ratio=0.0)
    se = tok.sensor_embed(pb, sb)
    feat = tok.encoder(x_unf, se)
    q_feat, _, _ = tok.quantizer(feat)
    x_rec = tok.decoder(q_feat, se)
    hist_pcc = float(get_pcc(tok.norm_target(x_unf), x_rec).cpu().item())

    # Extended metrics over all trials.
    trial_pccs: List[float] = []
    nmses: List[float] = []
    amp_ratios: List[float] = []
    rec_chunks: List[torch.Tensor] = []
    tgt_chunks: List[torch.Tensor] = []
    for b_start in range(0, n_trials, BATCH_SIZE):
        xb = torch.from_numpy(x[b_start : b_start + BATCH_SIZE]).float().to(device)
        b_curr = len(xb)
        pb = torch.from_numpy(pos).float().unsqueeze(0).expand(b_curr, -1, -1).to(device)
        sb = torch.from_numpy(st).long().unsqueeze(0).expand(b_curr, -1).to(device)
        x_unf = tok.unfold(xb, overlap_ratio=0.0)
        x_tgt = tok.norm_target(x_unf)
        se = tok.sensor_embed(pb, sb)
        feat = tok.encoder(x_unf, se)
        q_feat, _, _ = tok.quantizer(feat)
        x_rec = tok.decoder(q_feat, se).float()
        trial_pccs.extend(compute_per_trial_pcc(x_rec, x_tgt).tolist())
        nmses.extend(per_trial_nmse(x_rec, x_tgt).tolist())
        amp_ratios.extend(per_trial_amp_ratio(x_rec, x_tgt).tolist())
        rec_chunks.append(x_rec.cpu())
        tgt_chunks.append(x_tgt.cpu())

    rec_all = torch.cat(rec_chunks, dim=0)
    tgt_all = torch.cat(tgt_chunks, dim=0)
    out = {
        "historical_protocol_pcc": hist_pcc,
        "pcc_trial_weighted": float(np.mean(trial_pccs)),
        "nmse_trial_weighted": float(np.mean(nmses)),
        "amp_ratio_trial_weighted": float(np.mean(amp_ratios)),
        "band_power_ratios_rec_over_target": band_power_ratios(rec_all, tgt_all),
        "n_trials": n_trials,
    }
    # All trials are face stimuli: one-class split-half face-evoked endpoint.
    out.update(evoked_split_half(rec_all, tgt_all, np.zeros(n_trials, dtype=np.int64)))
    return out


def run(data_dir: Path, out_file: Path, device_name: str) -> None:
    device = resolve_device(device_name)
    print(f"Device: {device} | Loading pretrained BrainOmni tokenizer...")
    bb_pt = load_brainomni_backbone("tiny", True, True).to(device)
    bb_pt.eval()

    raw_X, raw_pos, raw_st = {}, {}, {}
    cache_shas = {}
    for sdir in sorted(p for p in data_dir.iterdir() if p.is_dir() and p.name.startswith("sub-")):
        pt_files = sorted(sdir.glob("*_256hz.pt"))
        if not pt_files:
            continue
        d = torch.load(pt_files[0], weights_only=False)
        s = d["subject_id"]
        raw_X[s] = d["x"].float().numpy()
        raw_pos[s] = d["pos_ori"].float().numpy()
        raw_st[s] = d["sensor_type"].long().numpy()
        cache_shas[s] = {"path": str(pt_files[0]), "sha256": sha256_file(pt_files[0])}
    subjects = sorted(raw_X.keys())
    print(f"Loaded {len(subjects)} subjects.")
    if len(subjects) != 21:
        raise ValueError(f"Expected 21 subjects, found {len(subjects)}: {subjects}")

    X_al, pos_al, st_al = align_subjects_by_sensor_geometry(raw_X, raw_pos, raw_st)
    n_aligned = next(iter(pos_al.values())).shape[0]
    print(f"Aligned channels: {n_aligned}")

    results: Dict[str, dict] = {}
    for filter_name in ("raw", "softhfc"):
        X_f = {
            s: (apply_soft_hfc(X_al[s], pos_al[s][:, 3:6], alpha=0.25) if filter_name == "softhfc" else X_al[s])
            for s in subjects
        }
        results[filter_name] = {}
        for mode in MODES:
            pos_m, st_m = build_mode_inputs(mode, pos_al, st_al)
            per_subj = {}
            for s in subjects:
                per_subj[s] = evaluate_subject(bb_pt, X_f[s], pos_m[s], st_m[s], device)
            block: Dict = {"per_subject": per_subj}
            for metric in ("historical_protocol_pcc", "pcc_trial_weighted", "nmse_trial_weighted",
                           "amp_ratio_trial_weighted", "evoked_score",
                           "evoked_ceiling_target_split_half"):
                vals = np.array([per_subj[s][metric] for s in subjects])
                ci = subject_bootstrap_ci(vals, n_resamples=10_000, rng_seed=42)
                block[metric] = {"mean": ci.mean, "ci_low": ci.ci_low, "ci_high": ci.ci_high}
            results[filter_name][mode] = block
            print(
                f"[{filter_name}|{mode:18s}] hist64 {block['historical_protocol_pcc']['mean']:.4f} | "
                f"all-trial {block['pcc_trial_weighted']['mean']:.4f} | "
                f"nmse {block['nmse_trial_weighted']['mean']:.4f} | "
                f"evoked {block['evoked_score']['mean']:.4f}"
            )

        # Tag effect test: opm_as_grad vs default, paired across subjects.
        tag_tests = {}
        for metric in ("historical_protocol_pcc", "pcc_trial_weighted", "evoked_score",
                       "amp_ratio_trial_weighted"):
            g = np.array([results[filter_name]["opm_as_grad"]["per_subject"][s][metric] for s in subjects])
            m = np.array([results[filter_name]["default"]["per_subject"][s][metric] for s in subjects])
            ci = subject_bootstrap_ci(g - m, n_resamples=10_000, rng_seed=42)
            tag_tests[metric] = {
                "delta_grad_minus_mag": ci.mean, "ci_low": ci.ci_low, "ci_high": ci.ci_high,
                "p_value": compute_paired_permutation_p_value(g - m),
                "n_subjects_positive": int(np.sum((g - m) > 0)),
            }
        results[filter_name]["tag_effect_tests"] = tag_tests

    # Compare against the stored historical ledger (Soft-HFC protocol).
    comparison = {}
    hist_path = Path("results/summary_phase3_ablations.json")
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())["zero_shot_tokenizer_pcc_by_geometry_mode"]
        for mode in MODES:
            if mode in hist:
                old = float(hist[mode]["mean_pcc"])
                new = float(results["softhfc"][mode]["historical_protocol_pcc"]["mean"])
                comparison[mode] = {"ledger_pcc": old, "rerun_pcc": new, "delta": new - old}

    payload = {
        "dataset": "ds005107_facedec_21subjects_aligned",
        "description": "Corrected-pipeline FACE-DEC reconstruction rerun with raw + Soft-HFC, NMSE, amplitude, band power, and evoked endpoints",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "n_subjects": len(subjects),
        "aligned_channels": n_aligned,
        "historical_protocol_trials": HIST_TRIALS,
        "caches": cache_shas,
        "results": results,
        "comparison_to_historical_ledger_softhfc": comparison,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved FACE-DEC rerun to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=str, default="data/cache/ds005107")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    run(Path(args.data_dir), Path(args.out), args.device)


if __name__ == "__main__":
    main()
