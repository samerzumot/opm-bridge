#!/usr/bin/env python3
"""Reviewer-requested Nottingham controls on the corrected caches.

Adds, on top of the existing tag x partition factorial:
1. A size-matched SPATIAL-CLUSTER partition (3 contiguous spatial groups matched to the
   per-subject (|Z|, |X|, |Y|) channel counts). Tests whether the axis advantage is
   explained by generic within-group homogeneity rather than orientation alignment.
2. Per-trial normalized MSE and amplitude ratio alongside PCC, plus band-power ratios
   of reconstruction vs target, for every condition.
3. A split-half stimulus-locked endpoint: correlation of the reconstructed evoked
   response (half A) with the independent target evoked response (half B), against the
   target split-half ceiling.
4. A Soft-HFC alpha sweep (0.1, 0.5) and standard hard HFC (alpha = 1.0) for the
   monolithic and axis-partitioned modes under the MAG tag.
5. Explicit saved partition assignments (axis, spatial, and all 10 historical random
   seeds) for release.

Reconstructed and recomputed monolithic / axis / random(seed 42) PCCs double as a
consistency check against the corrected factorial ledger.
"""

from __future__ import annotations

import argparse
import hashlib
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
    reconstruct_partition,
    resolve_device,
    sha256_file,
    subject_ci,
    validate_corrected_cache,
)

from opm_bridge.data.schema import SensorMetadata  # noqa: E402
from opm_bridge.eval.metrics import compute_paired_permutation_p_value  # noqa: E402
from opm_bridge.models.wrapper import load_brainomni_backbone  # noqa: E402
from opm_bridge.preprocessing.sensor_mapping import (  # noqa: E402
    apply_soft_hfc,
    normalize_sensor_positions,
    sensortype_wise_normalize,
)

BATCH_SIZE = 16
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 80.0),
}
SFREQ = 256.0


def spatial_cluster_partition(
    positions: np.ndarray, group_sizes: List[int], seed: int = 42
) -> List[List[int]]:
    """Partition channels into 3 spatially contiguous groups with exact target sizes.

    KMeans on 3D channel positions (coincident triaxial channels share a position and
    therefore start in the same cluster), then deterministic greedy reassignment of the
    channels farthest from their own centroid to the nearest under-filled cluster until
    sizes match `group_sizes` exactly.
    """
    from sklearn.cluster import KMeans

    n = positions.shape[0]
    if sum(group_sizes) != n:
        raise ValueError(f"group sizes {group_sizes} do not sum to {n}")
    km = KMeans(n_clusters=3, n_init=10, random_state=seed)
    labels = km.fit_predict(positions)
    centroids = km.cluster_centers_

    # Map cluster ids to target sizes: largest cluster -> largest target.
    cluster_order = np.argsort([-np.sum(labels == k) for k in range(3)])
    target_order = np.argsort([-s for s in group_sizes])
    target_for_cluster = {}
    for c_id, t_id in zip(cluster_order, target_order):
        target_for_cluster[int(c_id)] = int(t_id)
    # Relabel so that group g must reach size group_sizes[g]
    labels = np.array([target_for_cluster[int(l)] for l in labels], dtype=np.int64)
    cent = np.zeros((3, positions.shape[1]))
    for g in range(3):
        src = [c for c, t in target_for_cluster.items() if t == g][0]
        cent[g] = centroids[src]

    sizes = [int(np.sum(labels == g)) for g in range(3)]
    # Greedy rebalance, deterministic.
    while sizes != list(group_sizes):
        over = [g for g in range(3) if sizes[g] > group_sizes[g]]
        under = [g for g in range(3) if sizes[g] < group_sizes[g]]
        g_over = over[0]
        # Candidate: channel in g_over farthest from its centroid, closest to an
        # under-filled centroid; ties broken by channel index.
        idxs = np.where(labels == g_over)[0]
        d_own = np.linalg.norm(positions[idxs] - cent[g_over], axis=1)
        d_under = np.min(
            np.stack([np.linalg.norm(positions[idxs] - cent[g], axis=1) for g in under]),
            axis=0,
        )
        score = d_own - d_under
        move = idxs[int(np.argmax(score))]
        d_to_under = [(np.linalg.norm(positions[move] - cent[g]), g) for g in under]
        labels[move] = min(d_to_under)[1]
        sizes = [int(np.sum(labels == g)) for g in range(3)]

    return [np.where(labels == g)[0].tolist() for g in range(3)]


def band_power_ratios(rec: torch.Tensor, tgt: torch.Tensor) -> Dict[str, float]:
    """Mean reconstruction/target power ratio per canonical band over all trials."""
    d = rec.shape[-1]
    freqs = np.fft.rfftfreq(d, d=1.0 / SFREQ)
    rec_p = (torch.abs(torch.fft.rfft(rec.float(), dim=-1)) ** 2).mean(dim=(0, 1, 2)).cpu().numpy()
    tgt_p = (torch.abs(torch.fft.rfft(tgt.float(), dim=-1)) ** 2).mean(dim=(0, 1, 2)).cpu().numpy()
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        if m.any():
            out[name] = float(rec_p[m].sum() / max(tgt_p[m].sum(), 1e-12))
    return out


def per_trial_nmse(rec: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
    num = ((rec.float() - tgt.float()) ** 2).sum(dim=(1, 2, 3))
    den = (tgt.float() ** 2).sum(dim=(1, 2, 3)).clamp_min(1e-12)
    return (num / den).cpu().numpy()


def per_trial_amp_ratio(rec: torch.Tensor, tgt: torch.Tensor) -> np.ndarray:
    r = rec.float().std(dim=(1, 2, 3))
    t = tgt.float().std(dim=(1, 2, 3)).clamp_min(1e-12)
    return (r / t).cpu().numpy()


def _flat_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def evoked_split_half(
    rec_all: torch.Tensor, tgt_all: torch.Tensor, y: np.ndarray
) -> Dict[str, float]:
    """Stimulus-locked endpoint.

    Within each class, even-indexed trials form half A and odd-indexed trials half B
    (deterministic). Score: corr(evoked of reconstructions on one half, evoked of
    targets on the other half), symmetrized. Ceiling: corr(target evoked A, target
    evoked B). Correlations are over the flattened (C, W, D) evoked array, averaged
    over the two classes.
    """
    rec = rec_all.float().cpu().numpy()
    tgt = tgt_all.float().cpu().numpy()
    scores, ceilings, rand_floors = [], [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        a, b = idx[0::2], idx[1::2]
        tgt_a, tgt_b = tgt[a].mean(axis=0), tgt[b].mean(axis=0)
        rec_a, rec_b = rec[a].mean(axis=0), rec[b].mean(axis=0)
        scores.append(0.5 * (_flat_corr(rec_a, tgt_b) + _flat_corr(rec_b, tgt_a)))
        ceilings.append(_flat_corr(tgt_a, tgt_b))
        rand_floors.append(_flat_corr(rec_a, rec_b))
    return {
        "evoked_score": float(np.mean(scores)),
        "evoked_ceiling_target_split_half": float(np.mean(ceilings)),
        "evoked_rec_split_half": float(np.mean(rand_floors)),
    }


def evaluate_mode(
    backbone: torch.nn.Module,
    x_norm: np.ndarray,
    pos_full: np.ndarray,
    st_full: np.ndarray,
    groups: List[List[int]] | None,
    y: np.ndarray,
    device: torch.device,
) -> Dict:
    """Reconstruct under a partition (None = monolithic) and compute all metrics."""
    n_trials = x_norm.shape[0]
    tok = backbone.tokenizer
    trial_pccs: List[float] = []
    nmses: List[float] = []
    amp_ratios: List[float] = []
    rec_chunks: List[torch.Tensor] = []
    tgt_chunks: List[torch.Tensor] = []

    with torch.no_grad():
        for b_start in range(0, n_trials, BATCH_SIZE):
            xb = torch.from_numpy(x_norm[b_start : b_start + BATCH_SIZE]).float().to(device)
            b_curr = len(xb)
            pb = torch.from_numpy(pos_full).float().unsqueeze(0).expand(b_curr, -1, -1).to(device)
            sb = torch.from_numpy(st_full).long().unsqueeze(0).expand(b_curr, -1).to(device)

            x_unf = tok.unfold(xb, overlap_ratio=0.0)
            x_tgt = tok.norm_target(x_unf)
            if groups is None:
                se = tok.sensor_embed(pb, sb)
                feat = tok.encoder(x_unf, se)
                q, _, _ = tok.quantizer(feat)
                x_rec = tok.decoder(q, se).float()
            else:
                x_rec = torch.zeros_like(x_tgt)
                for grp in groups:
                    idx_t = torch.tensor(grp, dtype=torch.long, device=device)
                    rec_sub = reconstruct_partition(
                        backbone,
                        xb.index_select(1, idx_t),
                        pb.index_select(1, idx_t),
                        sb.index_select(1, idx_t),
                    )
                    x_rec.index_copy_(1, idx_t, rec_sub)

            trial_pccs.extend(compute_per_trial_pcc(x_rec, x_tgt).tolist())
            nmses.extend(per_trial_nmse(x_rec, x_tgt).tolist())
            amp_ratios.extend(per_trial_amp_ratio(x_rec, x_tgt).tolist())
            rec_chunks.append(x_rec.cpu())
            tgt_chunks.append(x_tgt.cpu())

    rec_all = torch.cat(rec_chunks, dim=0)
    tgt_all = torch.cat(tgt_chunks, dim=0)
    out = {
        "trial_pccs": trial_pccs,
        "pcc_trial_weighted": float(np.mean(trial_pccs)),
        "nmse_trial_weighted": float(np.mean(nmses)),
        "trial_nmses": nmses,
        "amp_ratio_trial_weighted": float(np.mean(amp_ratios)),
        "band_power_ratios_rec_over_target": band_power_ratios(rec_all, tgt_all),
    }
    out.update(evoked_split_half(rec_all, tgt_all, y))
    return out


def run(data_dir: Path, out_file: Path, subjects: List[str], device_name: str,
        alphas: List[float]) -> None:
    device = resolve_device(device_name)
    print(f"Device: {device} | Loading pretrained BrainOmni tokenizer...")
    bb_pt = load_brainomni_backbone("tiny", True, True).to(device)
    bb_pt.eval()

    pt_files = [data_dir / f"{s}_ses-001_task-braille_run-001_256hz.pt" for s in subjects]
    missing = [str(p) for p in pt_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing corrected caches: {missing}")
    cache_records = [validate_corrected_cache(p) for p in pt_files]

    checkpoint_dir = out_file.parent / f"{out_file.stem}-subjects"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    script_sha = sha256_file(Path(__file__).resolve())

    all_subject_data: Dict[str, dict] = {}
    partition_assignments: Dict[str, dict] = {}

    for p, record in zip(pt_files, cache_records):
        sub = record["subject_id"]
        ckpt_path = checkpoint_dir / f"{sub}.json"
        identity = {
            "schema_version": 1,
            "subject_id": sub,
            "cache_sha256": record["cache_sha256"],
            "runner_sha256": script_sha,
            "alphas": alphas,
        }
        if ckpt_path.exists():
            ckpt = json.loads(ckpt_path.read_text())
            if {k: ckpt.get(k) for k in identity} == identity:
                all_subject_data[sub] = ckpt["results"]
                partition_assignments[sub] = ckpt["partitions"]
                print(f"--- Resumed {sub} from checkpoint ---")
                continue
            raise ValueError(f"Stale checkpoint {ckpt_path}; delete it to recompute.")

        d = torch.load(p, weights_only=False)
        x_raw_ft = d["x_raw_ft"].numpy()
        y = d["labels"].numpy().astype(np.int64)
        meta: SensorMetadata = d["meta"]
        n_trials = len(y)

        pos_ori_base, st_base, _ = normalize_sensor_positions(meta, mapping_mode="default")
        axis_groups = {ax: [i for i, a in enumerate(meta.axis_labels) if a == ax] for ax in ("Z", "X", "Y")}
        group_sizes = [len(axis_groups["Z"]), len(axis_groups["X"]), len(axis_groups["Y"])]
        n_ch = x_raw_ft.shape[1]
        print(f"\n--- {sub}: {n_trials} trials, {n_ch} channels, Z/X/Y = {group_sizes} ---")

        spatial_groups = spatial_cluster_partition(pos_ori_base[:, :3], group_sizes, seed=42)
        rand_groups_by_seed = {}
        for seed in [42, 101, 102, 103, 104, 105, 106, 107, 108, 109]:
            perm = np.random.default_rng(seed).permutation(n_ch)
            s0, s1 = group_sizes[0], group_sizes[1]
            rand_groups_by_seed[str(seed)] = [
                perm[:s0].tolist(), perm[s0 : s0 + s1].tolist(), perm[s0 + s1 :].tolist(),
            ]
        partition_assignments[sub] = {
            "axis_groups": axis_groups,
            "spatial_cluster_groups": spatial_groups,
            "random_partition_groups_by_seed": rand_groups_by_seed,
            "group_sizes_zxy": group_sizes,
        }

        axis_group_list = [axis_groups["Z"], axis_groups["X"], axis_groups["Y"]]
        sub_results: Dict[str, dict] = {}
        for filter_name in ("raw", "softhfc"):
            x_filtered = (
                apply_soft_hfc(x_raw_ft, pos_ori_base[:, 3:6], alpha=0.25)
                if filter_name == "softhfc"
                else x_raw_ft.copy()
            )
            sub_results[filter_name] = {}
            for tag_name in ("mag", "grad"):
                st_current = st_base.copy()
                st_current[:] = 2 if tag_name == "grad" else 1
                x_norm = np.stack(
                    [sensortype_wise_normalize(x_filtered[i], st_current) for i in range(n_trials)], axis=0
                )
                modes = {
                    "monolithic": None,
                    "axis_partitioned": axis_group_list,
                    "random_s42": rand_groups_by_seed["42"],
                    "spatial_cluster": spatial_groups,
                }
                sub_results[filter_name][tag_name] = {}
                for mode_name, groups in modes.items():
                    res = evaluate_mode(bb_pt, x_norm, pos_ori_base, st_current, groups, y, device)
                    sub_results[filter_name][tag_name][mode_name] = res
                row = sub_results[filter_name][tag_name]
                print(
                    f"  [{filter_name}|{tag_name}] mono {row['monolithic']['pcc_trial_weighted']:.4f} | "
                    f"rand {row['random_s42']['pcc_trial_weighted']:.4f} | "
                    f"spatial {row['spatial_cluster']['pcc_trial_weighted']:.4f} | "
                    f"axis {row['axis_partitioned']['pcc_trial_weighted']:.4f}"
                )

        # Alpha sweep, MAG tag, monolithic + axis.
        sub_results["alpha_sweep_mag"] = {}
        for alpha in alphas:
            x_f = apply_soft_hfc(x_raw_ft, pos_ori_base[:, 3:6], alpha=alpha)
            st_current = st_base.copy()
            st_current[:] = 1
            x_norm = np.stack(
                [sensortype_wise_normalize(x_f[i], st_current) for i in range(n_trials)], axis=0
            )
            sub_results["alpha_sweep_mag"][str(alpha)] = {
                "monolithic": evaluate_mode(bb_pt, x_norm, pos_ori_base, st_current, None, y, device),
                "axis_partitioned": evaluate_mode(
                    bb_pt, x_norm, pos_ori_base, st_current, axis_group_list, y, device
                ),
            }
            row = sub_results["alpha_sweep_mag"][str(alpha)]
            print(
                f"  [alpha={alpha}] mono {row['monolithic']['pcc_trial_weighted']:.4f} | "
                f"axis {row['axis_partitioned']['pcc_trial_weighted']:.4f}"
            )

        all_subject_data[sub] = sub_results
        ckpt_path.write_text(json.dumps(
            {**identity, "partitions": partition_assignments[sub], "results": sub_results}, indent=2
        ) + "\n")
        print(f"  Saved checkpoint: {ckpt_path}")

    # Cohort summaries and the key hypothesis tests.
    subs = sorted(all_subject_data.keys())

    def arr(filter_name, tag_name, mode, metric="pcc_trial_weighted"):
        return np.array([all_subject_data[s][filter_name][tag_name][mode][metric] for s in subs])

    cohort, tests = {}, {}
    for filter_name in ("raw", "softhfc"):
        cohort[filter_name], tests[filter_name] = {}, {}
        for tag_name in ("mag", "grad"):
            cohort[filter_name][tag_name] = {}
            for mode in ("monolithic", "random_s42", "spatial_cluster", "axis_partitioned"):
                entry = {}
                for metric in ("pcc_trial_weighted", "nmse_trial_weighted",
                               "amp_ratio_trial_weighted", "evoked_score",
                               "evoked_ceiling_target_split_half"):
                    ci = subject_ci(arr(filter_name, tag_name, mode, metric))
                    entry[metric] = {"mean": ci.mean, "ci_low": ci.ci_low, "ci_high": ci.ci_high}
                cohort[filter_name][tag_name][mode] = entry
            pairs = {
                "axis_vs_spatial": ("axis_partitioned", "spatial_cluster"),
                "spatial_vs_random_s42": ("spatial_cluster", "random_s42"),
                "axis_vs_random_s42": ("axis_partitioned", "random_s42"),
            }
            tests[filter_name][tag_name] = {}
            for name, (m1, m2) in pairs.items():
                block = {}
                for metric in ("pcc_trial_weighted", "evoked_score"):
                    diff = arr(filter_name, tag_name, m1, metric) - arr(filter_name, tag_name, m2, metric)
                    ci = subject_ci(diff)
                    block[metric] = {
                        "delta": ci.mean, "ci_low": ci.ci_low, "ci_high": ci.ci_high,
                        "p_value": compute_paired_permutation_p_value(diff),
                    }
                tests[filter_name][tag_name][name] = block

    sweep = {}
    for alpha in alphas:
        key = str(alpha)
        mono = np.array([all_subject_data[s]["alpha_sweep_mag"][key]["monolithic"]["pcc_trial_weighted"] for s in subs])
        axis = np.array([all_subject_data[s]["alpha_sweep_mag"][key]["axis_partitioned"]["pcc_trial_weighted"] for s in subs])
        ci_m, ci_a, ci_d = subject_ci(mono), subject_ci(axis), subject_ci(axis - mono)
        sweep[key] = {
            "monolithic_pcc": {"mean": ci_m.mean, "ci_low": ci_m.ci_low, "ci_high": ci_m.ci_high},
            "axis_pcc": {"mean": ci_a.mean, "ci_low": ci_a.ci_low, "ci_high": ci_a.ci_high},
            "axis_minus_mono": {
                "delta": ci_d.mean, "ci_low": ci_d.ci_low, "ci_high": ci_d.ci_high,
                "p_value": compute_paired_permutation_p_value(axis - mono),
            },
        }

    payload = {
        "dataset": "nottingham_opm_triaxial_zenodo_11126593_full84trials",
        "description": "Reviewer controls: spatial-cluster partition, NMSE/amplitude/band-power, split-half evoked endpoint, alpha sweep incl. hard HFC",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "runner_sha256": script_sha,
        "n_subjects": len(subs),
        "caches": cache_records,
        "cohort_summary": cohort,
        "hypothesis_tests": tests,
        "alpha_sweep_mag": sweep,
        "partition_assignments": partition_assignments,
        "per_subject": all_subject_data,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved reviewer controls to {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subjects", nargs="+", default=[f"sub-{i}" for i in range(101, 111)])
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    args = parser.parse_args()
    run(Path(args.data_dir), Path(args.out), args.subjects, args.device, args.alphas)


if __name__ == "__main__":
    main()
