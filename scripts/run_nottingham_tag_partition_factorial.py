#!/usr/bin/env python3
"""Run Nottingham Triaxial Tag x Partition Factorial and Multi-Seed Controls.

This script executes:
1. Exact per-trial PCC logging alongside trial-weighted and batch-weighted aggregations.
2. The full factorial grid across:
   - Tag: MAG (type=1) vs GRAD (type=2)
   - Filter: Raw vs Soft-HFC (alpha=0.25)
   - Partition: Monolithic, Random 3-way split, Axis-partitioned (Z, X, Y),
                Radial only (Z), Tangential only (X, Y)
3. 10 Random partition seeds with group sizes strictly matched to per-subject (|Z|, |X|, |Y|) counts.
4. Downstream 5-fold cross-validated linear probe decoding (Pretrained, Control A, Classical).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

from opm_bridge.data.schema import CoordinateFrame, SensorMetadata
from opm_bridge.eval.metrics import (
    compute_paired_permutation_p_value,
    eval_linear_probe_from_embeddings,
    subject_bootstrap_ci,
)
from opm_bridge.models.baselines import ClassicalBandPowerDecoder
from huggingface_hub import hf_hub_download

from opm_bridge.models.wrapper import (
    BRAINOMNI_HF_REPO,
    BRAINOMNI_HF_REVISION,
    load_brainomni_backbone,
)
from opm_bridge.preprocessing.sensor_mapping import (
    apply_soft_hfc,
    normalize_sensor_positions,
    renormalize_channel_subset,
    sensortype_wise_normalize,
)

torch.serialization.add_safe_globals([SensorMetadata, CoordinateFrame])


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_corrected_cache(path: str | Path) -> dict:
    """Refuse caches that do not prove the corrected Nottingham event convention."""
    cache_path = Path(path)
    qc_path = cache_path.with_suffix(".qc.json")
    if not qc_path.exists():
        raise ValueError(f"Missing QC sidecar for {cache_path}")

    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    qc = json.loads(qc_path.read_text())
    cache_prov = payload.get("preprocessing", {})
    qc_prov = qc.get("provenance", {})
    for name, prov in (("cache", cache_prov), ("QC", qc_prov)):
        if prov.get("event_sample_offset") != -1:
            raise ValueError(f"{name} provenance lacks event_sample_offset=-1: {cache_path}")
        if prov.get("event_onset_validation") != "passed":
            raise ValueError(f"{name} provenance lacks passed onset validation: {cache_path}")
        if prov.get("stream_seconds") is not None:
            raise ValueError(f"{name} provenance is a truncated stream: {cache_path}")
        if prov.get("pipeline_version") != "2-svd-hfc-qc":
            raise ValueError(f"Unexpected pipeline version in {name}: {cache_path}")

    x = payload["x_raw_ft"]
    labels = payload["labels"]
    if tuple(x.shape)[0] != 84 or tuple(x.shape)[2] != 512:
        raise ValueError(f"Expected 84 x C x 512 cache, got {tuple(x.shape)}: {cache_path}")
    counts = torch.bincount(labels.to(torch.int64), minlength=2).tolist()
    if counts != [42, 42]:
        raise ValueError(f"Expected balanced 42/42 labels, got {counts}: {cache_path}")
    if not 155 <= tuple(x.shape)[1] <= 176:
        raise ValueError(f"Unexpected retained channel count {tuple(x.shape)[1]}: {cache_path}")
    if payload.get("subject_id") not in cache_path.name:
        raise ValueError(f"Subject ID does not match cache filename: {cache_path}")
    if cache_prov != qc_prov:
        raise ValueError(f"Cache and QC provenance differ: {cache_path}")

    return {
        "subject_id": payload["subject_id"],
        "cache_path": str(cache_path),
        "cache_sha256": sha256_file(cache_path),
        "qc_path": str(qc_path),
        "qc_sha256": sha256_file(qc_path),
        "shape": list(x.shape),
        "label_counts": counts,
        "provenance": cache_prov,
    }


def subject_ci(values: np.ndarray):
    """Return a cohort CI, or a point-only summary for an explicit n=1 pilot."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"Expected one value per subject, got shape {values.shape}")
    if len(values) == 1:
        point = float(values[0])
        return SimpleNamespace(mean=point, ci_low=point, ci_high=point)
    return subject_bootstrap_ci(values, n_resamples=10_000, rng_seed=42)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(name)


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def package_versions() -> dict:
    names = ["torch", "numpy", "scipy", "scikit-learn", "mne", "einops", "huggingface-hub"]
    return {name: importlib.metadata.version(name) for name in names}


def compute_per_trial_pcc(rec: torch.Tensor, raw: torch.Tensor) -> np.ndarray:
    """Compute Pearson correlation coefficient per trial.
    
    Args:
        rec: Reconstructed tensor of shape (B, C, W, D)
        raw: Normalized target tensor of shape (B, C, W, D)
        
    Returns:
        1D numpy array of length B with mean PCC across channels and windows for each trial.
    """
    B, C, W, D = rec.shape
    x = rec.float() - rec.float().mean(dim=-1, keepdim=True)
    y = raw.float() - raw.float().mean(dim=-1, keepdim=True)
    cov = (x * y).sum(dim=-1) * (1.0 / (D - 1))
    std_x = torch.std(rec.float(), dim=-1)
    std_y = torch.std(raw.float(), dim=-1)
    pcc_bcw = cov / (std_x * std_y + 1e-6)
    # Average across channels and temporal windows per trial: (B,)
    trial_pcc = pcc_bcw.mean(dim=(1, 2)).detach().cpu().numpy()
    return trial_pcc


def reconstruct_and_encode_partition(
    backbone: torch.nn.Module,
    x_sub: torch.Tensor,  # (B, C_grp, L)
    pos_sub: torch.Tensor,  # (B, C_grp, 6)
    st_sub: torch.Tensor,  # (B, C_grp)
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pass a channel subset through BrainTokenizer and return (reconstructed_sub, latents_sub)."""
    x_rec = reconstruct_partition(backbone, x_sub, pos_sub, st_sub)
    tok = backbone.tokenizer
    # Latent encoding for linear probe
    feat_tok, _ = tok.tokenize(x_sub, pos_sub, st_sub, backbone.overlap_ratio)
    c_lat = feat_tok.shape[1]
    neuro = tok.encoder.neuros.type_as(feat_tok).detach().view(1, c_lat, 1, -1)
    h = backbone.projection(feat_tok + neuro)
    for block in backbone.blocks[:-1]:
        h = block(h)
    h = F.normalize(h, p=2.0, dim=-1, eps=1e-6)
    return x_rec, h


def reconstruct_partition(
    backbone: torch.nn.Module,
    x_sub: torch.Tensor,
    pos_sub: torch.Tensor,
    st_sub: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct a partition without computing unused downstream latents."""
    tok = backbone.tokenizer
    x_unf = tok.unfold(x_sub, overlap_ratio=0.0)
    se = tok.sensor_embed(pos_sub, st_sub)
    feat = tok.encoder(x_unf, se)
    q_feat, _, _ = tok.quantizer(feat)
    return tok.decoder(q_feat, se).float()


def run_benchmark(
    data_dir: str | Path,
    out_file: str | Path,
    manifest_out: str | Path,
    subjects_requested: List[str],
    seeds: List[int],
    device_name: str = "auto",
):
    device = resolve_device(device_name)
    print(f"Device: {device} | Loading BrainOmni backbones...")

    data_dir = Path(data_dir)
    out_file = Path(out_file)
    manifest_out = Path(manifest_out)
    if 42 not in seeds:
        raise ValueError("Seed 42 is required for the primary random-partition contrast")

    pt_files = [data_dir / f"{s}_ses-001_task-braille_run-001_256hz.pt" for s in subjects_requested]
    missing = [str(p) for p in pt_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing requested corrected caches: {missing}")
    cache_records = [validate_corrected_cache(p) for p in pt_files]
    found_subjects = [r["subject_id"] for r in cache_records]
    if found_subjects != subjects_requested:
        raise ValueError(f"Cache subjects {found_subjects} do not match requested order {subjects_requested}")

    checkpoint_path = Path(hf_hub_download(
        BRAINOMNI_HF_REPO,
        "tiny/BrainOmni.pt",
        revision=BRAINOMNI_HF_REVISION,
    ))
    config_path = Path(hf_hub_download(
        BRAINOMNI_HF_REPO,
        "tiny/model_cfg.json",
        revision=BRAINOMNI_HF_REVISION,
    ))
    script_path = Path(__file__).resolve()
    parser_path = Path(__file__).resolve().parents[1] / "src/opm_bridge/data/nottingham_opm.py"
    lock_path = Path(__file__).resolve().parents[1] / "uv.lock"
    git_status = git_output("status", "--short")
    git_diff = subprocess.check_output(["git", "diff", "--binary"])
    manifest = {
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_status": git_status.splitlines(),
        "git_diff_sha256": hashlib.sha256(git_diff).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "device": str(device),
        "packages": package_versions(),
        "brainomni": {
            "repository": BRAINOMNI_HF_REPO,
            "revision": BRAINOMNI_HF_REVISION,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
        },
        "code": {
            "factorial_runner": str(script_path),
            "factorial_runner_sha256": sha256_file(script_path),
            "event_parser": str(parser_path),
            "event_parser_sha256": sha256_file(parser_path),
            "uv_lock_sha256": sha256_file(lock_path),
        },
        "data_dir": str(data_dir),
        "subjects": subjects_requested,
        "random_partition_seeds": seeds,
        "event_sample_offset": -1,
        "event_onset_validation": "passed",
        "caches": cache_records,
        "result_path": str(out_file),
    }
    checkpoint_dir = out_file.parent / f"{out_file.stem}-subjects"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    manifest["subject_checkpoint_dir"] = str(checkpoint_dir)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n")

    bb_pt = load_brainomni_backbone("tiny", True, True).to(device)
    bb_rand = load_brainomni_backbone("tiny", False, False).to(device)
    bb_pt.eval()
    bb_rand.eval()
    dec = ClassicalBandPowerDecoder(sfreq=256.0)

    SEEDS = seeds
    BATCH_SIZE = 16

    # Results container
    # Structure: [subject][filter][tag][mode] -> metrics
    all_subject_data: Dict[str, dict] = {}
    cache_by_subject = {record["subject_id"]: record for record in cache_records}

    for p in pt_files:
        subject_id = p.name.split("_", 1)[0]
        checkpoint_path = checkpoint_dir / f"{subject_id}.json"
        checkpoint_identity = {
            "schema_version": 1,
            "subject_id": subject_id,
            "cache_sha256": cache_by_subject[subject_id]["cache_sha256"],
            "factorial_runner_sha256": manifest["code"]["factorial_runner_sha256"],
            "brainomni_checkpoint_sha256": manifest["brainomni"]["checkpoint_sha256"],
            "random_partition_seeds": SEEDS,
            "event_sample_offset": -1,
            "event_onset_validation": "passed",
        }
        if checkpoint_path.exists():
            checkpoint = json.loads(checkpoint_path.read_text())
            observed_identity = {key: checkpoint.get(key) for key in checkpoint_identity}
            if observed_identity != checkpoint_identity:
                raise ValueError(
                    f"Refusing stale or incompatible subject checkpoint {checkpoint_path}: "
                    f"expected {checkpoint_identity}, got {observed_identity}"
                )
            all_subject_data[subject_id] = checkpoint["results"]
            print(f"\n--- Resumed completed Subject: {subject_id} from {checkpoint_path} ---")
            continue

        d = torch.load(p, weights_only=False)
        sub = d["subject_id"]
        x_raw_ft = d["x_raw_ft"].numpy()  # (84, C, 512)
        y = d["labels"].numpy().astype(np.int64)
        meta: SensorMetadata = d["meta"]
        n_trials = len(y)

        print(f"\n--- Processing Subject: {sub} ({n_trials} trials, {meta.pos_3d.shape[0]} channels) ---")
        sub_results = {}

        # Determine exact axis group indices
        axis_groups = {}
        for ax in ("Z", "X", "Y"):
            axis_groups[ax] = [i for i, a in enumerate(meta.axis_labels) if a == ax]
        group_sizes = [len(axis_groups["Z"]), len(axis_groups["X"]), len(axis_groups["Y"])]
        print(f"  Axis channel counts: Z={group_sizes[0]}, X={group_sizes[1]}, Y={group_sizes[2]} (Total: {sum(group_sizes)})")

        for filter_name in ("raw", "softhfc"):
            sub_results[filter_name] = {}
            # Apply filter if softhfc
            pos_ori_base, st_base, _ = normalize_sensor_positions(meta, mapping_mode="default")
            if filter_name == "softhfc":
                x_filtered = apply_soft_hfc(x_raw_ft, pos_ori_base[:, 3:6], alpha=0.25)
            else:
                x_filtered = x_raw_ft.copy()

            for tag_name in ("mag", "grad"):
                sub_results[filter_name][tag_name] = {}
                
                # Setup sensor type
                st_current = st_base.copy()
                if tag_name == "grad":
                    st_current[:] = 2  # Set all to GRAD=2
                else:
                    st_current[:] = 1  # Set all to MAG=1

                # Normalize per sensor type
                x_norm = np.stack([sensortype_wise_normalize(x_filtered[i], st_current) for i in range(n_trials)], axis=0)

                # Precompute Classical Bandpower features
                bp_X = dec.extract_features(x_norm[:, :, 64:268])
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

                # Define arms to run for this (filter, tag) pair:
                # 1. monolithic
                # 2. axis_partitioned
                # 3. radial_only_z
                # 4. tangential_only_xy
                # 5. random_split_seeds (10 seeds)
                modes = ["monolithic", "axis_partitioned", "radial_only_z", "tangential_only_xy"]
                
                for mode in modes:
                    if mode == "radial_only_z":
                        sel_idx = axis_groups["Z"]
                    elif mode == "tangential_only_xy":
                        sel_idx = axis_groups["X"] + axis_groups["Y"]
                    else:
                        sel_idx = list(range(x_norm.shape[1]))

                    st_mode = st_current[sel_idx]
                    if mode in ("radial_only_z", "tangential_only_xy"):
                        # A channel subset stands for an array built from those channels
                        # alone, so every normalization is recomputed on the retained
                        # channels. sensortype_wise_normalize subtracts a common-average
                        # reference and divides by one scalar std over the channels it is
                        # given, so slicing its full-array output leaves the discarded
                        # axes inside the retained signal; positions and the classical
                        # features carry the same scope.
                        x_sub = x_filtered[:, sel_idx, :]
                        x_mode = np.stack(
                            [sensortype_wise_normalize(x_sub[i], st_mode) for i in range(n_trials)],
                            axis=0,
                        )
                        pos_mode = renormalize_channel_subset(pos_ori_base[sel_idx], st_mode)
                        bp_mode = dec.extract_features(x_mode[:, :, 64:268])
                    else:
                        x_mode = x_norm[:, sel_idx, :]
                        pos_mode = pos_ori_base[sel_idx]
                        bp_mode = bp_X
                    
                    # Compute PCC & latents in batches
                    all_trial_pccs: List[float] = []
                    all_batch_pccs: List[float] = []
                    latents_pt_list: List[np.ndarray] = []
                    latents_rand_list: List[np.ndarray] = []

                    with torch.no_grad():
                        for b_start in range(0, n_trials, BATCH_SIZE):
                            xb = torch.from_numpy(x_mode[b_start : b_start + BATCH_SIZE]).float().to(device)
                            b_curr = len(xb)
                            pb = torch.from_numpy(pos_mode).float().unsqueeze(0).expand(b_curr, -1, -1).to(device)
                            sb = torch.from_numpy(st_mode).long().unsqueeze(0).expand(b_curr, -1).to(device)

                            if mode == "axis_partitioned":
                                # Process each axis group independently
                                x_unf_full = bb_pt.tokenizer.unfold(xb, overlap_ratio=0.0)
                                x_tgt_full = bb_pt.tokenizer.norm_target(x_unf_full)
                                x_rec_full = torch.zeros_like(x_tgt_full)

                                h_pt_groups = []
                                h_rand_groups = []

                                for ax in ("Z", "X", "Y"):
                                    ax_idx = axis_groups[ax]
                                    idx_t = torch.tensor(ax_idx, dtype=torch.long, device=device)
                                    x_grp = xb.index_select(dim=1, index=idx_t)
                                    p_grp = pb.index_select(dim=1, index=idx_t)
                                    s_grp = sb.index_select(dim=1, index=idx_t)

                                    rec_sub, h_pt_sub = reconstruct_and_encode_partition(bb_pt, x_grp, p_grp, s_grp, device)
                                    x_rec_full.index_copy_(dim=1, index=idx_t, source=rec_sub)
                                    h_pt_groups.append(h_pt_sub)

                                    _, h_rand_sub = reconstruct_and_encode_partition(bb_rand, x_grp, p_grp, s_grp, device)
                                    h_rand_groups.append(h_rand_sub)

                                trial_pccs = compute_per_trial_pcc(x_rec_full, x_tgt_full)
                                all_trial_pccs.extend(trial_pccs.tolist())
                                all_batch_pccs.append(float(np.mean(trial_pccs)))

                                h_pt_cat = torch.cat(h_pt_groups, dim=1)
                                latents_pt_list.append(h_pt_cat[:, :, 1:3, :].mean(dim=2).reshape(b_curr, -1).cpu().numpy())

                                h_rand_cat = torch.cat(h_rand_groups, dim=1)
                                latents_rand_list.append(h_rand_cat[:, :, 1:3, :].mean(dim=2).reshape(b_curr, -1).cpu().numpy())

                            else:
                                # Monolithic / Radial / Tangential
                                x_unf_full = bb_pt.tokenizer.unfold(xb, overlap_ratio=0.0)
                                x_tgt_full = bb_pt.tokenizer.norm_target(x_unf_full)
                                se_pt = bb_pt.tokenizer.sensor_embed(pb, sb)
                                feat_pt = bb_pt.tokenizer.encoder(x_unf_full, se_pt)
                                q_pt, _, _ = bb_pt.tokenizer.quantizer(feat_pt)
                                x_rec_full = bb_pt.tokenizer.decoder(q_pt, se_pt).float()

                                trial_pccs = compute_per_trial_pcc(x_rec_full, x_tgt_full)
                                all_trial_pccs.extend(trial_pccs.tolist())
                                all_batch_pccs.append(float(np.mean(trial_pccs)))

                                # Latent encoding
                                f_tok, _ = bb_pt.tokenizer.tokenize(xb, pb, sb, bb_pt.overlap_ratio)
                                c_lat = f_tok.shape[1]
                                neuro = bb_pt.tokenizer.encoder.neuros.type_as(f_tok).detach().view(1, c_lat, 1, -1)
                                h_pt = bb_pt.projection(f_tok + neuro)
                                for blk in bb_pt.blocks[:-1]:
                                    h_pt = blk(h_pt)
                                h_pt = F.normalize(h_pt, p=2.0, dim=-1, eps=1e-6)
                                latents_pt_list.append(h_pt[:, :, 1:3, :].mean(dim=2).reshape(b_curr, -1).cpu().numpy())

                                f_tok_r, _ = bb_rand.tokenizer.tokenize(xb, pb, sb, bb_rand.overlap_ratio)
                                c_lat_r = f_tok_r.shape[1]
                                neuro_r = bb_rand.tokenizer.encoder.neuros.type_as(f_tok_r).detach().view(1, c_lat_r, 1, -1)
                                h_rand = bb_rand.projection(f_tok_r + neuro_r)
                                for blk in bb_rand.blocks[:-1]:
                                    h_rand = blk(h_rand)
                                h_rand = F.normalize(h_rand, p=2.0, dim=-1, eps=1e-6)
                                latents_rand_list.append(h_rand[:, :, 1:3, :].mean(dim=2).reshape(b_curr, -1).cpu().numpy())

                    emb_pt = np.concatenate(latents_pt_list, axis=0)
                    emb_rand = np.concatenate(latents_rand_list, axis=0)

                    # 5-fold cross-validation for Braille decoding
                    fold_scores = {"pretrained_linear_probe": [], "control_a_linear_probe": [], "classical_bandpower": []}
                    for tr_idx, te_idx in skf.split(x_mode, y):
                        for arm_name, feat_mat in [
                            ("pretrained_linear_probe", emb_pt),
                            ("control_a_linear_probe", emb_rand),
                            ("classical_bandpower", bp_mode),
                        ]:
                            m = eval_linear_probe_from_embeddings(feat_mat[tr_idx], y[tr_idx], feat_mat[te_idx], y[te_idx], seed=42)
                            fold_scores[arm_name].append(m["balanced_accuracy"])

                    sub_results[filter_name][tag_name][mode] = {
                        "n_channels": int(x_mode.shape[1]),
                        "n_trials": n_trials,
                        "trial_pccs": all_trial_pccs,
                        "pcc_trial_weighted": float(np.mean(all_trial_pccs)),
                        "pcc_batch_weighted": float(np.mean(all_batch_pccs)),
                        "braille_5fold_bacc": {k: float(np.mean(v)) for k, v in fold_scores.items()},
                    }

                # Now evaluate the 10 random partition seeds (size-matched to group_sizes [|Z|, |X|, |Y|])
                sub_results[filter_name][tag_name]["random_partitions"] = {}
                n_total_ch = x_norm.shape[1]
                pos_full = pos_ori_base
                st_full = st_current

                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    perm = rng.permutation(n_total_ch)
                    # Split exactly by group_sizes:
                    s0, s1, s2 = group_sizes[0], group_sizes[1], group_sizes[2]
                    rand_groups = [
                        perm[:s0].tolist(),
                        perm[s0 : s0 + s1].tolist(),
                        perm[s0 + s1 :].tolist(),
                    ]

                    all_trial_pccs = []
                    all_batch_pccs = []
                    latents_pt_list = []
                    latents_rand_list = []

                    with torch.no_grad():
                        for b_start in range(0, n_trials, BATCH_SIZE):
                            xb = torch.from_numpy(x_norm[b_start : b_start + BATCH_SIZE]).float().to(device)
                            b_curr = len(xb)
                            pb = torch.from_numpy(pos_full).float().unsqueeze(0).expand(b_curr, -1, -1).to(device)
                            sb = torch.from_numpy(st_full).long().unsqueeze(0).expand(b_curr, -1).to(device)

                            x_unf_full = bb_pt.tokenizer.unfold(xb, overlap_ratio=0.0)
                            x_tgt_full = bb_pt.tokenizer.norm_target(x_unf_full)
                            x_rec_full = torch.zeros_like(x_tgt_full)

                            h_pt_groups = []
                            h_rand_groups = []

                            for grp_idx in rand_groups:
                                idx_t = torch.tensor(grp_idx, dtype=torch.long, device=device)
                                x_grp = xb.index_select(dim=1, index=idx_t)
                                p_grp = pb.index_select(dim=1, index=idx_t)
                                s_grp = sb.index_select(dim=1, index=idx_t)

                                if seed == 42:
                                    rec_sub, h_pt_sub = reconstruct_and_encode_partition(
                                        bb_pt, x_grp, p_grp, s_grp, device
                                    )
                                    h_pt_groups.append(h_pt_sub)
                                    _, h_rand_sub = reconstruct_and_encode_partition(
                                        bb_rand, x_grp, p_grp, s_grp, device
                                    )
                                    h_rand_groups.append(h_rand_sub)
                                else:
                                    rec_sub = reconstruct_partition(bb_pt, x_grp, p_grp, s_grp)
                                x_rec_full.index_copy_(dim=1, index=idx_t, source=rec_sub)

                            trial_pccs = compute_per_trial_pcc(x_rec_full, x_tgt_full)
                            all_trial_pccs.extend(trial_pccs.tolist())
                            all_batch_pccs.append(float(np.mean(trial_pccs)))

                            if seed == 42:
                                h_pt_cat = torch.cat(h_pt_groups, dim=1)
                                latents_pt_list.append(
                                    h_pt_cat[:, :, 1:3, :].mean(dim=2).reshape(b_curr, -1).cpu().numpy()
                                )
                                h_rand_cat = torch.cat(h_rand_groups, dim=1)
                                latents_rand_list.append(
                                    h_rand_cat[:, :, 1:3, :].mean(dim=2).reshape(b_curr, -1).cpu().numpy()
                                )

                    # Only compute linear probe on seed 42 to match existing setup, or on all
                    fold_scores = {"pretrained_linear_probe": [], "control_a_linear_probe": [], "classical_bandpower": []}
                    if seed == 42:
                        emb_pt = np.concatenate(latents_pt_list, axis=0)
                        emb_rand = np.concatenate(latents_rand_list, axis=0)
                        for tr_idx, te_idx in skf.split(x_norm, y):
                            for arm_name, feat_mat in [
                                ("pretrained_linear_probe", emb_pt),
                                ("control_a_linear_probe", emb_rand),
                                ("classical_bandpower", bp_X),
                            ]:
                                m = eval_linear_probe_from_embeddings(feat_mat[tr_idx], y[tr_idx], feat_mat[te_idx], y[te_idx], seed=42)
                                fold_scores[arm_name].append(m["balanced_accuracy"])

                    sub_results[filter_name][tag_name]["random_partitions"][str(seed)] = {
                        "trial_pccs": all_trial_pccs,
                        "pcc_trial_weighted": float(np.mean(all_trial_pccs)),
                        "pcc_batch_weighted": float(np.mean(all_batch_pccs)),
                        "braille_5fold_bacc": {k: float(np.mean(v)) for k, v in fold_scores.items()} if seed == 42 else {},
                    }

                mono_p = sub_results[filter_name][tag_name]["monolithic"]["pcc_trial_weighted"]
                axis_p = sub_results[filter_name][tag_name]["axis_partitioned"]["pcc_trial_weighted"]
                rnd_p = sub_results[filter_name][tag_name]["random_partitions"]["42"]["pcc_trial_weighted"]
                print(f"  [{filter_name.upper()} | {tag_name.upper()}] Mono: {mono_p:.4f} -> Rand(s42): {rnd_p:.4f} -> Axis: {axis_p:.4f} | Diff(Axis-Rand): {axis_p - rnd_p:+.4f}")

        all_subject_data[sub] = sub_results
        checkpoint_path.write_text(
            json.dumps({**checkpoint_identity, "results": sub_results}, indent=2) + "\n"
        )
        print(f"  Saved subject checkpoint: {checkpoint_path}")

    # Cohort Analysis and Bootstrap CIs
    subjects = sorted(all_subject_data.keys())
    cohort_summary = {}

    for filter_name in ("raw", "softhfc"):
        cohort_summary[filter_name] = {}
        for tag_name in ("mag", "grad"):
            cohort_summary[filter_name][tag_name] = {}
            for mode in ("monolithic", "axis_partitioned", "radial_only_z", "tangential_only_xy"):
                pcc_arr = np.array([all_subject_data[s][filter_name][tag_name][mode]["pcc_trial_weighted"] for s in subjects])
                ci = subject_ci(pcc_arr)
                cohort_summary[filter_name][tag_name][mode] = {
                    "mean": ci.mean,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                }

            # Random partitions cohort summary across seeds
            rnd_summary = {}
            for seed in SEEDS:
                pcc_arr = np.array([all_subject_data[s][filter_name][tag_name]["random_partitions"][str(seed)]["pcc_trial_weighted"] for s in subjects])
                ci = subject_ci(pcc_arr)
                rnd_summary[str(seed)] = {
                    "mean": ci.mean,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                }
            cohort_summary[filter_name][tag_name]["random_partitions"] = rnd_summary

    # Hypothesis tests and interactions
    hypothesis_tests = {}
    for filter_name in ("raw", "softhfc"):
        hypothesis_tests[filter_name] = {}
        for tag_name in ("mag", "grad"):
            axis_arr = np.array([all_subject_data[s][filter_name][tag_name]["axis_partitioned"]["pcc_trial_weighted"] for s in subjects])
            mono_arr = np.array([all_subject_data[s][filter_name][tag_name]["monolithic"]["pcc_trial_weighted"] for s in subjects])
            rnd42_arr = np.array([all_subject_data[s][filter_name][tag_name]["random_partitions"]["42"]["pcc_trial_weighted"] for s in subjects])

            # Axis vs Random (Seed 42)
            diff_axis_rnd = axis_arr - rnd42_arr
            ci_axis_rnd = subject_ci(diff_axis_rnd)
            p_axis_rnd = compute_paired_permutation_p_value(diff_axis_rnd)

            # Random (Seed 42) vs Mono
            diff_rnd_mono = rnd42_arr - mono_arr
            ci_rnd_mono = subject_ci(diff_rnd_mono)
            p_rnd_mono = compute_paired_permutation_p_value(diff_rnd_mono)

            # Axis vs Mono
            diff_axis_mono = axis_arr - mono_arr
            ci_axis_mono = subject_ci(diff_axis_mono)
            p_axis_mono = compute_paired_permutation_p_value(diff_axis_mono)

            # Across all 10 seeds: distribution of (Axis - Random)
            seed_diffs_mean = []
            for seed in SEEDS:
                r_arr = np.array([all_subject_data[s][filter_name][tag_name]["random_partitions"][str(seed)]["pcc_trial_weighted"] for s in subjects])
                seed_diffs_mean.append(float(np.mean(axis_arr - r_arr)))

            hypothesis_tests[filter_name][tag_name] = {
                "axis_vs_random_s42": {
                    "delta": ci_axis_rnd.mean,
                    "ci_low": ci_axis_rnd.ci_low,
                    "ci_high": ci_axis_rnd.ci_high,
                    "p_value": p_axis_rnd,
                },
                "random_vs_mono": {
                    "delta": ci_rnd_mono.mean,
                    "ci_low": ci_rnd_mono.ci_low,
                    "ci_high": ci_rnd_mono.ci_high,
                    "p_value": p_rnd_mono,
                },
                "axis_vs_mono": {
                    "delta": ci_axis_mono.mean,
                    "ci_low": ci_axis_mono.ci_low,
                    "ci_high": ci_axis_mono.ci_high,
                    "p_value": p_axis_mono,
                },
                "axis_minus_random_10seeds_distribution": {
                    "mean_across_seeds": float(np.mean(seed_diffs_mean)),
                    "std_across_seeds": float(np.std(seed_diffs_mean)),
                    "min_across_seeds": float(np.min(seed_diffs_mean)),
                    "max_across_seeds": float(np.max(seed_diffs_mean)),
                    "all_seed_means": seed_diffs_mean,
                },
            }

    # Tag Effect Tests: GRAD vs MAG for Monolithic, Random, and Axis
    tag_effects = {}
    for filter_name in ("raw", "softhfc"):
        tag_effects[filter_name] = {}
        for mode in ("monolithic", "axis_partitioned"):
            grad_arr = np.array([all_subject_data[s][filter_name]["grad"][mode]["pcc_trial_weighted"] for s in subjects])
            mag_arr = np.array([all_subject_data[s][filter_name]["mag"][mode]["pcc_trial_weighted"] for s in subjects])
            diff = grad_arr - mag_arr
            ci = subject_ci(diff)
            pval = compute_paired_permutation_p_value(diff)
            tag_effects[filter_name][mode] = {
                "delta_grad_minus_mag": ci.mean,
                "ci_low": ci.ci_low,
                "ci_high": ci.ci_high,
                "p_value": pval,
            }

    output_payload = {
        "dataset": "nottingham_opm_triaxial_zenodo_11126593_full84trials",
        "description": "Tag (MAG vs GRAD) x Filter (Raw vs Soft-HFC) x Partition (Mono, Random 10 seeds, Axis) Factorial",
        "n_subjects": len(subjects),
        "trials_per_subject": 84,
        "cohort_summary": cohort_summary,
        "hypothesis_tests": hypothesis_tests,
        "tag_effects": tag_effects,
        "per_subject": all_subject_data,
    }

    output_payload["run_manifest"] = str(manifest_out)
    output_payload["event_sample_offset"] = -1
    output_payload["event_onset_validation"] = "passed"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(output_payload, indent=2) + "\n")
    manifest["status"] = "complete"
    manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["result_sha256"] = sha256_file(out_file)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\n=======================================================")
    print(f"Saved complete factorial and seed audit to {out_file}")
    print(f"=======================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=[f"sub-{i}" for i in range(101, 111)],
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 101, 102, 103, 104, 105, 106, 107, 108, 109],
    )
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    run_benchmark(
        data_dir=args.data_dir,
        out_file=args.out,
        manifest_out=args.manifest_out,
        subjects_requested=args.subjects,
        seeds=args.seeds,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()

