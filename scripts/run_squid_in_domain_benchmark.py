#!/usr/bin/env python3
"""In-domain SQUID benchmark on OpenNeuro ds000117 (Elekta Neuromag-306).

Evaluates:
  1. Zero-shot BrainTokenizer reconstruction PCC across sensor configurations:
     - Full 306 SQUID channels (102 MAG + 204 GRAD)
     - 102 Magnetometers only
     - 204 Gradiometers only
     - Inverse control: Magnetometers remapped to GRAD (testing sensor-type embedding bias)
  2. Evoked Visual Detection (Pre-stimulus baseline vs. post-stimulus active response):
     - Pretrained Linear Probe vs Control A (Random Init) vs Control B (Tokenizer Only)
  3. Face vs. Scrambled Classification:
     - Pretrained Linear Probe vs Control A vs Control B

Saves results to results/summary_ds000117_squid_baseline.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from opm_bridge.eval.metrics import (
    compute_paired_permutation_p_value,
    subject_bootstrap_ci,
)
from opm_bridge.models.wrapper import load_brainomni_backbone
from opm_bridge.preprocessing.sensor_mapping import sensortype_wise_normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_nottingham_reviewer_controls import (  # noqa: E402
    band_power_ratios,
    per_trial_amp_ratio,
    per_trial_nmse,
)
from run_nottingham_tag_partition_factorial import (  # noqa: E402
    compute_per_trial_pcc,
)

ERP_START_SAMPLE = 64
ERP_END_SAMPLE = 192
ERP_START_TOKEN = 1
ERP_END_TOKEN = 3


def get_default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_pcc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    af = a.reshape(a.shape[0], -1)
    bf = b.reshape(b.shape[0], -1)
    am = af - af.mean(dim=1, keepdim=True)
    bm = bf - bf.mean(dim=1, keepdim=True)
    cov = (am * bm).sum(dim=1)
    den = torch.sqrt((am**2).sum(dim=1) * (bm**2).sum(dim=1) + 1e-8)
    return (cov / den).mean()


@torch.no_grad()
def evaluate_reconstruction_pcc(
    tokenizer: torch.nn.Module,
    x: torch.Tensor,
    pos_ori: torch.Tensor,
    sensor_type: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> float:
    """Run forward reconstruction pass through BrainTokenizer and compute Pearson r."""
    tokenizer.eval()
    tokenizer.to(device)
    pccs: List[float] = []

    pos_dev = pos_ori.unsqueeze(0).to(device)
    st_dev = sensor_type.unsqueeze(0).to(device)

    for i in range(0, len(x), batch_size):
        if (i // batch_size) % 10 == 0:
            print(f"  Processed {i}/{len(x)} epochs...", flush=True)
        xb = x[i : i + batch_size].to(device)
        b = len(xb)
        pos_b = pos_dev.expand(b, -1, -1)
        st_b = st_dev.expand(b, -1)

        x_unf = tokenizer.unfold(xb, overlap_ratio=0.0)
        se = tokenizer.sensor_embed(pos_b, st_b)
        feat = tokenizer.encoder(x_unf, se)
        q_feat, _, _ = tokenizer.quantizer(feat)
        x_rec = tokenizer.decoder(q_feat, se).float()
        pcc = float(get_pcc(tokenizer.norm_target(x_unf), x_rec).cpu().item())
        pccs.append(pcc)

    return float(np.mean(pccs))


@torch.no_grad()
def extract_representations(
    backbone: torch.nn.Module,
    x: torch.Tensor,
    pos_ori: torch.Tensor,
    sensor_type: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    pool_erp_tokens: bool = True,
) -> np.ndarray:
    """Extract representations through full forward pass."""
    backbone.eval()
    backbone.to(device)
    feats: List[np.ndarray] = []

    pos_dev = pos_ori.unsqueeze(0).to(device)
    st_dev = sensor_type.unsqueeze(0).to(device)

    for i in range(0, len(x), batch_size):
        if (i // batch_size) % 10 == 0:
            print(f"  Processed {i}/{len(x)} epochs...", flush=True)
        xb = x[i : i + batch_size].to(device)
        b = len(xb)
        pb = pos_dev.expand(b, -1, -1)
        sb = st_dev.expand(b, -1)

        x_unf = backbone.tokenizer.unfold(xb, overlap_ratio=0.0)
        b_u, c_u, n_u, l_u = x_unf.shape
        x_sea = backbone.tokenizer.encoder.seanet_encoder(
            rearrange(x_unf, "B C N L -> (B C N) 1 L")
        )
        x_sea = rearrange(x_sea, "(B C N) D T -> B C (N T) D", B=b_u, C=c_u, N=n_u)

        w = x_sea.shape[2]
        se = backbone.tokenizer.sensor_embed(pb, sb)
        se_rep = rearrange(se.unsqueeze(2).repeat(1, 1, w, 1), "B C W D -> (B W) C D")
        x_bw = rearrange(x_sea, "B C W D -> (B W) C D")
        neuros = (
            backbone.tokenizer.encoder.neuros.type_as(x_bw)
            .unsqueeze(0)
            .repeat(x_bw.shape[0], 1, 1)
        )
        feat = backbone.tokenizer.encoder.backwardsolution(
            neuros, backbone.tokenizer.encoder.k_proj(x_bw + se_rep), x_bw
        )
        feat = rearrange(feat, "(B N T) C D -> B C N T D", B=b, N=1)
        feat, _, _ = backbone.tokenizer.quantizer(feat)
        feat = rearrange(feat, "B C N T D -> B C (N T) D")

        neuro_add = (
            backbone.tokenizer.encoder.neuros.type_as(feat)
            .detach()
            .view(1, feat.shape[1], 1, -1)
        )
        h = backbone.projection(feat + neuro_add)
        for blk in backbone.blocks[:-1]:
            h = blk(h)
        h = F.normalize(h, p=2.0, dim=-1, eps=1e-6)  # (B, C_latent=16, W=8, D=256)

        if pool_erp_tokens and h.shape[2] >= ERP_END_TOKEN:
            h_active = h[:, :, ERP_START_TOKEN:ERP_END_TOKEN, :].mean(dim=2)
            pooled = h_active.reshape(b, -1)
        else:
            pooled = h.mean(dim=2).reshape(b, -1)
        feats.append(pooled.cpu().numpy())
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return np.concatenate(feats, axis=0)


@torch.no_grad()
def evaluate_reconstruction_extended(
    tokenizer: torch.nn.Module,
    x: torch.Tensor,
    pos_ori: torch.Tensor,
    sensor_type: torch.Tensor,
    device: torch.device,
    batch_size: int = 16,
) -> Dict:
    """Compute historical batch-level PCC plus per-trial PCC/NMSE/amplitude/band-power ratios."""
    tokenizer.eval()
    tokenizer.to(device)
    batch_pccs: List[float] = []
    trial_pccs: List[float] = []
    trial_nmses: List[float] = []
    trial_amps: List[float] = []
    rec_chunks: List[torch.Tensor] = []
    tgt_chunks: List[torch.Tensor] = []

    pos_dev = pos_ori.unsqueeze(0).to(device)
    st_dev = sensor_type.unsqueeze(0).to(device)

    for i in range(0, len(x), batch_size):
        if (i // batch_size) % 10 == 0:
            print(f"  Processed {i}/{len(x)} epochs...", flush=True)
        xb = x[i : i + batch_size].to(device)
        b = len(xb)
        pos_b = pos_dev.expand(b, -1, -1)
        st_b = st_dev.expand(b, -1)

        x_unf = tokenizer.unfold(xb, overlap_ratio=0.0)
        x_tgt = tokenizer.norm_target(x_unf)
        se = tokenizer.sensor_embed(pos_b, st_b)
        feat = tokenizer.encoder(x_unf, se)
        q_feat, _, _ = tokenizer.quantizer(feat)
        x_rec = tokenizer.decoder(q_feat, se).float()

        batch_pccs.append(float(get_pcc(x_tgt, x_rec).cpu().item()))
        trial_pccs.extend(compute_per_trial_pcc(x_rec, x_tgt).tolist())
        trial_nmses.extend(per_trial_nmse(x_rec, x_tgt).tolist())
        trial_amps.extend(per_trial_amp_ratio(x_rec, x_tgt).tolist())
        rec_chunks.append(x_rec.cpu())
        tgt_chunks.append(x_tgt.cpu())

    rec_all = torch.cat(rec_chunks, dim=0)
    tgt_all = torch.cat(tgt_chunks, dim=0)
    tp = np.asarray(trial_pccs, dtype=np.float64)
    tn = np.asarray(trial_nmses, dtype=np.float64)
    ta = np.asarray(trial_amps, dtype=np.float64)
    ci_p = subject_bootstrap_ci(tp, n_resamples=10_000, rng_seed=42)
    ci_n = subject_bootstrap_ci(tn, n_resamples=10_000, rng_seed=42)
    ci_a = subject_bootstrap_ci(ta, n_resamples=10_000, rng_seed=42)
    return {
        "batch_weighted_pcc": float(np.mean(batch_pccs)),
        "pcc_trial_weighted": {"mean": ci_p.mean, "ci_low": ci_p.ci_low, "ci_high": ci_p.ci_high, "std": float(tp.std())},
        "nmse_trial_weighted": {"mean": ci_n.mean, "ci_low": ci_n.ci_low, "ci_high": ci_n.ci_high, "std": float(tn.std())},
        "amp_ratio_trial_weighted": {"mean": ci_a.mean, "ci_low": ci_a.ci_low, "ci_high": ci_a.ci_high, "std": float(ta.std())},
        "band_power_ratios_rec_over_target": band_power_ratios(rec_all, tgt_all),
        "n_trials": int(len(trial_pccs)),
        "trial_pccs": trial_pccs,
    }


def run_squid_benchmark(cache_path: Path, out_path: Path, recon_only: bool = False) -> None:
    device = get_default_device()
    print(f"Loading SQUID dataset from {cache_path}...")
    d = torch.load(cache_path, map_location="cpu", weights_only=False)

    x = d["x"]  # (N, 306, 512)
    pos_ori = d["pos_ori"]  # (306, 6)
    sensor_type = d["sensor_type"]  # (306,)
    is_face = d["is_face"].numpy()  # (N,)

    n_trials, n_channels, n_times = x.shape
    print(f"Loaded {n_trials} trials, {n_channels} channels, {n_times} timepoints. Device: {device}")

    # Identify channel groups:
    mag_mask = (sensor_type == 1)
    grad_mask = (sensor_type == 2)
    print(f"Channels: {int(mag_mask.sum())} Magnetometers, {int(grad_mask.sum())} Gradiometers")

    # Load BrainOmni models
    print("Loading Pretrained BrainOmni tiny...")
    pretrained_bb = load_brainomni_backbone(size="tiny", load_pretrained_backbone=True, load_pretrained_tokenizer=True)
    pretrained_bb.to(device)

    # Random-init controls are drawn across explicit seeds. The historical ledger used a
    # single unseeded draw, so its control-arm values are one sample from this
    # distribution; every control statistic below is reported per seed and summarized.
    control_seeds = [11, 21, 31, 41, 51, 61, 71, 81, 91, 101]

    results: Dict[str, dict] = {}

    # =========================================================================
    # Part 1: Zero-Shot Reconstruction PCC + Extended Diagnostics (NMSE, Amp, Bands)
    # =========================================================================
    print("\n--- Part 1: Zero-Shot Reconstruction PCC & Extended Diagnostics ---")
    pcc_results = {}
    recon_extended = {}

    # 1. Full 306 SQUID channels
    print("Evaluating Full 306 SQUID channels...")
    ext_full = evaluate_reconstruction_extended(
        pretrained_bb.tokenizer, x, pos_ori, sensor_type, device
    )
    pcc_full = ext_full["batch_weighted_pcc"]
    print(f"  Full 306 ch PCC: {pcc_full:.4f} | NMSE: {ext_full['nmse_trial_weighted']['mean']:.4f} | Amp: {ext_full['amp_ratio_trial_weighted']['mean']:.4f}")
    pcc_results["full_306ch"] = pcc_full
    recon_extended["full_306ch"] = ext_full

    # 2. 102 Magnetometers only
    print("Evaluating 102 Magnetometers only...")
    x_mag = x[:, mag_mask]
    pos_mag = pos_ori[mag_mask]
    st_mag = sensor_type[mag_mask]
    x_mag_norm = torch.stack([torch.from_numpy(sensortype_wise_normalize(x_mag[i].numpy(), st_mag.numpy())) for i in range(len(x_mag))])
    ext_mag = evaluate_reconstruction_extended(
        pretrained_bb.tokenizer, x_mag_norm, pos_mag, st_mag, device
    )
    pcc_mag = ext_mag["batch_weighted_pcc"]
    print(f"  102 Mag only PCC: {pcc_mag:.4f} | NMSE: {ext_mag['nmse_trial_weighted']['mean']:.4f} | Amp: {ext_mag['amp_ratio_trial_weighted']['mean']:.4f}")
    pcc_results["mag_102ch"] = pcc_mag
    recon_extended["mag_102ch"] = ext_mag

    # 3. 204 Gradiometers only
    print("Evaluating 204 Gradiometers only...")
    x_grad = x[:, grad_mask]
    pos_grad = pos_ori[grad_mask]
    st_grad = sensor_type[grad_mask]
    x_grad_norm = torch.stack([torch.from_numpy(sensortype_wise_normalize(x_grad[i].numpy(), st_grad.numpy())) for i in range(len(x_grad))])
    ext_grad = evaluate_reconstruction_extended(
        pretrained_bb.tokenizer, x_grad_norm, pos_grad, st_grad, device
    )
    pcc_grad = ext_grad["batch_weighted_pcc"]
    print(f"  204 Grad only PCC: {pcc_grad:.4f} | NMSE: {ext_grad['nmse_trial_weighted']['mean']:.4f} | Amp: {ext_grad['amp_ratio_trial_weighted']['mean']:.4f}")
    pcc_results["grad_204ch"] = pcc_grad
    recon_extended["grad_204ch"] = ext_grad

    # 4. Inverse control: Remap Magnetometers to GRAD (sensor_type = 2)
    print("Evaluating Inverse Control: SQUID Magnetometers remapped to GRAD...")
    st_mag_as_grad = torch.full_like(st_mag, 2)
    ext_mag_as_grad = evaluate_reconstruction_extended(
        pretrained_bb.tokenizer, x_mag_norm, pos_mag, st_mag_as_grad, device
    )
    pcc_mag_as_grad = ext_mag_as_grad["batch_weighted_pcc"]
    print(f"  102 Mag as GRAD PCC: {pcc_mag_as_grad:.4f} | NMSE: {ext_mag_as_grad['nmse_trial_weighted']['mean']:.4f} | Amp: {ext_mag_as_grad['amp_ratio_trial_weighted']['mean']:.4f}")
    pcc_results["mag_as_grad"] = pcc_mag_as_grad
    pcc_results["delta_mag_remapped_to_grad"] = pcc_mag_as_grad - pcc_mag
    recon_extended["mag_as_grad"] = ext_mag_as_grad

    # Paired per-trial contrast (within-subject n_trials, not independent subjects).
    tp_diff = np.asarray(ext_mag_as_grad["trial_pccs"]) - np.asarray(ext_mag["trial_pccs"])
    ci_diff = subject_bootstrap_ci(tp_diff, n_resamples=10_000, rng_seed=42)
    recon_extended["paired_trial_contrast_mag_as_grad_minus_mag"] = {
        "note": "Within-participant across-trial summary for sub-01 run-01 only (trials are not independent participants).",
        "delta_pcc": ci_diff.mean,
        "trial_bootstrap_ci_low": ci_diff.ci_low,
        "trial_bootstrap_ci_high": ci_diff.ci_high,
        "n_trials_positive": int(np.sum(tp_diff > 0)),
        "n_trials": int(len(tp_diff)),
    }

    # Drop raw trial_pccs lists from top-level summary for compactness while keeping summary stats.
    for k in ("full_306ch", "mag_102ch", "grad_204ch", "mag_as_grad"):
        recon_extended[k].pop("trial_pccs", None)

    results["reconstruction_pcc"] = pcc_results
    results["reconstruction_extended"] = recon_extended

    if recon_only:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nReconstruction-only SQUID diagnostics saved to {out_path}")
        return

    # =========================================================================
    # Part 2: Evoked Visual Detection (Baseline vs. Post-stimulus)
    # =========================================================================
    print("\n--- Part 2: Evoked Visual Detection on SQUID ---")
    x_np = x.numpy()
    baseline_slices = x_np[:, :, :51]  # 51 samples = 200 ms
    evoked_slices = x_np[:, :, ERP_START_SAMPLE:ERP_END_SAMPLE]  # 128 samples = 500 ms

    tiled_baseline = np.tile(baseline_slices, (1, 1, int(np.ceil(128 / baseline_slices.shape[-1]))))[:, :, :128]

    container_base = np.zeros_like(x_np)
    container_base[:, :, ERP_START_SAMPLE:ERP_END_SAMPLE] = tiled_baseline

    container_evoked = np.zeros_like(x_np)
    container_evoked[:, :, ERP_START_SAMPLE:ERP_END_SAMPLE] = evoked_slices

    x_det = np.concatenate([container_base, container_evoked], axis=0)
    y_det = np.concatenate([np.zeros(n_trials, dtype=int), np.ones(n_trials, dtype=int)], axis=0)
    det_tensor = torch.from_numpy(x_det).float()

    print(f"Detection dataset: {len(x_det)} epochs (50% baseline, 50% evoked). Extracting features...")
    feats_pre = extract_representations(pretrained_bb, det_tensor, pos_ori, sensor_type, device)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def evaluate_probe(feats: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        accs, aucs = [], []
        for train_idx, test_idx in cv.split(feats, y):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(feats[train_idx])
            X_te = scaler.transform(feats[test_idx])
            clf = LogisticRegression(C=0.01, max_iter=500, random_state=42)
            clf.fit(X_tr, y[train_idx])
            probs = clf.predict_proba(X_te)[:, 1]
            preds = (probs >= 0.5).astype(int)
            accs.append(float(np.mean(preds == y[test_idx])))
            aucs.append(float(roc_auc_score(y[test_idx], probs)))
        return float(np.mean(accs)), float(np.mean(aucs))

    acc_pre, auc_pre = evaluate_probe(feats_pre, y_det)
    print(f"  Pretrained: Acc = {acc_pre*100:.2f}%, AUC = {auc_pre:.4f}")

    print("\n--- Part 3: Face vs. Scrambled Classification on SQUID (pretrained) ---")
    feats_pre_stim = extract_representations(pretrained_bb, x, pos_ori, sensor_type, device)
    face_pre_acc, face_pre_auc = evaluate_probe(feats_pre_stim, is_face)
    print(f"  Pretrained: Acc = {face_pre_acc*100:.2f}%, AUC = {face_pre_auc:.4f}")

    # Multi-seed random-init controls for Parts 2 and 3.
    ctrl_runs: Dict[str, Dict[str, list]] = {
        arm: {"det_acc": [], "det_auc": [], "face_acc": [], "face_auc": []}
        for arm in ("control_a", "control_b")
    }
    for seed in control_seeds:
        for arm, load_tok in (("control_a", False), ("control_b", True)):
            torch.manual_seed(seed)
            np.random.seed(seed)
            bb = load_brainomni_backbone(
                size="tiny", load_pretrained_backbone=False, load_pretrained_tokenizer=load_tok
            ).to(device)
            f_det = extract_representations(bb, det_tensor, pos_ori, sensor_type, device)
            f_face = extract_representations(bb, x, pos_ori, sensor_type, device)
            a_det, u_det = evaluate_probe(f_det, y_det)
            a_face, u_face = evaluate_probe(f_face, is_face)
            ctrl_runs[arm]["det_acc"].append(a_det)
            ctrl_runs[arm]["det_auc"].append(u_det)
            ctrl_runs[arm]["face_acc"].append(a_face)
            ctrl_runs[arm]["face_auc"].append(u_face)
            print(
                f"  [seed {seed}] {arm}: detection {a_det*100:.2f}% (AUC {u_det:.4f}) | "
                f"face {a_face*100:.2f}% (AUC {u_face:.4f})"
            )
            del bb
            if device.type == "mps":
                torch.mps.empty_cache()

    def summarize(vals: list) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max()),
            "per_seed": vals,
        }

    results["control_seeds"] = control_seeds
    results["visual_detection"] = {
        "pretrained": {"accuracy": acc_pre, "auc": auc_pre},
        "control_a": {"accuracy": summarize(ctrl_runs["control_a"]["det_acc"]),
                      "auc": summarize(ctrl_runs["control_a"]["det_auc"])},
        "control_b": {"accuracy": summarize(ctrl_runs["control_b"]["det_acc"]),
                      "auc": summarize(ctrl_runs["control_b"]["det_auc"])},
        "delta_vs_ctrl_a_mean": acc_pre - float(np.mean(ctrl_runs["control_a"]["det_acc"])),
        "delta_vs_ctrl_a_min": acc_pre - float(np.max(ctrl_runs["control_a"]["det_acc"])),
        "delta_vs_ctrl_a_max": acc_pre - float(np.min(ctrl_runs["control_a"]["det_acc"])),
    }
    results["face_decoding"] = {
        "pretrained": {"accuracy": face_pre_acc, "auc": face_pre_auc},
        "control_a": {"accuracy": summarize(ctrl_runs["control_a"]["face_acc"]),
                      "auc": summarize(ctrl_runs["control_a"]["face_auc"])},
        "control_b": {"accuracy": summarize(ctrl_runs["control_b"]["face_acc"]),
                      "auc": summarize(ctrl_runs["control_b"]["face_auc"])},
        "delta_vs_ctrl_a_mean": face_pre_acc - float(np.mean(ctrl_runs["control_a"]["face_acc"])),
        "delta_vs_ctrl_a_min": face_pre_acc - float(np.max(ctrl_runs["control_a"]["face_acc"])),
        "delta_vs_ctrl_a_max": face_pre_acc - float(np.min(ctrl_runs["control_a"]["face_acc"])),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll in-domain SQUID results saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SQUID in-domain benchmark")
    parser.add_argument("--cache", type=str, default="data/cache/ds000117/sub-01/sub-01_ses-meg_run-01_256hz.pt")
    parser.add_argument("--out", type=str, default="results/summary_ds000117_squid_baseline.json")
    parser.add_argument("--recon-only", action="store_true", help="Run only Part 1 reconstruction + extended diagnostics")
    args = parser.parse_args()
    run_squid_benchmark(Path(args.cache), Path(args.out), recon_only=args.recon_only)
