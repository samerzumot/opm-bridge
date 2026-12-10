# Supplementary Material: Cross-Hardware Generalization of Electrophysiological Foundation Models: An Empirical Evaluation on Optically Pumped Magnetometers

**Format:** *Supplementary Material to Extended Technical Report*  
**Authors:** Samer Zumot, Marzieh Zare  
**Correspondence:** `srzumot@gmail.com`  
**Repository:** `https://github.com/samerzumot/opm-bridge`

---

## Section S1: Mathematical Foundations of Soft-HFC

### S1.1 Ambient Interference Physics and Hard HFC Limitations
External magnetic interference in non-cryogenic shielded rooms often manifests as a uniform, homogeneous spatial field:
$$\mathbf{B}_{\text{ext}} = [B_x, B_y, B_z]^T \in \mathbb{R}^3$$

For an array of $C$ sensors with sensitive unit orientations $\mathbf{u}_c = [u_{c,x}, u_{c,y}, u_{c,z}]^T$, the measurement at channel $c$ induced by this homogeneous field is:
$$m_c = \mathbf{u}_c^T \mathbf{B}_{\text{ext}}$$
In matrix notation, the collective external interference measured across the array is:
$$\mathbf{m}_{\text{ext}} = \mathbf{Q} \mathbf{B}_{\text{ext}}$$
where $\mathbf{Q} \in \mathbb{R}^{C \times 3}$ is the matrix whose $c$-th row is $\mathbf{u}_c^T$.

Conventional Homogeneous Field Correction (Hard HFC; Tierney et al., 2021) constructs an orthogonal projection operator onto the nullspace of $\mathbf{Q}^T$:
$$\mathbf{P}_{\text{hard}} = \mathbf{I}_C - \mathbf{Q} (\mathbf{Q}^T \mathbf{Q})^{-1} \mathbf{Q}^T$$
Because $\mathbf{Q}$ has rank 3 (assuming non-coplanar sensor orientations), the projection operator $\mathbf{P}_{\text{hard}}$ strictly reduces the rank of the data covariance matrix:
$$\text{rank}(\mathbf{P}_{\text{hard}}) = C - 3$$
This rank deficiency creates singular covariance matrices in downstream estimators, requiring pseudo-inversion or explicit subspace truncation in linear probes and spatial filter designs.

### S1.2 Soft Homogeneous Field Correction (Soft-HFC)
To maintain numerical stability and preserve full rank, we implement Soft-HFC parameterized by a continuous shrinkage coefficient $\alpha \in [0, 1)$:
$$\mathbf{P}_{\text{soft}}(\alpha) = \mathbf{I}_C - \alpha \mathbf{Q}_R \mathbf{Q}_R^T$$
where $\mathbf{Q}_R \in \mathbb{R}^{C \times r}$ spans the orientation subspace, with $r = \mathrm{rank}(\mathbf{Q})$ and $\mathbf{Q}_R^T \mathbf{Q}_R = \mathbf{I}_r$, computed with a rank-aware SVD. On full-rank orientation matrices the earlier thin-QR implementation spans the identical subspace; a representative replay found bitwise-identical projectors, and the complete corrected-pipeline rerun of Section S7 reproduced every FACE-DEC and SQUID reconstruction value to within $2 \times 10^{-6}$ PCC.

**Properties of $\mathbf{P}_{\text{soft}}(\alpha)$:**
1. **Full Rank Preservation:** The eigenvalues of $\mathbf{P}_{\text{soft}}(\alpha)$ are:
   $$\lambda_i = \begin{cases} 1 - \alpha, & \text{for } r \text{ eigenvectors spanning } \text{col}(\mathbf{Q}) \\ 1, & \text{for } C - r \text{ eigenvectors in } \text{null}(\mathbf{Q}^T) \end{cases}$$
   For any $\alpha < 1.0$, all eigenvalues are strictly positive ($\lambda_i > 0$), guaranteeing:
   $$\text{rank}(\mathbf{P}_{\text{soft}}(\alpha)) = C$$
2. **Predictable Field Attenuation:** Setting $\alpha = 0.25$ attenuates signals in the uniform field subspace by a factor of $(1 - \alpha) = 0.75$ in amplitude (a 25% shrinkage), corresponding to a fractional power reduction of:
   $$1 - (1 - \alpha)^2 = 1 - 0.75^2 = 43.75\%$$
3. **Orthogonal Distortion-Free Subspace:** Neural magnetic fields orthogonal to the homogeneous subspace $\text{col}(\mathbf{Q})$ satisfy $\mathbf{Q}_R^T \mathbf{s}_{\text{neural}} = \mathbf{0}$, yielding:
   $$\mathbf{P}_{\text{soft}}(\alpha) \mathbf{s}_{\text{neural}} = \mathbf{s}_{\text{neural}}$$
   leaving only components in that orthogonal subspace unperturbed. Any neural signal component that happens to project onto $\text{col}(\mathbf{Q})$ experiences the same 25% amplitude shrinkage.

---

## Section S2: Upstream Foundation Model Pre-Training Corpus Audit

BrainOmni (OpenTSLab, 2025) was trained on approximately 2,653 hours of electrophysiological data across 22 datasets (1,997 h EEG, 656 h MEG). The upstream paper (arXiv:2505.18185v3) publishes only these aggregate totals; per-dataset hours are not reported, so Table S1 lists composition without durations. Dataset names, channel counts, and system attributions are taken verbatim from the upstream Appendix H dataset descriptions.

**Table S1:** Upstream pre-training dataset composition for BrainOmni (Appendix H of arXiv:2505.18185v3).

| Dataset Name | Modality | Channels (as stated upstream) | Sensor System (as stated upstream) | Sensor Type Designation |
| :--- | :--- | :--- | :--- | :--- |
| **CC700** (Cam-CAN subset) | MEG | 306 | Elekta-Neuromag | `MAG=1, GRAD=2` |
| **OMEGA** | MEG | -- | CTF whole-head (VSM MedTech) | `GRAD=2` |
| **THINGS-MEG** | MEG | 275 | CTF 275 | `GRAD=2` |
| **MEG-MASC** | MEG | 208 | KIT (axial gradiometer) | `GRAD=2` |
| **MEG-Narrative** | MEG | 275 | CTF (axial gradiometer) | `GRAD=2` |
| **AversiveMEG** | MEG | 275 | CTF Omega | `GRAD=2` |
| **MIND** | MEG | 306 | Elekta-Neuromag | `MAG=1, GRAD=2` |
| **SMN4Lang** | MEG | 318 | Elekta-Neuromag | `MAG=1, GRAD=2` |
| **ASWR-MEG** | MEG | 160 | Elekta-Neuromag (as attributed upstream) | `MAG=1, GRAD=2` |
| **ImageLine** | MEG | 306 | Elekta-Neuromag | `MAG=1, GRAD=2` |
| **NeuroMorph** | MEG | 208 | KIT / Yokogawa | `GRAD=2` |
| **Kymata-SOTO** | MEG + EEG | 306 MEG, 64 EEG | Elekta-Neuromag | `MAG=1, GRAD=2, EEG=0` |
| **Go-Nogo** | EEG | 32 | Neuroscan 5083 | `EEG=0` |
| **MusicEEG** | EEG | 19 | BrainProducts BrainAmp | `EEG=0` |
| **HFO** | EEG | 23 | Micromed | `EEG=0` |
| **SRM** | EEG | 64 | BioSemi ActiveTwo | `EEG=0` |
| **RestCog** | EEG | 64 | Brain Products GmbH | `EEG=0` |
| **HBN EO/EC** | EEG | 129 | EGI | `EEG=0` |
| **Features-EEG** | EEG | 128 | BrainVision ActiChamp | `EEG=0` |
| **PEARL-Neuro** | EEG | 128 | Brain Products GmbH | `EEG=0` |
| **HBN-EEG** | EEG | 128 | Magstim-EGI | `EEG=0` |
| **Awakening** | EEG | 65 | Brain Products GmbH | `EEG=0` |
| *Total Pre-Training* | *MEG + EEG* | -- | *All MEG cryogenic SQUID; 0 hours OPM-MEG* | *--* |

**Key Pre-Training Insights:**
1. Every MEG pre-training recording is gradiometer-dominated at the channel level: the CTF and KIT corpora contain no magnetometers, and Elekta Neuromag arrays carry 204 planar gradiometers to 102 magnetometers (2:1). Hour-weighted sensor-type ratios cannot be computed because per-dataset hours are not published.
2. Zero hours of on-scalp optically pumped magnetometer (OPM) data were present during upstream training.
3. The evaluation datasets of this paper (`ds005107`, Zenodo 11126593, `ds000117`) do not appear in the upstream pre-training list.

---

## Section S3: Extended Cross-Subject Transfer Trajectories

To assess downstream linear probing data-efficiency under low-to-medium sample budgets, models were evaluated across $B \in \{1, 2, 4, 10, 20\}$ subjects on OpenNeuro `ds005107` (256 to 5,120 single trials).

**Table S2:** Cross-subject balanced accuracy (%) with 95% bootstrap confidence intervals on `ds005107`, seeds 42 and 3407. Every value is read from `results/summary_aligned21_*.json`. Cells marked "not run" have no saved result for that arm; they are not estimates.

| Stimulus Attribute | Subject Budget ($B$) | Pretrained Linear Probe | Control A (Random Init) | Control B (Tokenizer Only) | CompactMEGNet | Classical Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Face Age** | 1 (256 trials) | 49.50% [48.55, 50.49] | 50.41% [49.40, 51.38] | 49.04% [48.47, 49.59] | 49.25% [48.18, 50.41] | 49.13% [48.07, 50.12] |
|  | 2 (512 trials) | 49.19% [48.46, 50.01] | 50.40% [49.59, 51.24] | 49.51% [48.52, 50.45] | 50.80% [49.97, 51.74] | 50.01% [49.15, 50.78] |
|  | 4 (1,024 trials) | 48.94% [48.10, 49.86] | 50.86% [49.83, 51.83] | 50.08% [49.40, 50.82] | 50.70% [49.92, 51.55] | 50.63% [49.68, 51.56] |
|  | 10 (2,560 trials) | 50.08% [49.02, 51.06] | 50.27% [49.11, 51.42] | 49.72% [48.54, 50.92] | 50.73% [49.81, 51.60] | 50.10% [49.12, 51.08] |
|  | 20 (5,120 trials) | 49.57% [48.44, 50.73] | 50.68% [49.28, 52.06] | 50.01% [48.55, 51.45] | 51.85% [50.33, 53.34] | 50.56% [49.28, 51.79] |
| **Face Sex** | 1 (256 trials) | 49.15% [48.11, 50.11] | 49.82% [48.88, 50.70] | 50.41% [49.63, 51.20] | not run | 50.29% [49.59, 50.98] |
|  | 2 (512 trials) | 49.24% [48.17, 50.32] | 49.74% [48.90, 50.61] | 50.00% [49.23, 50.78] | not run | 49.96% [49.12, 50.79] |
|  | 4 (1,024 trials) | 49.16% [48.31, 49.99] | 49.34% [48.58, 50.10] | 50.05% [49.07, 51.06] | not run | 49.78% [48.91, 50.63] |
|  | 10 (2,560 trials) | 50.46% [49.55, 51.36] | 49.33% [48.35, 50.34] | 50.43% [49.45, 51.45] | not run | 50.37% [49.16, 51.60] |
|  | 20 (5,120 trials) | 49.59% [48.47, 50.75] | 47.97% [46.92, 49.05] | 51.14% [50.05, 52.35] | not run | 51.06% [49.41, 52.64] |
| **Face Ancestry** | 1 (256 trials) | 50.29% [49.38, 51.17] | 51.25% [50.48, 52.07] | 51.22% [50.11, 52.26] | not run | 50.42% [49.35, 51.50] |
|  | 2 (512 trials) | 51.00% [50.08, 51.87] | 50.61% [49.83, 51.44] | 50.89% [49.70, 52.05] | not run | 50.64% [49.90, 51.46] |
|  | 4 (1,024 trials) | 50.67% [49.49, 51.89] | 50.91% [49.80, 52.07] | 50.37% [49.41, 51.27] | not run | 50.69% [49.84, 51.53] |
|  | 10 (2,560 trials) | 51.01% [50.19, 51.84] | 49.81% [48.65, 50.90] | 50.52% [49.49, 51.50] | not run | 50.42% [49.25, 51.55] |
|  | 20 (5,120 trials) | 51.22% [49.81, 52.62] | 48.95% [47.33, 50.65] | 51.45% [50.37, 52.55] | not run | 50.67% [49.22, 52.12] |

No emotion-attribute benchmark was run, so no emotion row is reported.

---

## Section S4: Triaxial Nottingham Full Factorial Matrix

**Table S3:** Complete $2 \times 3$ factorial evaluation (magnetometer tag `MAG=1`) across 10 adult participants with 192-channel triaxial OPMs (Zenodo 11126593, 84 trials/subject = 840 trials total, corrected zero-based event alignment, 20,000 subject-level bootstrap resamples; random-split PCC averages 10 size-matched seeds while decoding uses seed 42).

| Architecture Mode | Filtering Condition | Channel Count | Zero-Shot PCC [95% CI] | Braille Decoding BACC [95% CI] | Paired Test vs Control |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Monolithic Triaxial** | Raw | 155–176 | 0.3727 [0.3406, 0.4051] | 48.88% [43.44, 52.93] | Monolithic Raw Baseline |
| **Monolithic Triaxial** | Soft-HFC ($\alpha=0.25$) | 155–176 | 0.3457 [0.3100, 0.3808] | 49.00% [44.47, 52.54] | Monolithic Soft-HFC Baseline |
| **Random 3-way Split (10-seed)** | Raw | 3 × ~55 | 0.4015 [0.3718, 0.4311] | 49.65% [44.06, 55.07] | $\Delta = +0.0288$ vs Raw Mono (exact $p = 0.0020$) |
| **Random 3-way Split (10-seed)** | Soft-HFC ($\alpha=0.25$) | 3 × ~55 | 0.3785 [0.3457, 0.4105] | 50.40% [44.62, 55.18] | $\Delta = +0.0328$ vs HFC Mono (exact $p = 0.0020$) |
| **Radial Isolation ($Z$)** | Raw | 55–60 | 0.4981 [0.4708, 0.5312] | 51.33% [46.06, 56.54] | $\Delta = +0.1254$ vs Raw Mono (exact $p = 0.0020$) |
| **Tangential Only ($X/Y$)** | Raw | 100–116 | 0.4446 [0.4116, 0.4767] | 49.57% [45.82, 53.22] | $\Delta = +0.0719$ vs Raw Mono (exact $p = 0.0020$) |
| **Axis-Partitioned ($Z/X/Y$)** | Raw | 155–176 | **0.5128 [0.4834, 0.5434]** | 48.50% [43.82, 52.64] | **$\Delta = +0.1113$ vs Random Raw (exact $p = 0.0020$)** |
| **Axis-Partitioned ($Z/X/Y$)** | Soft-HFC ($\alpha=0.25$) | 155–176 | **0.4847 [0.4508, 0.5185]** | 51.03% [46.07, 55.32] | **$\Delta = +0.1063$ vs Random HFC (exact $p = 0.0020$)** |

**Algebraic Partition of Total Gain (MAG tag):**
- Under Soft-HFC: random-minus-mono $= +0.0328$ (23.6%), axis-minus-random $= +0.1063$ (76.4%). Total gain $= +0.1390$.
- Under Raw: random-minus-mono $= +0.0288$ (20.6%), axis-minus-random $= +0.1113$ (79.4%). Total gain $= +0.1401$.
- Under GRAD, random-minus-mono is $+0.0512$ (40.6% Soft-HFC) and $+0.0443$ (39.4% Raw), while axis-minus-random is $+0.0750$ (59.4%) and $+0.0681$ (60.6%).

### S4.1 Robustness Across Multi-Seed Partitions and Sensor-Type Tags
To eliminate potential confounds from partition sizing or arbitrary permutation seeds, we conducted two diagnostic controls across the cohort:

**Table S4:** Factorial crossing of sensor type tag (`MAG=1` vs. `GRAD=2`) with partitioning architectures across raw and Soft-HFC filtering on Zenodo 11126593 (10 adult subjects, 84 trials/subject, corrected zero-based event alignment, trial-weighted zero-shot PCC [95% bootstrap CI], exact two-sided sign-flip $p$-value).

| Filtering Condition | Architecture Mode | Tag = Magnetometer (`MAG=1`) | Tag = Gradiometer (`GRAD=2`) | Tag Remapping Effect ($\Delta$) | Exact Paired Test ($p$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw** | Monolithic (16 queries) | 0.3727 [0.3406, 0.4051] | 0.3732 [0.3387, 0.4074] | +0.0005 [-0.0100, +0.0109] | $p = 0.9141$ (Null) |
| **Raw** | Radial Only ($Z$) | 0.4981 [0.4708, 0.5312] | 0.5681 [0.5422, 0.5992] | +0.0700 [+0.0608, +0.0807] | $p = 0.0020$ |
| **Raw** | Tangential Only ($XY$) | 0.4446 [0.4116, 0.4767] | 0.4096 [0.3785, 0.4388] | -0.0350 [-0.0424, -0.0278] | $p = 0.0020$ |
| **Raw** | Random Split (10-seed mean) | 0.4015 [0.3718, 0.4311] | 0.4176 [0.3891, 0.4458] | +0.0160 [+0.0072, +0.0239] | $p = 0.0098$ |
| **Raw** | Axis-Partitioned ($Z, X, Y$) | **0.5128 [0.4834, 0.5434]** | **0.4857 [0.4647, 0.5063]** | -0.0271 [-0.0406, -0.0140] | $p = 0.0059$ |
| **Soft-HFC** | Monolithic (16 queries) | 0.3457 [0.3100, 0.3808] | 0.3469 [0.3141, 0.3794] | +0.0012 [-0.0105, +0.0115] | $p = 0.8438$ (Null) |
| **Soft-HFC** | Radial Only ($Z$) | 0.4691 [0.4439, 0.4993] | 0.5468 [0.5219, 0.5746] | +0.0777 [+0.0697, +0.0869] | $p = 0.0020$ |
| **Soft-HFC** | Tangential Only ($XY$) | 0.4192 [0.3784, 0.4587] | 0.4007 [0.3669, 0.4328] | -0.0185 [-0.0274, -0.0092] | $p = 0.0098$ |
| **Soft-HFC** | Random Split (10-seed mean) | 0.3785 [0.3457, 0.4105] | 0.3981 [0.3707, 0.4251] | +0.0197 [+0.0083, +0.0295] | $p = 0.0117$ |
| **Soft-HFC** | Axis-Partitioned ($Z, X, Y$) | **0.4847 [0.4508, 0.5185]** | **0.4732 [0.4505, 0.4956]** | -0.0116 [-0.0252, +0.0021] | $p = 0.1445$ (Null) |

1. **10-Seed Size-Matched Permutations:** Rather than equal thirds, random partitions were constructed to match each participant's exact empirical physical channel counts $(|Z|, |X|, |Y|)$ across 10 random seeds (`seeds = [42, 101, ..., 109]`). The distribution of seed-specific cohort $(\text{Axis} - \text{Random})$ means is tightly clustered: $\Delta = +0.1113 \pm 0.0050$ (Raw, range $[+0.0999, +0.1211]$) and $\Delta = +0.1063 \pm 0.0051$ (Soft-HFC, range $[+0.0958, +0.1173]$). Every participant contrast is positive for every seed (exact two-sided sign-flip $p = 0.0020$).
2. **Sensor Tag $\times$ Partition Cross:** Remapping all triaxial channels to `GRAD=2` confirmed that the axis advantage persists under gradiometer embeddings ($PCC = 0.4857$ [0.4647, 0.5063] Raw and $0.4732$ [0.4505, 0.4956] Soft-HFC; axis-minus-random $\Delta = +0.0681 \pm 0.0049$ Raw and $+0.0750 \pm 0.0051$ Soft-HFC, exact $p = 0.0020$). Monolithic triaxial reconstruction shows no tag gain ($0.3727 \to 0.3732$ Raw; $0.3457 \to 0.3469$ Soft-HFC), and the paired interaction $(A - R)_{\text{GRAD}} - (A - R)_{\text{MAG}}$ is negative in all 10 participants ($-0.0431$ Raw, $-0.0312$ Soft-HFC, exact $p = 0.0020$).
3. **Per-Trial vs. Batch-Weighted Aggregation:** Computing individual trial PCC values for all 84 trials per participant confirms that cohort trial-weighted and batch-weighted means agree within $0.0010$.

### S4.2 Spatial-Cluster Control, Stimulus-Locked Endpoint, and HFC Robustness

Three controls computed on the corrected caches (10 subjects, 84 trials each) address alternative explanations of the axis-partitioning advantage. The spatial-cluster partition groups channels into three spatially contiguous clusters (KMeans on 3D channel positions, deterministically rebalanced to the exact per-subject $(|Z|, |X|, |Y|)$ sizes), sharing location and noise statistics within groups but mixing orientations.

**Table S7:** Reconstruction metrics across partition modes (magnetometer tag; 10,000 subject-level bootstrap resamples; evoked score: correlation between the reconstructed evoked response on one trial half and the independent target evoked response on the other half, averaged over both directions and both stimulation classes).

| Filtering | Mode | PCC [95% CI] | NMSE | Evoked Score | Evoked Ceiling (target split-half) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Raw | Monolithic | 0.3727 [0.3417, 0.4049] | 1.0138 | 0.0633 | 0.2006 |
| Raw | Random split (seed 42) | 0.4006 [0.3705, 0.4307] | 0.9628 | 0.0686 | 0.2006 |
| Raw | Spatial cluster | 0.4399 [0.4083, 0.4714] | 0.8992 | 0.0798 | 0.2006 |
| Raw | Axis-partitioned | **0.5128 [0.4840, 0.5428]** | **0.7912** | **0.0988** | 0.2006 |
| Soft-HFC | Monolithic | 0.3457 [0.3114, 0.3810] | 1.0355 | 0.0592 | 0.2055 |
| Soft-HFC | Random split (seed 42) | 0.3770 [0.3442, 0.4096] | 0.9839 | 0.0644 | 0.2055 |
| Soft-HFC | Spatial cluster | 0.4106 [0.3763, 0.4442] | 0.9296 | 0.0759 | 0.2055 |
| Soft-HFC | Axis-partitioned | **0.4847 [0.4516, 0.5185]** | **0.8274** | **0.0936** | 0.2055 |

Paired contrasts (magnetometer tag): axis vs. spatial cluster $\Delta_{\text{PCC}} = +0.0728$ [$+0.0649, +0.0813$] raw and $+0.0741$ [$+0.0685, +0.0805$] Soft-HFC (both $p = 0.0016$); spatial cluster vs. random $\Delta_{\text{PCC}} = +0.0393$ raw and $+0.0336$ Soft-HFC (both $p = 0.0016$). On the evoked endpoint: axis vs. random $\Delta = +0.0301$ ($p = 0.0016$) raw and $+0.0292$ ($p = 0.0016$) Soft-HFC; axis vs. spatial $\Delta = +0.0190$ ($p = 0.0065$) raw and $+0.0178$ ($p = 0.0160$) Soft-HFC. Under the gradiometer tag the spatial-cluster control falls below the random control ($\Delta = -0.0232$ raw, $-0.0233$ Soft-HFC) while the axis advantage persists ($+0.0894$ raw, $+0.0980$ Soft-HFC vs. spatial, $p = 0.0016$). Within-group location homogeneity therefore contributes part of the partitioning benefit, but orientation alignment carries the dominant, consistently replicating share. Reconstruction amplitude ratios (reconstruction std over target std) sit near 0.78–0.81 in every condition, so the PCC ordering is not an amplitude artifact.

**Table S8:** Soft-HFC shrinkage sweep and standard hard HFC (magnetometer tag, mean PCC).

| $\alpha$ | Monolithic | Axis-Partitioned | $\Delta$ (Axis - Mono) | Positive |
| :--- | :--- | :--- | :--- | :--- |
| 0.1 | 0.3628 | 0.5026 | +0.1398 | 10/10 |
| 0.25 (main grid) | 0.3457 | 0.4847 | +0.1390 | 10/10 |
| 0.5 | 0.3107 | 0.4514 | +0.1407 | 10/10 |
| 1.0 (hard HFC, rank-reducing) | 0.2385 | 0.3921 | +0.1537 | 10/10 |

All four contrasts are positive in every participant, so each exact two-sided sign-flip $p$ equals the $n = 10$ floor of $0.0020$ (the ledger's Monte Carlo estimates for the swept values sit at the same floor). The axis-over-monolithic gain is stable across the shrinkage range and largest under standard full HFC, so the paper's conclusions do not depend on the $\alpha = 0.25$ choice.

**Partition release:** the exact channel assignments of every partition used here (axis groups, the spatial clusters, and all 10 random seeds, regenerable deterministically from the seed and channel count) are saved per subject in the results ledger (`results/reviewer-controls-2026-12-09/`), together with cache SHA-256 hashes.

---

## Section S5: Model Architectures & Implementation Details

### S5.1 BrainOmni Architecture Specifications
- **Backbone Parameters:** 8.4M parameters (`tiny` configuration), as reported upstream and not independently verified here.
- **Temporal Encoder (`SEANet`):** 1D multi-scale temporal convolutions mapping $L=512$ raw electrophysiological samples to temporal token slices.
- **Spatial Tokenizer (`BrainSensorModule`):** Cross-attention module with $N_{\text{neuro}} = 16$ learnable latent queries. Position embeddings $\mathbf{p} \in \mathbb{R}^3$, unit orientation $\mathbf{u} \in \mathbb{R}^3$, and integer sensor type tags $\{0, 1, 2\}$ projected into query space.
- **Quantization:** Residual vector quantization (RVQ) with 4 quantizers, each with a 512-entry codebook of dimension 256 (verified from the pinned checkpoint's `model_cfg.json`).
- **Sequence Model:** Bidirectional Transformer backbone constructed with `causal=False` (tiny: depth 12, hidden dimension 256, 8 heads), trained by masked-token prediction over codebook entries at a 0.5 mask ratio; depth, width, and mask ratio are verified from the pinned checkpoint's `model_cfg.json`. The BrainTokenizer separately applies a hard-coded 0.25 channel-mask ratio inside its own training objective. The sequence model is not autoregressive and does not attend across trials. The 8.4M parameter count is the upstream release value and was not independently verified here.

### S5.2 CompactMEGNet Specialist Baseline
- **Parameter Count:** 1,514 trainable parameters.
- **Architecture:** Depthwise-separable convolutional network tailored for multichannel MEG:
  1. 2D Temporal Convolution: Kernel size $(1, 32)$, 8 filters, valid padding.
  2. Depthwise Spatial Convolution: Kernel size $(C, 1)$, depth multiplier 2 (16 spatial filters), batch normalization, exponential linear unit (ELU).
  3. Average Pooling: Kernel $(1, 4)$, dropout rate 0.25.
  4. Separable Convolution: Kernel $(1, 16)$, 16 pointwise filters, batch normalization, ELU.
  5. Average Pooling: Kernel $(1, 8)$, dropout rate 0.25.
  6. Dense Linear Classification Head with cross-entropy loss.

### S5.3 Linear Probe Classifier
- Ridge and $L_2$-regularized logistic regression fitted via scikit-learn.
- Regularization parameter $C$ tuned via 5-fold inner cross-validation over the log grid $C \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100, 1000, 10000\}$.

---

## Section S6: Provenance, Environment, and Checksum Hashes

### S6.1 Upstream Checkpoint and Configuration Hashes
- **Hugging Face Repository:** `OpenTSLab/BrainOmni`
- **Revision Commit Hash:** `9a4d3c70495370397ccfbfd6d2496f25647545a5`
- **Model Checkpoint (`tiny/BrainOmni.pt`):**
  - SHA-256: `62c67ba6a84ea0625e67a3b5e7463fe3930bfee88a612a225e9062a052542ffc`
- **Model Configuration (`tiny/model_cfg.json`):**
  - SHA-256: `4b994b38f1a8dccc8136f2b837a8ad2d3ebb028a1af0c527f9e0902a1a5c252e`

### S6.2 Configuration File Hashes
- `configs/ds005107_primary.yaml`:
  - SHA-256: `ef7187c8942800e45402ed2ff8e9fc22a6776c0af31a2c391cee6eec2d3162f3`
- `configs/nottingham_adults.yaml`:
  - SHA-256: `19817ef73b7e0dfebac56bc1dd55043a2de47205dffad015c2103ee5d96bd8a0`

### S6.3 Dataset Accessions and DOIs
- **OpenNeuro ds005107:** Version 1.0.0, DOI: `10.18112/openneuro.ds005107.v1.0.0`
- **Nottingham Triaxial Cohort:** Zenodo repository, DOI: `10.5281/zenodo.11126593` (Rier & Rhodes et al., eLife 2024).
- **OpenNeuro ds000117:** Version 1.0.4, DOI: `10.18112/openneuro.ds000117.v1.0.4` (Wakeman & Henson, Scientific Data 2015).

### S6.4 Hardware and Software Environment
- **Operating System:** macOS (Apple Silicon arm64).
- **Python Version:** 3.12.
- **PyTorch:** 2.15.0 with Metal Performance Shaders (MPS) acceleration.
- **Original benchmark environment:** MNE-Python 1.9.0, scikit-learn 1.6.1, NumPy 2.2.3, SciPy 1.15.2.
- **Corrected-rerun environment (Sections S4.2 and S7):** MNE-Python 1.13.2, scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1. Reconstruction values recomputed under this environment reproduce the original ledger (Section S7); deterministic pretrained-arm decoding values also reproduce, while unseeded random-init control draws do not, which motivated the seeded multi-draw control protocol.
- **Package Management:** Fully reproducible virtual environment managed via `uv` (`uv.lock`).

---

## Section S7: Corrected-Pipeline Rerun of FACE-DEC and SQUID

All FACE-DEC and SQUID reconstruction results were recomputed from freshly streamed source data under the current pipeline (rank-aware SVD Soft-HFC, validated event alignment; the one-based event-index defect was specific to the Nottingham MATLAB-derived sample indices and never applied to FACE-DEC, whose events come from MNE trigger channels aligned to the behavioral log).

**Table S9:** FACE-DEC rerun versus the original ledger (Soft-HFC, historical 64-trial protocol, 21 participants), and the raw-input replication with extended metrics (all 256 trials per participant). Evoked score: correlation between the reconstructed face-evoked response on one trial half and the independent target evoked response on the other half (target split-half ceiling 0.856).

| Filtering | Mode | Ledger PCC | Rerun PCC | NMSE | Amplitude Ratio | Evoked Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Soft-HFC | Default (`MAG=1`) | 0.2501 | 0.2501 | 1.1555 | 0.7184 | 0.2201 |
| Soft-HFC | Remapped (`GRAD=2`) | 0.3819 | 0.3818 | 0.8966 | 0.6127 | 0.3565 |
| Soft-HFC | Zero orientation | 0.2359 | 0.2359 | 0.9878 | 0.4501 | 0.1657 |
| Soft-HFC | Inverted orientation | 0.2340 | 0.2340 | 0.9981 | 0.4669 | 0.1677 |
| Soft-HFC | Scrambled positions | 0.2330 | 0.2330 | 1.1758 | 0.7085 | 0.1884 |
| Raw | Default (`MAG=1`) | -- | 0.2911 | 1.1563 | 0.7839 | 0.2480 |
| Raw | Remapped (`GRAD=2`) | -- | 0.4082 | 0.8729 | 0.6304 | 0.3701 |
| Raw | Zero orientation | -- | 0.2805 | 0.9632 | 0.4923 | 0.1992 |
| Raw | Inverted orientation | -- | 0.2693 | 0.9750 | 0.4928 | 0.1907 |
| Raw | Scrambled positions | -- | 0.2331 | 1.1753 | 0.7081 | 0.1886 |

Every recomputed Soft-HFC value matches the ledger to within $2 \times 10^{-6}$ PCC. The tag effect on raw inputs is $\Delta = +0.1171$ [$+0.1134, +0.1207$] (21/21 participants, $p = 10^{-4}$); on the evoked endpoint $\Delta = +0.1363$ [$+0.1188, +0.1535$] under Soft-HFC and $+0.1221$ raw (21/21 each). Band-power ratios (reconstruction over target) show the gradiometer-tag reconstructions carry less low-frequency power than the magnetometer-tag ones (delta band: 0.43 vs. 0.63 Soft-HFC; 0.45 vs. 0.75 raw) while improving every fidelity metric, so the PCC gain is not low-frequency amplitude chasing.

The SQUID diagnostic (`ds000117`, sub-01, run-01, 82 epochs) reproduces exactly under the rerun: full-array 0.4177, magnetometers 0.4105, gradiometers 0.4473, magnetometers tagged as gradiometers 0.7130 ($\Delta = +0.3025$). Extended per-trial reconstruction diagnostics (`results/reviewer-controls-2026-12-09/summary_ds000117_squid_recon_extended.json`) confirm that the SQUID tag jump is not a correlation or smoothing artifact: per-trial PCC rises from 0.3931 [0.3874, 0.3998] to 0.7110 [0.7056, 0.7166] (paired $\Delta = +0.3179$ [$+0.3130, +0.3230$], 82/82 epochs; trials within one participant are not independent subjects), NMSE drops from 0.8973 to 0.4893 (vs. 0.8090 for native gradiometers and 0.8497 full array), amplitude ratio rises from 0.6614 to 0.7348 (vs. 0.5578 native gradiometers), and reconstruction-to-target band-power ratio increases in every canonical band (delta $0.60 \to 0.69$, theta $0.49 \to 0.60$, alpha $0.36 \to 0.56$, beta $0.30 \to 0.43$, gamma $0.064 \to 0.068$). Randomly initialized decoding controls are drawn across 10 fixed seeds (Section 4.5 of the main text); the original single-draw control used an unseeded initialization and is superseded. Complete ledgers, per-subject values, cache hashes, and partition assignments are in `results/reviewer-controls-2026-12-09/`.
