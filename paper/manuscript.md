# Cross-Hardware Generalization of Electrophysiological Foundation Models: An Empirical Evaluation on Optically Pumped Magnetometers

**Format:** *Extended Technical Report (accompanying preprint in `paper/arxiv/`)*

**Authors:** Samer Zumot, Marzieh Zare  
**Correspondence:** `srzumot@gmail.com`  
**Repository:** `https://github.com/samerzumot/opm-bridge`

---

## Abstract

Self-supervised electrophysiological foundation models aim to establish unified neural representations across heterogeneous recording devices and sensor configurations. A prominent architecture is BrainOmni (NeurIPS 2025), which employs a spatial-temporal tokenizer conditioned on 3D sensor coordinates, orientations, and discrete sensor modalities to process multi-channel continuous waveforms. However, BrainOmni was pre-trained and evaluated exclusively on conventional cryogenic superconducting quantum interference device (SQUID) arrays and scalp electroencephalography (EEG). Emerging optically pumped magnetometers (OPMs) operate without cryogenics and mount directly on the scalp, introducing substantial physical and geometric domain shifts: close scalp proximity (~5 mm vs. 3–6 cm), localized dipolar topographies, irregular channel montages, and triaxial ($X/Y/Z$) multi-axis sensing. Here, we present an empirical benchmark evaluating cross-hardware generalization from SQUID-trained foundation models to on-scalp OPM-MEG recordings. Using subject-level bootstrap equivalence tests ($\text{SESOI} = \pm 3.0\%$) and matched randomly initialized controls across 21 participants on OpenNeuro `ds005107` and 10 adult participants with 192-channel coregistered triaxial recordings on Zenodo `11126593`, we characterize the transfer dynamics and structural failure modes of these models. First, on single-trial facial stimulus attribute decoding (face age, sex, ancestry), downstream linear probing remains constrained near the single-trial empirical chance floor across all sample budgets ($B \in \{1, 2, 4, 10, 20\}$ subjects; $\sim 50\%$ balanced accuracy), where a parameter-efficient convolutional specialist (`CompactMEGNet`, 1.5k parameters) and a randomly initialized control both match or exceed foundation model representations, which places all arms at the chance floor rather than establishing specialist superiority. Second, we identify a categorical sensor-type embedding mismatch: because every SQUID MEG recording in the pre-training corpus is gradiometer-dominated (the CTF and KIT corpora are gradiometer-only, and Elekta arrays carry two planar gradiometers per magnetometer), remapping radial on-scalp OPM magnetometers to gradiometer embeddings increases zero-shot waveform reconstruction Pearson correlation by +52.7% ($0.2501 \to 0.3819, p < 0.0001$), replicates on raw inputs without spatial filtering ($0.2911 \to 0.4082$), improves an independent-split evoked-preservation endpoint in all 21 participants, and is amplified on native SQUID magnetometers (+73.7%, $0.4105 \to 0.7130$, NMSE $0.8973 \to 0.4893$). Third, in triaxial arrays, compressing concurrent orthogonal channels through a fixed 16-query spatial attention bottleneck induces severe cross-axis interference ($PCC = 0.3457$ under Soft-HFC; $0.3727$ raw). Evaluating a matched $2 \times 3$ factorial grid demonstrates that an axis-partitioned adapter restores reconstruction fidelity to $PCC = 0.4847$ (Soft-HFC) and $0.5128$ (raw), significantly outperforming size-matched 10-seed random partitions under strictly common filtering ($\Delta = +0.1063$, exact $p = 0.0020$ under Soft-HFC; $\Delta = +0.1113$, exact $p = 0.0020$ raw). Partitioning the total axis-over-monolithic gain into these two measured components gives 76.4% (Soft-HFC) and 79.4% (raw) for axis-over-random and 23.6% / 20.6% for random-over-monolithic, without the additivity assumption earlier analyses required. The split is an algebraic partition of the total rather than an independent test, but both components are measured under constant filtering. All reconstruction analyses probe the frozen BrainTokenizer pathway (encoder, quantizer, decoder); the masked-token transformer backbone enters only the downstream decoding probes. These findings establish concrete architectural and tokenization criteria for foundation models operating across emerging electrophysiological sensor modalities.

---

## 1. Introduction

Magnetoencephalography (MEG) measures macroscopic postsynaptic currents with millisecond precision and sub-centimeter source resolution. Conventional MEG instrumentation relies on superconducting quantum interference devices (SQUIDs) operating within liquid helium cryostats at approximately 4 K. The rigid dewar geometry imposes significant brain-to-sensor stand-off distances (typically 20–40 mm in adults and larger in pediatric cohorts), attenuating magnetic field strength as an inverse power of distance and restricting participant movement.

Optically pumped magnetometers (OPMs), particularly alkali vapor cells operating in the spin-exchange relaxation-free (SERF) regime, record MEG without cryogenic cooling. They operate at ambient scalp temperature and conform directly to participant-specific caps, reducing stand-off distances to approximately 5 mm and providing up to a four-fold increase in signal amplitude alongside improved spatial resolution. Commercial triaxial sensors (e.g., QuSpin Gen-3 QZFM) measure three mutually orthogonal magnetic field components ($B_x, B_y, B_z$) at a shared spatial position.

In parallel, computational neuroscience and machine learning research has increasingly focused on self-supervised foundation models for electrophysiology. Architectures such as BrainOmni (OpenTSLab, 2025) tokenize continuous multichannel time series using a spatiotemporal encoder conditioned on 3D sensor coordinates and unit orientation vectors, followed by bidirectional masked-token sequence modeling over codebook entries.

However, existing foundation models were trained and validated exclusively on conventional cryogenic SQUID arrays and scalp EEG, without exposure to on-scalp OPM data during pre-training. Whether representations learned from cryogenic recordings generalize to on-scalp OPMs, and where their structural assumptions break down, remains unquantified.

In this study, we systematically investigate SQUID-to-OPM transfer learning by analyzing the inductive biases embedded in the upstream model, diagnosing the domain shifts that occur during hardware transitions, and evaluating modular adaptations to accommodate on-scalp and multi-axis sensing.

---

## 2. Theoretical Analysis of Upstream Architectural Assumptions

BrainOmni processes continuous multichannel recordings through two primary stages:
1. **BrainTokenizer:** A temporal convolutional encoder (`SEANet`) extracts continuous 1D feature maps per channel. A spatial attention module (`BrainSensorModule`) computes query-key-value attention between $N_{\text{neuro}} = 16$ learnable latent query vectors and the sensor embeddings $\mathbf{e}_c = \text{SensorEmbed}(\mathbf{p}_c, \mathbf{u}_c, \text{type}_c)$, where $\mathbf{p}_c \in \mathbb{R}^3$ denotes position, $\mathbf{u}_c \in \mathbb{R}^3$ denotes unit orientation, and $\text{type}_c \in \{0, 1, 2\}$ denotes sensor modality. The output is quantised into discrete tokens via residual vector quantization (RVQ).
2. **Transformer Sequence Model:** A bidirectional Transformer (`causal=False`) processes discrete spatiotemporal tokens across time windows, trained by masked-token prediction over codebook entries at a 0.5 mask ratio (per the released checkpoint configuration). It is not autoregressive, and it does not attend across trials.

Every reconstruction metric in this paper probes stage 1, the frozen BrainTokenizer pathway (encoder, quantizer, decoder); the stage-2 transformer contributes only to the downstream decoding probes. Claims about reconstruction therefore characterize the tokenizer interface, not the complete BrainOmni model.

### 2.1 The Sensor Category Pre-Training Prior
BrainOmni's pre-training corpus comprises approximately 2,653 hours of data (1,997 h EEG, 656 h MEG; the upstream paper publishes only these aggregate totals, not per-dataset hours). We analyzed the sensor compositions across all 22 pre-training corpora (Appendix H of the upstream publication, v3):
- CTF systems (OMEGA, MEG-Narrative, AversiveMEG, THINGS-MEG): radial axial first-order gradiometers only (`type=2`).
- Elekta Neuromag systems (CC700, the Cam-CAN subset; MIND; SMN4Lang; ImageLine; Kymata-SOTO; ASWR-MEG as attributed upstream): 204 planar gradiometers (`type=2`) and 102 magnetometers (`type=1`) per 306-channel array.
- KIT / Yokogawa systems (MEG-MASC, NeuroMorph): Axial gradiometer arrays only (`type=2`).

Hour-weighted sensor-type ratios cannot be computed because per-dataset hours are not published, but the channel-level composition is unambiguous: the CTF and KIT corpora contain no magnetometers at all, and every Elekta recording carries gradiometers and magnetometers at 2:1, so each MEG pre-training recording is gradiometer-dominated. Cryogenic magnetometers have broad spatial sensitivity profiles and capture substantial distant ambient noise, whereas gradiometers reject homogeneous background interference and preferentially capture local cortical gradients. Consequently, the cross-attention projections for `GRAD=2` developed representations optimized for localized dipolar sources, whereas the `MAG=1` subspace was tuned to more diffuse, lower-SNR signals.

When recording with on-scalp OPM arrays, standard metadata inspection indicates that individual vapor cells measure total magnetic field strength ($B$), leading researchers to classify them as magnetometers (`MAG=1`). However, because on-scalp OPMs sit directly on the scalp surface, their spatial forward fields are highly localized, physically resembling cryogenic gradiometers far more closely than distant SQUID magnetometers.

### 2.2 Coincident Multi-Axis Sensing in Triaxial Arrays
In conventional SQUID arrays, sensors occupy distinct coordinates along a rigid dewar surface. In contrast, modern triaxial OPMs place three orthogonal sensing channels ($B_x, B_y, B_z$) within a single sensor package sharing identical 3D spatial coordinates:
$$\mathbf{p}_{c, X} = \mathbf{p}_{c, Y} = \mathbf{p}_{c, Z}$$
$$\mathbf{u}_{c, X} \perp \mathbf{u}_{c, Y} \perp \mathbf{u}_{c, Z}$$
BrainOmni's spatial tokenizer compresses all input channels into $N_{\text{neuro}} = 16$ latent spatial queries. When triaxial channels are provided, the spatial cross-attention mechanism receives three orthogonal vectors at each coordinate. Because the spatial query capacity is fixed at 16 latent tokens, cross-attention forces tangential and radial components into direct interference within the same low-dimensional subspace.

---

## 3. Materials and Methods

### 3.1 Benchmark Corpora

#### OpenNeuro ds005107 ("FACE-DEC")
- **Cohort:** 21 healthy adult human participants (`sub-01` through `sub-23`, omitting missing subjects `05` and `12`).
- **Instrumentation:** 64-channel single-axis radial OPM array (Quanmag Healthcare; 1,000 Hz sampling rate, 50 Hz power-line notch, 44 Hz internal sensor cycle).
- **Experimental Paradigm:** Visual presentation of face stimuli structured across a balanced $2^4$ factorial design: Sex (Female vs. Male), Ancestry (Asian vs. Caucasian), Age (Young vs. Older), and Expression (Neutral vs. Emotional).
- **Coordinate Framework & Harmonization:** As documented in the public BIDS repository, 3D sensor positions in the release FIF files were approximated from standard Elekta Neuromag sensor positions for 2D topomap display (`CoordinateFrame.APPROX_ELEKTA`) rather than optical millimeter-scale scalp coregistration. Bad-channel rejection removes variable outlier channels per subject. We standardized spatial inputs across all 21 participants by identifying the exact intersection of $C = 50$ helmet sensor positions present in every participant after outlier rejection.

#### Zenodo 11126593 (Nottingham Triaxial Somatosensory Cohort)
- **Cohort:** 10 healthy adult participants (`sub-101` through `sub-110`): the first ten adults, in accession order, of the 26-adult release. The subset is an accession-order prefix and was not selected on any data property; extending the factorial to the remaining sixteen adults is a replication rather than a design change.
- **Instrumentation:** Up to 192 triaxial OPM channels (QuSpin Gen-3 zero-field magnetometers) coregistered in participant head coordinate space (`CoordinateFrame.HEAD`) using 3D optical surface scanning and digitized landmarks.
- **Experimental Paradigm:** Tactile somatosensory Braille stimulation applied to the right index finger (`Start_index`, class 0) or right little finger (`Start_pinky`, class 1).

#### Preprocessing Harmonization
Both OPM corpora pass through a common cache pipeline (zero-phase Hamming-window FIR filters): FACE-DEC uses a 1–96 Hz bandpass with notches at 44 Hz (internal sensor cycle), 50 Hz, and line harmonics up to 200 Hz; the triaxial cohort uses a 1–45 Hz bandpass with 50 and 100 Hz notches. Epochs span −0.2 to +1.8 s around validated stimulus onsets with baseline correction over (−0.2, 0) s and linear detrending, resampled to 256 Hz (512 samples). FACE-DEC applies per-subject outlier channel rejection (per-channel standard deviation above 3.5x or below 0.1x the median). Each epoch is then normalized with BrainOmni's sensor-type-wise group convention (common-average reference and a single scalar standard deviation per sensor-type group). For the 21-subject FACE-DEC benchmarks, optional Soft-HFC is applied to the aligned arrays at evaluation time; for the triaxial cohort it is applied to the physical-unit epochs before normalization. Every cache carries a QC sidecar with source hashes, spectra before and after filtering, channel statistics, and event-validation records.

#### Pretraining Overlap
None of the three evaluation datasets appears in BrainOmni's 22-dataset pretraining corpus as listed in the upstream release (Supplement S2): the pretraining mixture contains zero hours of OPM-MEG, which excludes `ds005107` and Zenodo 11126593 by hardware class, and `ds000117` (Wakeman & Henson) is not among the upstream MEG corpora. "Zero-shot" therefore means no exposure to these recordings; `ds000117` remains in-domain by hardware family, since the upstream corpus includes other Elekta Neuromag-306 datasets.

### 3.2 Spatial Filtering: Soft Homogeneous Field Correction (Soft-HFC)
To suppress uniform external magnetic interference while maintaining numerical stability, we utilize Soft Homogeneous Field Correction (Soft-HFC):
$$\mathbf{P}_{\text{soft}}(\alpha) = \mathbf{I} - \alpha \mathbf{Q}_R \mathbf{Q}_R^T$$
where $\mathbf{Q} \in \mathbb{R}^{C \times 3}$ is the matrix of sensitive sensor orientations, and $\mathbf{Q}_R$ is an orthonormal basis of the orientation subspace computed with a rank-aware SVD. On full-rank arrays the earlier thin-QR implementation spans the identical subspace (a representative replay showed bitwise-identical operators), and a complete corrected-pipeline rerun of the FACE-DEC and SQUID reconstruction results reproduced every value to within $2 \times 10^{-6}$ PCC (Supplement S7). Setting $\alpha = 0.25$ attenuates homogeneous external interference by 43.75% in power (25% amplitude shrinkage) while preserving full matrix rank $C$ and avoiding singular covariance matrices. Note that any neural signal component projecting onto the sensor orientation subspace $\text{col}(\mathbf{Q})$ will experience the same fractional attenuation.

### 3.3 Proposed Architectural Solutions

#### 1. Sensor-Type Embedding Calibration (`opm_as_grad`)
For radial on-scalp OPMs, we remap the categorical sensor token from magnetometer (`type=1`) to gradiometer (`type=2`), aligning input data with BrainOmni's dominant pre-training spatial prior without altering underlying numerical waveforms.

#### 2. Axis-Partitioned Tokenizer Adapter (`OPMAwareBrainOmniAdapter`)
To resolve multi-axis interference in triaxial arrays without discarding tangential data, our adapter decomposes the multichannel array into directional subsets:
$$\mathcal{S}_Z = \{c \mid \text{axis}_c = Z\}, \quad \mathcal{S}_X = \{c \mid \text{axis}_c = X\}, \quad \mathcal{S}_Y = \{c \mid \text{axis}_c = Y\}$$
Each directional bank is processed independently through `BrainTokenizer`'s spatial attention mechanism, allocating an independent $N_{\text{neuro}} = 16$ query subspace to each component. The resulting representations are reassembled into composite latent features ($3 \times 16 = 48$ spatial tokens).

### 3.4 Evaluation Protocols and Statistical Framework
- **Cross-Subject Generalization:** Evaluated via leave-one-subject-out (LOSO) cross-validation across nested subject sample budgets $B \in \{1, 2, 4, 10, 20\}$ subjects.
- **Hypothesis Testing:** Two one-sided tests (TOST) against a smallest effect size of interest ($\text{SESOI} = \pm 3.0\%$) using 10,000 subject-level bootstrap resamples. Differences are declared statistically equivalent if the 95% bootstrap confidence interval falls entirely within $[-\text{SESOI}, +\text{SESOI}]$.
- **Baseline Models:** Evaluated against `CompactMEGNet` (a parameter-efficient 1.5k parameter depthwise-separable convolutional neural network) and `ClassicalBandPowerDecoder` (six log band powers spanning 1–96 Hz plus four temporal window means per channel, classified with $L_2$-regularized logistic regression).
- **Paired Contrasts and the Role of Bootstrap Intervals:** Paired contrasts on the triaxial cohort use exact two-sided sign-flip permutation tests enumerating all $2^{10} = 1{,}024$ sign patterns across the 10 participants, where the smallest attainable $p$-value is $2/2^{10} \approx 0.0020$ (the released JSON ledgers additionally record 10,000-resample Monte Carlo estimates that sit near this floor). Subject-level bootstrap intervals quantify uncertainty of cohort means; where the exact test does not reject, a bootstrap interval that excludes chance must not be read as significance. The triaxial tactile finger-stimulation (Braille) decoding analyses are additionally underpowered by design: 84 trials per participant under 5-fold cross-validation leave roughly 17 test trials per fold, and paired exact sign-flip tests of classical minus pretrained probe give $p \ge 0.055$ in 11 of 12 configurations (range $0.055$–$0.637$; only Soft-HFC GRAD random reaches $p = 0.0293$ unadjusted), so decoding columns are reported descriptively and no between-arm decoding claim is made on that cohort.

---

## 4. Empirical Results

### 4.1 Cross-Subject Downstream Transfer on Facial Stimulus Attributes

Table 1 summarizes cross-subject decoding performance across sample budgets on `ds005107` (21 participants, 50 physically aligned helmet sensors, Soft-HFC $\alpha=0.25$):

**Table 1:** Balanced accuracy (%) and 95% bootstrap confidence intervals for cross-subject facial stimulus attribute decoding on `ds005107` (21 participants, 50 shared helmet channels, Soft-HFC $\alpha=0.25$, evaluated over seeds 42 and 3407).

| Task & Budget | Pre-trained Linear Probe | Control A (Random Init) | Control B (Tokenizer Only) | CompactMEGNet | Classical Baseline | Statistical Comparison |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Age ($B=1$)** | 49.50% [48.55, 50.49] | 50.41% [49.40, 51.38] | 49.04% [48.47, 49.59] | 49.25% [48.18, 50.41] | 49.13% [48.07, 50.12] | Equivalent (Δ=-0.91% [-2.29, +0.54]) |
| **Age ($B=2$)** | 49.19% [48.46, 50.01] | 50.40% [49.59, 51.24] | 49.51% [48.52, 50.45] | 50.80% [49.97, 51.74] | 50.01% [49.15, 50.78] | Equivalent (Δ=-1.21% [-2.31, -0.01]) |
| **Age ($B=4$)** | 48.94% [48.10, 49.86] | 50.86% [49.83, 51.83] | 50.08% [49.40, 50.82] | 50.70% [49.92, 51.55] | 50.63% [49.68, 51.56] | Inconclusive (Δ=-1.92% [-3.20, -0.60]) |
| **Age ($B=10$)** | 50.08% [49.02, 51.06] | 50.27% [49.11, 51.42] | 49.72% [48.54, 50.92] | 50.73% [49.81, 51.60] | 50.10% [49.12, 51.08] | Equivalent (Δ=-0.19% [-1.73, +1.40]) |
| **Age ($B=20$)** | 49.57% [48.44, 50.73] | 50.68% [49.28, 52.06] | 50.01% [48.55, 51.45] | 51.85% [50.33, 53.34] | 50.56% [49.28, 51.79] | Equivalent (Δ=-1.11% [-2.72, +0.59]) |
| **Ancestry ($B=20$)** | 51.22% [49.81, 52.62] | 48.95% [47.33, 50.65] | 51.45% [50.37, 52.55] | -- | 50.67% [49.22, 52.12] | Inconclusive (Δ=+2.27% [+0.22, +4.30]) |
| **Sex ($B=20$)** | 49.59% [48.47, 50.75] | 47.97% [46.92, 49.05] | 51.14% [50.05, 52.35] | -- | 51.06% [49.41, 52.64] | Inconclusive (Δ=+1.61% [+0.30, +3.06]) |

Two primary observations emerge from these benchmarks:
1. **Single-Trial Empirical Floor on Stimulus Attributes:** Across all sample budgets, neither the pre-trained foundation model, the matched randomly initialized controls (`Control A`), nor the classical spectral baseline achieve above-chance balanced accuracy on single-trial face stimulus attribute classification. The observed statistical equivalence ($\Delta \in [-1.92\%, +2.27\%]$) is driven by a signal-to-noise floor inherent to single-trial evoked sensor-level recordings without subject-specific anatomical source reconstruction.
2. **Parity Between Tokenizer and Sequence Backbone:** On low-SNR single-trial stimulus attribute decoding, `Control B` (pre-trained `BrainTokenizer` coupled with an untrained, randomly initialized Transformer backbone) matches the fully pre-trained model ($50.01\%$ vs. $49.57\%$ on age; $51.45\%$ vs. $51.22\%$ on ancestry; $51.14\%$ vs. $49.59\%$ on sex); sequence context does not rescue an uninformative single-trial feature space.

### 4.2 Cross-Subject Scaling Dynamics and Compact Specialist Baselines

Across sample budgets of $B \in \{1, 2, 4, 10, 20\}$ subjects (256 to 5,120 trials), growing the training cohort does not lift the foundation-model representations above chance on fine-grained facial stimulus attributes (Figure 1). Across both age and sex classification, the pre-trained linear probe, Control A, and Control B remain tightly bounded within the empirical chance interval [48.0%, 52.0%].

The compact convolutional specialist (`CompactMEGNet`, 1.5k parameters) reaches 51.85% [50.33, 53.34] at $B=20$ on face age decoding, above the pre-trained linear probe at 49.57% ($\Delta = +2.28\%$). This should not be read as specialist superiority. The randomly initialized `Control A` also exceeds the pre-trained probe at the same budget (50.68% [49.28, 52.06]), and every arm lies within roughly two points of chance. A significant difference between two arms that are both at the chance floor is not evidence that either decodes the task; the finding here is that the pre-trained representation does not separate from its own random control.

![Figure 1: Cross-subject data-efficiency scaling curves across subject sample budgets on OpenNeuro ds005107 (N=21 subjects, 50 physically aligned helmet channels). Panel A depicts facial stimulus age decoding; Panel B depicts facial stimulus sex decoding.](figures/fig1_data_efficiency_curves.png)

### 4.3 Sensor-Type Embedding Calibration

**Table 2:** Zero-shot waveform reconstruction Pearson correlation coefficient (PCC) and downstream classification across sensor configuration modes on `ds005107` (all 21 participants, 50 aligned sensors, Soft-HFC $\alpha = 0.25$; raw-input replication and extended metrics in Supplement S7).

| Configuration Mode | Sensor Type Tag | Mean PCC [95% CI] | Relative Difference | Age BACC ($B=20$) [95% CI] |
| :--- | :--- | :--- | :--- | :--- |
| **Default** | Magnetometer (`MAG=1`) | 0.2501 [0.2450, 0.2549] | Baseline | 49.57% [48.44, 50.73] |
| **Remapped (`opm_as_grad`)** | Gradiometer (`GRAD=2`) | 0.3819 [0.3779, 0.3859] | +52.7% ($p < 0.0001$) | 49.41% [48.14, 50.69] |
| **Zero Orientation** | `MAG=1`, $\mathbf{u} = \mathbf{0}$ | 0.2359 [0.2295, 0.2421] | -5.7% | 50.85% [49.62, 52.09] |
| **Inverted Orientation** | `MAG=1`, $\mathbf{u} = -\mathbf{u}$ | 0.2340 [0.2274, 0.2402] | -6.4% | 49.02% [47.83, 50.20] |
| **Scrambled Positions** | Randomly Permuted | 0.2330 [0.2307, 0.2354] | -6.8% | 50.46% [49.33, 51.68] |

Mapping on-scalp OPM magnetometers to `GRAD=2` raises zero-shot waveform reconstruction fidelity by 52.7% without retraining. Zeroing or inverting the 3D orientation vectors impairs reconstruction ($p < 0.001$), so the spatial tokenizer does read the directional vectors.

All values in Table 2 were recomputed under the corrected pipeline (rank-aware Soft-HFC, validated event alignment) and reproduce the original ledger to within $2 \times 10^{-6}$ PCC. The tag effect also replicates on raw inputs without Soft-HFC ($0.2911 \to 0.4082$; $\Delta = +0.1171$ [$+0.1134, +0.1207$], all 21 participants, $p = 10^{-4}$), so it does not depend on the interference-correction choice. Three further measurements characterize its mechanism (Supplement S7). The gain is not a PCC artifact of smoother, low-frequency-heavy outputs: under the gradiometer tag reconstructions carry less low-frequency power (delta-band reconstruction-to-target power ratio $0.43$ vs. $0.63$ under Soft-HFC) and lower overall amplitude (amplitude ratio $0.61$ vs. $0.72$; lower in 21 of 21 participants), yet improve on normalized MSE ($0.90$ vs. $1.16$, where the magnetometer-tag reconstruction is worse than predicting zero) and on a stimulus-locked endpoint: the correlation between the reconstructed face-evoked response on one trial half and the independent target evoked response on the other half rises from $0.2201$ to $0.3565$ ($\Delta = +0.1363$, 21 of 21 participants, target split-half ceiling $0.856$). The magnetometer path therefore reconstructs with more energy but systematically less accuracy, consistent with a miscalibrated amplitude prior in the `MAG` embedding rather than with metric gaming.

![Figure 2: Zero-shot waveform reconstruction Pearson correlation coefficient (PCC) across sensor category embeddings and geometric perturbations on ds005107 (N=21).](figures/fig2_sensor_geometry_ablations.png)

### 4.4 Triaxial Sensor Geometry & Axis-Partitioned Tokenization

Evaluating 10 adult participants with 192-channel coregistered triaxial QuSpin OPM recordings (Zenodo 11126593) demonstrated the impact of coincident multi-axis sensing across 10,000 subject-level bootstrap resamples:

**Table 3:** Zero-shot reconstruction PCC and 5-fold cross-validated tactile finger-stimulation (Braille) decoding balanced accuracy (right index finger versus right little finger, not Braille character recognition) across triaxial configurations under the magnetometer tag (`MAG=1`; 10 adult subjects, 84 trials/subject, Zenodo 11126593, corrected zero-based event alignment, 20,000 subject-level bootstrap resamples). Random-partition PCC averages 10 size-matched seeds within participant; random decoding uses seed 42. Decoding columns are descriptive: with roughly 17 test trials per fold they support no between-arm claim (Section 3.4).

| Array Configuration | Filtering | Channel Count | Reconstruction PCC [95% CI] | Braille Decoding BACC [95% CI] | Statistical Comparison |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Monolithic Triaxial** | Raw | 155–176 | 0.3727 [0.3406, 0.4051] | 48.88% [43.44, 52.93] | Baseline (Raw) |
| **Monolithic Triaxial** | Soft-HFC | 155–176 | 0.3457 [0.3100, 0.3808] | 49.00% [44.47, 52.54] | Baseline (Soft-HFC) |
| **Random 3-way Split (10-seed mean)** | Raw | 3 × ~55 | 0.4015 [0.3718, 0.4311] | 49.65% [44.06, 55.07] | Δ = +0.0288 vs Raw Mono (exact p = 0.0020) |
| **Random 3-way Split (10-seed mean)** | Soft-HFC | 3 × ~55 | 0.3785 [0.3457, 0.4105] | 50.40% [44.62, 55.18] | Δ = +0.0328 vs HFC Mono (exact p = 0.0020) |
| **Radial Isolation ($Z$-axis only)** | Raw | 55–60 | 0.4981 [0.4708, 0.5312] | 51.33% [46.06, 56.54] | Δ = +0.1254 vs Raw Mono (exact p = 0.0020) |
| **Tangential Only ($X/Y$)** | Raw | 100–116 | 0.4446 [0.4116, 0.4767] | 49.57% [45.82, 53.22] | Δ = +0.0719 vs Raw Mono (exact p = 0.0020) |
| **Axis-Partitioned Adapter ($Z, X, Y$)** | Raw | 155–176 | 0.5128 [0.4834, 0.5434] | 48.50% [43.82, 52.64] | **Δ = +0.1113 vs Random Raw (exact p = 0.0020)** |
| **Axis-Partitioned Adapter ($Z, X, Y$)** | Soft-HFC | 155–176 | 0.4847 [0.4508, 0.5185] | 51.03% [46.07, 55.32] | **Δ = +0.1063 vs Random HFC (exact p = 0.0020)** |

Exact paired sign-flip permutation tests across all 10 participants (84 trials per subject) demonstrated that routing 155–176 triaxial channels through a monolithic 16-query bottleneck substantially degrades waveform reconstruction. Evaluating a matched $2 \times 3$ factorial grid directly resolves the relationship between random partitioning and directional grouping without reliance on additivity assumptions:

Under matched Soft-HFC filtering ($\alpha=0.25$), partitioning the array into three size-matched arbitrary channel subsets (10-seed mean) yields $PCC = 0.3785$, a gain of $\Delta = +0.0328$ over monolithic Soft-HFC ($PCC = 0.3457$). By contrast, the axis-partitioned adapter dedicated to directional sub-arrays ($Z, X, Y$) achieves $PCC = 0.4847$, outperforming the 10-seed random control by $\Delta = +0.1063$ [95% CI: $+0.0995, +0.1134$] (exact $p = 0.0020$, 10/10 participants). In this algebraic partition of the total gain ($+0.1390$), axis-over-random accounts for 76.4% and random-over-monolithic for 23.6%.

Under matched preprocessed recordings without additional Soft-HFC, the same relationship holds: 10-seed random splitting improves reconstruction from $0.3727$ to $0.4015$ ($\Delta = +0.0288$), while the axis-partitioned adapter raises fidelity to $0.5128$, surpassing the 10-seed random control by $\Delta = +0.1113$ [95% CI: $+0.1038, +0.1203$] (exact $p = 0.0020$, 10/10 participants; 79.4% axis-over-random vs. 20.6% random-over-monolithic). Across both filtering regimes, isolating radial ($Z$) channels alone yields $PCC = 0.4981$ raw ($0.4691$ Soft-HFC): high radial fidelity can be recovered either by discarding tangential coils or, preferably, by giving each orthogonal vector component its own spatial-attention subspace.

Across the 10 independent random partition seeds (`seeds = [42, 101, ..., 109]`) with group sizes strictly matched to each participant's empirical $(|Z|, |X|, |Y|)$ channel counts, the seed-specific cohort $(\text{Axis} - \text{Random})$ contrasts are tightly concentrated ($\Delta = +0.1113 \pm 0.0050$ in Raw, range $+0.0999$ to $+0.1211$; $+0.1063 \pm 0.0051$ in Soft-HFC, range $+0.0958$ to $+0.1173$; positive in all 10 participants for every seed, exact $p = 0.0020$), so the contrast is not a seed artifact. Crossing the sensor-type tag (`MAG=1` vs. `GRAD=2`) with the partition shows the axis advantage persists under gradiometer remapping: setting the tag to `GRAD=2` yields an axis-over-random advantage of $\Delta = +0.0681 \pm 0.0049$ (Raw) and $+0.0750 \pm 0.0051$ (Soft-HFC, exact $p = 0.0020$ across all 10 seeds), with a negative paired interaction ($\Delta = -0.0431$ raw, $-0.0312$ Soft-HFC, both 10/10 negative, exact $p = 0.0020$). Directional grouping and sensor-type embedding bias therefore interact rather than act purely additively.

Three further controls address the leading alternative explanations (Supplement S4.2). First, a size-matched spatial-cluster partition (three spatially contiguous groups with the same $(|Z|, |X|, |Y|)$ sizes, mixing orientations within each group) tests whether generic within-group homogeneity explains the axis advantage. Under the magnetometer tag, spatial clustering does outperform random partitions ($0.4399$ vs. $0.4006$ raw; $\Delta = +0.0393$, exact $p = 0.0020$), so location homogeneity contributes, but the axis partition remains clearly ahead of the spatial-cluster control ($0.5128$ vs. $0.4399$; $\Delta = +0.0728$ [$+0.0647, +0.0812$], exact $p = 0.0020$ raw; $\Delta = +0.0741$, exact $p = 0.0020$ under Soft-HFC): orientation alignment, not shared location, carries the larger share of the effect. Second, a stimulus-locked endpoint measures neural rather than waveform-copying fidelity: the correlation between the reconstructed evoked response on one half of the trials and the independent target evoked response on the other half rises monotonically from monolithic ($0.0633$) through random ($0.0686$) and spatial ($0.0798$) to axis-partitioned ($0.0988$; axis vs. random $\Delta = +0.0301$, exact $p = 0.0020$; target split-half ceiling $0.2006$), with the same ordering under Soft-HFC. Per-trial normalized MSE agrees (monolithic $1.01$, i.e., worse than predicting zero, to $0.79$ axis-partitioned, raw magnetometer tag). Third, the axis-over-monolithic gain is robust to the interference-correction choice: across Soft-HFC $\alpha \in \{0.1, 0.25, 0.5\}$ and standard full HFC ($\alpha = 1.0$, rank-reducing) the gain is stable or grows ($\Delta = +0.1398$, $+0.1390$, $+0.1407$, $+0.1537$ respectively, each positive in all ten participants, exact sign-flip $p = 0.0020$, the $n = 10$ floor). A monolithic configuration with a 48-query budget cannot be constructed without retraining the tokenizer, whose 16 latent queries are pretrained weights, so the size-matched partition contrasts above, which match query budget and pass count, are the supported comparisons.

![Figure 3: Triaxial waveform reconstruction PCC and 5-fold tactile Braille-stimulation decoding balanced accuracy (index vs little finger) across array configurations on Zenodo 11126593 (N=10 adult participants).](figures/fig3_nottingham_triaxial_bottleneck.png)

### 4.5 In-Domain SQUID Control & The Sensor-Type Bias Mechanism

To verify whether foundation model transfer bottlenecks are hardware-specific rather than indicative of general model pathology, we evaluated BrainOmni on an in-domain cryogenic SQUID control (OpenNeuro `ds000117`, Wakeman & Henson, Elekta Neuromag-306 with 102 magnetometers and 204 planar gradiometers; evaluated as a within-subject 5-fold cross-validation control on `sub-01` run-01). `ds000117` is in-domain by hardware family but is not itself part of the upstream pretraining corpus (Section 3.1, Supplement S2):

**Table 4:** In-domain cryogenic SQUID baseline (`ds000117`, `sub-01`) versus on-scalp OPM transfer (`ds005107`, $N=21$ subjects).

| Hardware & Dataset | Array & Channels | Sensor Type Tag | Zero-Shot PCC | Downstream Face Decoding (Pretrained vs Ctrl A) | Sensor-Type Remapping Effect |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SQUID (`ds000117`, sub-01)** | Full Array (306 ch) | `MAG=1, GRAD=2` | 0.4177 | 61.03% vs 54.72% ± 5.99 (10 control seeds; mean Δ = +6.31%) | Native Dual-Sensor Baseline |
| **SQUID (`ds000117`, sub-01)** | Magnetometers (102 ch) | `MAG=1` | 0.4105 | -- | SQUID Magnetometer Baseline |
| **SQUID (`ds000117`, sub-01)** | Gradiometers (204 ch) | `GRAD=2` | 0.4473 | -- | SQUID Gradiometer Baseline |
| **SQUID (`ds000117`, sub-01)** | Inverse Control (102 ch Mag) | `GRAD=2` | **0.7130** | -- | **Δ = +0.3025 (+73.7% gain)** |
| **OPM (`ds005107`, N=21)** | Whole-Head (50 ch) | `MAG=1` | 0.2501 | Floor (~50%) | OPM Magnetometer Baseline |
| **OPM (`ds005107`, N=21)** | Remapped (`opm_as_grad`) | `GRAD=2` | **0.3819** | Floor (~50%) | **Δ = +0.1318 (+52.7% gain)** |

Evaluating the model within its native training domain yields two conclusions:

First, on native cryogenic SQUID recordings, the pre-trained probe reaches 61.03% ($\text{AUC} = 0.5909$) on fine-grained face-versus-scrambled classification, against randomly initialized controls drawn across ten fixed seeds: `Control A` averages 54.72% ± 5.99 ($\text{AUC} = 0.5013 \pm 0.0816$, at chance on average) and `Control B` (tokenizer only) averages 58.11% ± 2.19. The pre-trained probe exceeds the Control A mean by +6.31 points, but the per-seed margin ranges from +0.07 to +17.43 points: the best random draw effectively ties the pre-trained probe (60.96%, $\text{AUC} = 0.6015$). This is a single participant, and single random-init draws vary widely, so the in-domain advantage is suggestive rather than confirmatory: it is weak evidence that the OPM bottleneck is a cross-hardware transfer deficit rather than general model incompetence, and it should not be read as establishing that.

Second, remapping native SQUID magnetometers from `MAG=1` to `GRAD=2` increased zero-shot reconstruction correlation from $0.4105$ to $0.7130$: a $+73.7\%$ relative gain ($\Delta = +0.3025$ batch-weighted; per-trial paired $\Delta = +0.3179$ [95% across-trial CI: $+0.3130, +0.3230$], positive in 82/82 epochs) on cryogenic SQUID data itself. Extended diagnostics rule out PCC metric gaming on SQUID as well (Supplement S7): normalized MSE drops almost in half ($0.8973 \to 0.4893$, against $0.8090$ for the 204 native gradiometers), amplitude ratio moves closer to unity ($0.6614 \to 0.7348$), and reconstruction-to-target power ratio increases across every canonical band (delta $0.60 \to 0.69$, theta $0.49 \to 0.60$, alpha $0.36 \to 0.56$, beta $0.30 \to 0.43$, gamma $0.064 \to 0.068$). This mirrors the $+52.7\%$ gain observed when remapping on-scalp OPM magnetometers ($0.2501 \to 0.3819$) and confirms that `opm_as_grad` reflects an upstream sensor-type embedding bias rather than an OPM-specific anomaly, while the 102 remapped magnetometers exceeding the 204 native gradiometers also reflects a lower channel-to-query compression ratio (102 vs. 204 channels into 16 queries).

---

## 5. Discussion

Our empirical benchmark provides four primary recommendations for the design and deployment of electrophysiological foundation models across emerging sensor modalities:

**Hardware Inductive Biases in Pre-Trained Representations.** Large-scale self-supervised pre-training on cryogenic SQUID systems produces representations that reflect distant dewar geometries and the statistical dominance of planar gradiometers. When applying these models to on-scalp OPM arrays, simple remapping of categorical sensor embeddings from magnetometer to gradiometer recovers over half of the reconstruction loss without parameter fine-tuning. Transformer cross-attention is sensitive to the discrete sensor tag, and pre-training corpora should balance or parameterize sensor transfer functions explicitly.

**Tokenizer Architecture and Sequence Modeling Boundaries.** On single-trial facial stimulus attribute classification under noisy sensor-level conditions, both foundation model representations and matched random controls remain bounded near the empirical chance floor (~50%). Within this low-SNR regime, pre-trained sequence context provides no measurable advantage over tokenizer-only projections. Conversely, evaluating the model on in-domain SQUID face decoding is consistent with the masked-token Transformer backbone providing additional representation structure (+6.31% over the Control A mean and +2.92% over the Control B mean, across ten seeded random-init draws), although this rests on one participant and the best single control draw ties the pre-trained probe. Evaluating foundation models requires tasks with demonstrated single-trial signal decodability to avoid conflating task SNR ceilings with representation quality.

**Architectural Solutions for Multi-Axis Sensing.** As triaxial OPM modules become standard in wearable MEG, foundation model tokenizers must accommodate coincident vector sensing. Constraining 155–176 triaxial channels through a monolithic 16-token spatial query bottleneck induces severe cross-axis interference, with vector orthogonality accounting for ~80% of the bottleneck. Partitioning spatial attention by directional sensing axes provides an effective, modular solution that recovers fidelity while retaining complete triaxial recordings.

**Practical Utility of Compact Specialists.** On this task every arm sits at the chance floor, so no claim about relative decoding fidelity is supported. What the data do support is narrower: a 1.5k parameter convolutional network is not outperformed by a multi-million-parameter foundation model here, and the foundation model's demonstrated value in this work is zero-shot waveform reconstruction rather than downstream single-trial classification.

---

## 6. Code and Data Availability

The complete benchmark pipeline, preprocessing modules, model wrappers, and evaluation scripts are publicly available under an open-source MIT license at:  
`https://github.com/samerzumot/opm-bridge`

Upstream modifications and bug fixes identified during this evaluation have been contributed to the official BrainOmni repository (`OpenTSLab/BrainOmni#2`).

---

## References

1. OpenTSLab. BrainOmni: A Brain Foundation Model for Unified EEG and MEG Signals. *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.
2. Rier, L., Rhodes, N., et al. Tracking the neurodevelopmental trajectory of beta band oscillations with optically pumped magnetometer MEG. *eLife*, 13:RP94562, 2024.
3. Tierney, T. M., et al. Homogeneous field correction for optically pumped magnetometers. *NeuroImage*, 237:118178, 2021.
4. Lawhern, V. J., et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5):056013, 2018.
5. Boto, E., et al. Moving magnetoencephalography towards real-world applications with a wearable system. *Nature*, 555(7698):657–661, 2018.
6. Mellor, S., et al. Spatial filtering for optically pumped magnetometer MEG. *NeuroImage*, 260:119488, 2022.
7. Wakeman, D. G., & Henson, R. N. A multi-subject, multi-modal human neuroimaging dataset. *Scientific Data*, 2:150001, 2015.
