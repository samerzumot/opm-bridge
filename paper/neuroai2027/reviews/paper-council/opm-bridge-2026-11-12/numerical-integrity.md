# Reproducibility and numerical integrity review

## Recommendation

Not ready.

## Supported saved-output results

The strongest historical-cache result is axis grouping relative to matched random grouping:

- Raw MAG: `+0.1120`, 10/10 participants
- Soft-HFC MAG: `+0.1071`, 10/10
- Raw GRAD: `+0.0688`, 10/10
- Soft-HFC GRAD: `+0.0745`, 10/10

`audit/verify.py` passed. It recomputes 560 trial-record summaries, paired contrasts, bootstrap intervals, sign-flip tests, figure sidecar, generated tables, seed sensitivity and weighting scope.

## Findings

### RNI-1: Central triaxial results use a known incorrect event index

- Severity: Major
- Confidence: High
- Evidence: historical caches place epochs 0.833 ms late. Only `sub-101` has corrected replay evidence.
- Remedy: corrected full-cohort rerun and complete regeneration.

### RNI-2: End-to-end provenance is incomplete

- Severity: Major
- Confidence: Medium
- Missing fields: Git commit, checkpoint file hash, package environment, device, source and cache hashes, and event convention.
- Remedy: machine-readable run manifest.

### RNI-3: Raw replay wording is inaccurate

- Severity: Minor
- Confidence: High
- Evidence: representative replay exists; corrected full-cohort replay does not.

### RNI-4: Internal absolute decoding p-values use zero rather than chance

- Severity: Minor, audit artifact only
- Confidence: High
- Consequence: manuscript unaffected because it does not use those fields.
- Remedy: center absolute accuracy on 50 percent or omit the fields.

## Strategic implication

The paper supports an OPM-aware interface and benchmark hypothesis, not an OPM-native foundation-model advantage. Provenance-controlled benchmarking is itself the first strategic asset.
