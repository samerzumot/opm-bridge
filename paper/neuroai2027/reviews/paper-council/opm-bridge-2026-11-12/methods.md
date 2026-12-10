# Methods and statistics review

## Recommendation

Major revision.

## Strengths

Participants are the sampling unit; seeds are averaged within participant; exact sign-flip resolution is explained; multiplicity is labeled exploratory; nonsignificant decoding is not called equivalence; filtering is held constant within contrasts; the missing matched-query control is disclosed; reconstruction is limited to processed-input fidelity.

## Findings

### M1: Known event-index correction is not disclosed or propagated

- Severity: Major
- Confidence: High
- Evidence: the Zenodo `sample` field is one-based. The saved cohort caches predate the correction. A corrected replay on `sub-101` changed the axis reconstruction advantage by `-0.002862` and monolithic probe accuracy by `+3.47` percentage points.
- Consequence: full-cohort factorial and decoding inference remain conditional on legacy timing.
- Remedy: rerun the corrected cohort or explicitly remove and reframe affected claims.
- Closure: corrected cohort outputs and regenerated artifacts.

### M2: FACE-DEC sampling is incompletely specified

- Severity: Minor
- Confidence: High
- Evidence: the first 64 cached trials per participant are used.
- Remedy: state the trial cap and ordering rule.

### M3: Uncertainty is conditional on fixed saved outputs

- Severity: Minor
- Confidence: High
- Remedy: state that participant bootstrap intervals exclude preprocessing, inference, split and checkpoint uncertainty.

## Strategic interpretation

Supported: model interfaces can be brittle under OPM hardware changes; metadata and grouping materially affect reconstruction; axis-aware adaptation is worth testing; benchmark and adapter design are differentiated assets.

Unsupported: native OPM pretraining is necessary; pretraining improves label efficiency; axis grouping improves neural information; transfer holds across sites, vendors or tasks; a foundation model beats compact models.

The decisive experiment compares native pretraining, broader-MEG adaptation, source-space transfer, scratch and compact baselines on corrected low-label learning curves and an untouched external configuration.
