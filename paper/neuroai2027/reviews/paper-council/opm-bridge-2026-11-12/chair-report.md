# Paper council chair report

## Corrected cohort addendum, 2026-11-13

The 2026-11-12 verdict below is retained as the historical decision at that review date. The full corrected Nottingham run is now complete. Its manifest records the corrected event convention, hashes for ten caches and QC sidecars, source files, code, environment and BrainOmni checkpoint. All ten participant checkpoints match the final result. The paper figure, tables, macros and four-page main PDF were regenerated from the corrected result, and `audit/verify.py` passes with that source.

**Revised numerical verdict:** the event-timing blocker PC-1 is closed for the triaxial factorial. Axis-minus-size-matched-random reconstruction remains positive for every participant and every one of ten seeds in all four conditions, 400 of 400 comparisons. Corrected cohort means are `+0.1113` raw MAG, `+0.0681` raw GRAD, `+0.1063` Soft-HFC MAG and `+0.0750` Soft-HFC GRAD PCC. The negative grouping-by-tag interaction remains positive evidence of configuration dependence. The full-array pretrained probe intervals still include chance, and the eight paired probe contrast intervals still include zero.

The raw classical decoding bootstrap interval now excludes 50 percent: mean `53.78%`, interval `[50.43%, 56.81%]`. Its exact participant sign-flip test against chance is `p=0.0625`. Soft-HFC is `54.61%`, interval `[51.04%, 57.89%]`, exact `p=0.0410`. These correlated exploratory comparisons are unadjusted and do not establish a robust downstream advantage. The manuscript now distinguishes the interval claim from a significance claim.

PC-2 is substantially improved by the completed manifest and file-level hashes; no complete archive-container hash is recorded. PC-3 is repaired for Nottingham: public raw recordings were replayed through corrected preprocessing and model evaluation. FACE-DEC and SQUID were outside this correction. PC-7 was repaired by centering internal absolute decoding sign tests on 50 percent chance. PC-4 through PC-6 and PC-8 through PC-9 remain editorial, methods or author-controlled items as described below. The numerical paper is now reviewable, but submission readiness still requires those remaining items and author disclosures.

**NeuroGenis decision:** benchmark integrity is now established for this narrow triaxial test. An axis-aware adapter and controlled low-label benchmark remain the next experiment. The evidence does not establish that native OPM pretraining is needed or that reconstruction gains improve decoding. The strategic order is now corrected benchmark, adapter comparison, then native-model decision.

## Verdict

**Not ready in its current numerical form.**

The manuscript is internally consistent and its narrow interface-diagnosis contribution is valuable. However, every triaxial factorial and decoding result was produced from caches created before a known one-sample event-index correction. A corrected replay exists for only one of ten participants. That replay preserved the direction of the reconstruction effect but changed one probe accuracy by 3.47 percentage points. The full-cohort estimates, confidence intervals, permutation tests, interaction, and decoding conclusion therefore remain unresolved.

The preferred repair is a corrected full-cohort rerun. If that cannot be completed, the affected exact claims must be removed and the paper reframed as preliminary sensitivity evidence. Adding a limitation while retaining the current exact triaxial claims is insufficient.

## Scope

- Review date: 2026-11-12
- Target: AAAI-27 NeuroAI workshop, four-page non-archival short paper
- Main source: `short_paper.tex`, SHA-256 `7847584ee5066e850abfe90933f1b8e7d76a5c7b85373a5d780f1b5b3f5a967b`
- Supplement: SHA-256 `5d7b609493c0b94085ba261a231aab508009ebb249f188957921fe4897f08a0f`
- Factorial artifact: SHA-256 `015e7275e8fafbf24abf007a64c92fde3af7855d6066e83ac07e7f8ad7a6706a`
- Five independent first-pass roles: domain and contribution, methods and statistics, reproducibility and numerical integrity, claims and disclosure, reader and editorial
- One focused rebuttal round resolved the initial readiness disagreement
- `audit/verify.py` passed and recomputed the saved-output arithmetic, generated macros, figure sidecar, tables, intervals and tests
- No full model rerun or full-cohort raw replay was performed by the council

## Supported contribution

The paper diagnoses the sensor interface of one frozen BrainOmni checkpoint under OPM hardware shift.

Supported by the saved outputs:

1. On FACE-DEC, changing only the categorical sensor tag changes processed-waveform reconstruction by `+0.1318 PCC` in 21 of 21 participants.
2. That tag effect is configuration-dependent and is not present in the triaxial monolithic point estimates.
3. In the historical-cache triaxial factorial, axis grouping outperforms exactly size-matched random grouping under both tags and both filtering regimes, across ten random partitions.
4. The paper correctly distinguishes processed-input reconstruction from neural information and does not interpret nonsignificant decoding as equivalence.

The paper does not establish that an OPM-native foundation model is necessary, that pretraining improves OPM label efficiency, that axis grouping improves neural information, or that BrainOmni generally fails on OPM.

## Issue ledger

### PC-1: Known event-index correction is absent from the cohort results

- Severity: Blocker for the current exact numerical claims
- Source roles: Methods, numerical integrity, claims; confirmed after rebuttal by domain and editorial
- Location: triaxial Data, Results, decoding, Discussion and Conclusion
- Evidence: Zenodo event samples are one-based. Historical caches did not subtract one before slicing, shifting epochs by 0.833 ms. The parser is now corrected. Only `sub-101` has been replayed under the corrected interpretation.
- Consequence: exact full-cohort triaxial estimates and decoding conclusions do not reflect the corrected data interpretation.
- Confidence: High
- Remedy: rebuild corrected caches for all ten adults, rerun the complete tag by filter by partition factorial, ten random seeds and decoding arms, then regenerate every result artifact and narrative claim.
- Closure: all triaxial values trace to corrected caches with timing convention and hashes recorded, and the verifier passes against the new outputs.

### PC-2: End-to-end provenance remains incomplete

- Severity: Major
- Source role: Numerical integrity
- Evidence: Git history links code and result artifacts, and the checkpoint revision is pinned in code. The result artifact lacks the code commit, checkpoint file hash, environment and device, participant cache hashes, raw source hashes and timing convention.
- Consequence: saved-output arithmetic is verifiable, but complete raw-data-to-result provenance is not.
- Confidence: Medium
- Remedy: emit a machine-readable run manifest from the corrected run.
- Closure: a fresh run records all listed provenance fields and a bounded replay reproduces recorded outputs.

### PC-3: Raw replay is described inaccurately

- Severity: Minor
- Source roles: Numerical integrity and claims
- Evidence: representative raw replay was completed for FACE-DEC and Nottingham `sub-101`. Corrected full-cohort replay remains incomplete.
- Remedy: state the exact completed and missing replay scope.

### PC-4: FACE-DEC trial sampling is incompletely specified

- Severity: Minor
- Source role: Methods
- Evidence: reconstruction uses the first 64 cached trials per participant. The manuscript does not state the limit or ordering rule.
- Remedy: report the 64-trial cap and deterministic selection rule.

### PC-5: Statistical intervals condition on fixed pipeline outputs

- Severity: Minor
- Source role: Methods
- Evidence: participant bootstrap intervals do not include uncertainty from preprocessing, model inference, split choice or checkpoint choice.
- Remedy: define the conditioning explicitly.

### PC-6: Baseline wording is broader than demonstrated

- Severity: Minor
- Source roles: Domain, claims and editorial
- Evidence: the paper uses one handcrafted classical comparator and random initialization, not a compact learned OPM baseline or broad task-specific benchmark set.
- Remedy: replace `competitive classical baseline` with `task-relevant classical baseline` or name the actual arms.

### PC-7: Absolute decoding p-values in the internal audit use the wrong null

- Severity: Minor, audit artifact only
- Source role: Numerical integrity
- Evidence: the generic audit statistic tests decoding percentages against zero rather than 50 percent. The manuscript does not use these p-values.
- Remedy: center absolute accuracy on chance or omit those fields.

### PC-8: Current MEG foundation-model context is incomplete

- Severity: Minor
- Source roles: Domain and claims
- Evidence: the introduction does not position the sensor-interface contribution relative to current source-space MEG foundation models.
- Remedy: add one sentence locating this diagnostic among sensor-space, source-space and native-MEG strategies.

### PC-9: Required author disclosures remain evidence requests

- Severity: Evidence request
- Source role: Claims
- Evidence: secondary-use conditions, funding, conflicts and applicable AI-assistance disclosure require author confirmation and venue-form checking.

## Disagreements and resolution

The domain and editorial reviewers initially recommended minor revision because their first-pass packets did not surface the known timing correction. Methods, numerical integrity and claims independently identified it as material. After receiving the exact correction and one-participant sensitivity evidence, editorial changed to not ready and domain changed to major revision. All five roles agree that a full corrected cohort rerun is the preferred closure.

The council distinguishes two endpoints. The corrected one-participant reconstruction change was small relative to the historical axis advantage, so the reconstruction direction may survive. The 3.47 percentage-point probe change is material in a near-chance decoding study. Neither observation can establish a cohort result.

## Minimum revision plan

1. Rebuild corrected Nottingham caches for all ten adults.
2. Rerun all factorial reconstruction and decoding arms with recorded provenance.
3. Regenerate macros, tables, figures, supplement and audit artifacts.
4. Reassess every triaxial, interaction and decoding sentence against the corrected outputs.
5. Report FACE-DEC trial sampling and conditional uncertainty.
6. Narrow baseline wording and the classical chance statement.
7. Add current MEG foundation-model context.
8. Confirm author-controlled disclosures and venue fields.

## Strategic adjudication for NeuroGenis

The prior council should be revised as follows:

1. **Benchmark integrity comes first.** The company cannot use historical-cache triaxial or decoding results as validated strategic evidence until the corrected cohort is complete.
2. **The adapter path is the leading hypothesis, not yet a validated product direction.** The paper identifies configuration-dependent interface brittleness and a plausible axis-aware intervention.
3. **Do not use a universal OPM-to-GRAD remapping rule.** The tag effect disappears on the triaxial monolithic path and interacts with grouping.
4. **Do not use the current decoding result to argue that pretraining is useless or that reconstruction lacks downstream value.** The corrected sensitivity result shows this endpoint can move materially.
5. **Native OPM pretraining remains untested.** It should earn priority only by beating broader-MEG adaptation, source-space transfer, scratch and compact models on corrected, informative low-label learning curves and an external OPM configuration.

The revised order is:

**benchmark integrity first, adapter hypothesis second, native-model decision later.**

## Verification limits

The council read code, sources, saved artifacts, generated tables, the timing audit and current manuscript. The verifier passed. No expensive model run, full corrected cohort replay, external site validation or artifact-robust neural endpoint was executed. Passing the verifier establishes internal consistency with the historical saved outputs, not correctness of the historical event interpretation.
