# Domain and contribution review

## Scope and initial recommendation

Reviewed the versioned main paper, supplement, factorial artifact, generated values, figures, references and current primary literature without reading earlier review reports or rerunning inference. Initial recommendation: minor revision. After the focused timing rebuttal: major revision.

## Strongest contribution

The paper provides a controlled diagnosis of BrainOmni's sensor interface under OPM hardware shift. The large FACE-DEC tag effect does not generalize to the triaxial monolithic path. Axis grouping improves historical-cache reconstruction relative to matched random grouping but does not establish a decoding benefit. This rejects a universal `OPM as GRAD` rule and motivates continuous metadata and axis-aware queries as hypotheses.

## Findings

### D1: Current MEG foundation-model context is incomplete

- Severity: Minor
- Location: Introduction
- Evidence: the framing omits current source-space MEG foundation models and the broader sensor-space versus source-space design choice.
- Remedy: add one compact positioning sentence.
- Confidence: High

### D2: `Competitive classical baseline` is broader than demonstrated

- Severity: Minor
- Location: contribution statement and derivative claims
- Evidence: one fixed handcrafted feature set with logistic regression is used; no compact learned OPM baseline is included.
- Remedy: use `task-relevant classical baseline`.
- Confidence: High

### D3: Generalization beyond BrainOmni is hypothetical

- Severity: Suggestion
- Evidence: one frozen Tiny checkpoint is evaluated.
- Remedy: preserve model-specific language in every derivative strategy document.
- Confidence: High

## Alternative explanation

Axis benefit may combine structured grouping, changed attention competition and increased effective query capacity. The matched random controls isolate more than pass count and group size, but the missing matched-query monolithic control prevents a clean mechanism decomposition.

## Timing rebuttal

The known one-sample event correction changes the readiness verdict. Disclosure alone is insufficient while decoding remains a central claim. The `sub-101` probe change of 3.47 percentage points is material relative to near-chance performance. A full corrected cohort is required. Strategically, the conclusion becomes: benchmark integrity first, adapter hypothesis second, native-model decision later.

## Strategic implication

The paper supports an adapter-first research hypothesis more than native OPM pretraining. It does not establish that adaptation improves downstream value or that native OPM pretraining is unnecessary.
