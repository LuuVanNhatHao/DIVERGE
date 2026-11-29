# Discriminative utility-driven BMRGA

Canonical YAMLs now select `geometry.objective: discriminative_utility`. This is
an implemented research hypothesis, **not a measured improvement**. Alignment
geometry/configurations and existing result CSVs remain historical references;
reproducing their source identity requires the original checkout/environment.
They are never relabeled as results of this objective.

## Model and inference

DeBERTa-v3, SigLIP 2, 256-dimensional projections, rank-16 metrics and class
sub-prototypes are retained. `models/discriminative.py` reuses the existing
shared `models/metric.py` PSD, anchor and softmin primitives without instantiating affine R.
`models/evidence.py` implements JDE and correctness-aware reliability (CAR).
There is no graph, generative model, external evidence or new encoder.

Features comprise normalized embeddings, their difference/product, unimodal
probabilities/disagreement, prototype distances, normalized entropy and probability
margins. JDE receives class CE. CAR receives **detached** features and BCE targets
`argmax(base_unimodal_logits)==label`, rather than correctness of a tuned binary
rule. Neither model forward accepts labels. Explicit evidence/reliability
overrides exist for validation-only oracle diagnostics; tests never supply them.

Full's final prediction is the sum of the two **exact adapted prototype logits**.
JDE supplies the inner target only. The mandatory `jde_only` baseline deliberately
classifies directly from its evidence head. See [CORE_SPEC.md](CORE_SPEC.md).

## Roles and staged supervision

The official manifests, IDs and split memberships do not change. Inside official
train, exact image-byte groups share one immutable, seeded role even when texts
differ. Group-majority labels stratify assignment; both roles must contain every
class. Full IDs/image/pair hashes are locked at YAML `partition_file`. A conflicting
lock fails rather than silently repartitioning. This is not a perceptual duplicate
or semantic leakage audit. Default calibration fraction 0.2 and partition seed 7
are shared across methods/seeds. Base fitting therefore uses approximately 80%
of official train; disclose this role protocol explicitly.

| Stage | Maximum epochs | Trainable parameters | Training labels |
|---|---:|---|---|
| Base | 4 | Encoders, projections, prototypes, base metrics | train/fit |
| Evidence | 2 | JDE; separate CAR-only pass, frozen base | JDE: fit; CAR: calibration |
| Frozen utility | 0 | None; a diagnostic, not an empty training epoch | validation metrics only |
| Joint | 6 | Base/JDE; separate CAR-only refit after each epoch | main: fit; CAR: calibration |

CAR passes freeze base/JDE and evaluate encoders deterministically. During main
fitting CAR is frozen and its features detached. Correctness targets are recomputed
after base updates. Calibration samples never contribute base/JDE gradients.
Static has no unused head: its evidence-stage budget refines prototypes/base with
encoders frozen. All controls have the same backbone-gradient epoch limits and
data-role policy. CAR adds calibration forwards/head updates; this is measured
overhead, **not identical FLOPs or total optimizer-update counts**.

Base uses `CE(base)+eta_modality*(CE(text_base)+CE(vision_base))`. Evidence uses
`eta_evidence*CE(JDE)` plus a separate held-out CAR BCE. Joint main fitting uses
`CE(final)+eta_base*CE(base)+eta_modality*sum(CE(unimodal_base))+eta_evidence*CE(JDE)`.
Optional per-sample `eta_utility*relu(CE(final)-stop_gradient(CE(base)))` defaults
to zero. Enabling it adds a single-seed `without_utility` comparison. Class-weight
denominators and unequal accumulation windows remain correct; CAR uses a sample
denominator. CAR's loss is optimized only on its separate role.

Each stage uses the common trainer with a fresh optimizer/scheduler. Model-only
handoffs validate source, seed, model, role/data identities, loss declarations and
selected `best.pt` hash. Handoff is distinct from epoch-boundary resume, which
restores optimizer/scheduler/scaler/RNG/history/patience and both main/CAR update
counts. Patience is 3 per stage, at most 12 training epochs across a complete run.
CAR uses its own parameter group at a constant positive stage head LR. The cosine
scheduler advances only on main fit updates, so CAR/no-CAR controls share the
same backbone LR trajectory. Optimizer, main-scheduler and CAR counters are
saved and checked independently.
Every validation epoch and final test split prints sklearn's direct report.
Threshold/checkpoint selection uses validation only. Frozen diagnostics lock the
**base checkpoint's threshold**; final tests lock the final checkpoint's threshold.
Named 0.5 controls are diagnostic and never select a test operating point.

## Gated execution

Run `python scripts/run.py config/<dataset>.yaml`. The shipped phase is **all**:
completed stages/diagnostics are reused and subsequent phases continue automatically
when validation gates pass. The phase may also select an intentional endpoint:

1. `oracle`: train base and diagnose oracle evidence/reliability, enlarged trust
   boxes and threshold controls on validation only.
2. `reliability`: after the oracle gate, fit CAR/JDE and compare correctness AUROC
   and Brier against entropy. Single-class correctness AUROC is unavailable and
   cannot pass the gate.
3. `utility`: after reliability passes, assess frozen correction utility. The
   same cached capture serves reliability and utility, without duplicate encoders.
4. `comparison` or `all`: execute the registered controls after all three gates.
5. `summarize`: verify existing results without models/data; paper-table export
   renders measured CSV/LaTeX/DOCX with attributable, immutable revisions.

Only validation gates control progression; test scores never change the run
schedule. Gains must be strictly positive. Validation ceilings and unavailable correctness
AUROC are reported explicitly; never use test to resolve them. A STOP is
insufficient evidence, not an architecture impossibility
proof. Up to four validation base errors also receive independently optimized
expanded-oracle surrogate references and exact final classification checks.
Reference-subset evidence is identified separately from full validation PGD.
Failures can reflect regularization, linearization or convergence, not capacity.

The full plan has **28 final runs**, not 41/125: Full, static, independent, gating
and mandatory JDE-only each use `[7,13,42,44,46]`; no-CAR, no-preservation and
displacement-matched gating use seed 42. Pilot base/evidence stages are reused
by seed-42 Full. Phase `all` reaches this plan after validation gates; explicitly
selecting `oracle` ends after that diagnostic. A0 is an
attributed historical reference, not relabeled/retrained alignment results.
Scientific settings/source are immutable within a namespace. Phase, rendering,
historical-reference location and retention may change without altering training.

Full and gating have exactly the same evidence/CAR parameters. Gating uses a
fixed dense readout of the evidence hidden state/logits and CAR outputs followed
by tanh and box projection. There is no trainable padding. This is one specified
matched-capacity gate, not all hypernetworks. Independent has separate CE
residuals with the other metric at base. Single-direction interventions fix the
other metric **during** the solve. All final geometric scores remain exact.

Displacement matching fits a scalar on validation against same-seed Full evidence
**before each joint validation and threshold selection**. Source/protocol/seed,
sample IDs and Full checkpoint are bound. `outside_tolerance` is explicitly an
unsuccessful match, never a successfully matched control.

## Artifacts, retention and interpretation

Test `summary.csv` has only test results; training history is JSON/checkpoints.
Evaluation preserves IDs, labels, probabilities, threshold/checkpoint details and
all official test splits. Diagnostics include within-checkpoint transitions,
CAR/entropy quality, uniform/mean/shuffled evidence, independent/one-way ablations,
solver sweeps, linearization errors and FP64 SciPy reference cases. Mean evidence
is learned from **validation** only; shuffling covers the whole split. Oracle rows
are permanently diagnostic and excluded from method performance tables.

After complete, hash-verified test CSVs and validation references exist, default
cleanup removes final best/last and handed-off stage checkpoints. Unfinished work
keeps last/best. Durable retirement/dependency receipts precede deletion. JSON
histories, thresholds, validation references and scientific outputs remain.
Downstream matching needs Full's retained evidence, not its large weights.
Disable cleanup before running if weights are needed for future experiments;
CSVs cannot reconstruct them. User data, model caches and historical outputs are
never cleanup targets. Interrupted evaluation directories are preserved before
retry. Completed results are never silently overwritten or mixed.

MiRAGeNews is development-exposed. 92% OOD MF1, 88% fake recall, 85% DALL-E fake
recall, +1.5 pp adaptation gain and beneficial/harmful ratio 3 are **targets, not
measurements**. Paired Full-minus-static/gating/JDE-only/independent contrasts use
Holm only for a complete prespecified family. Small-n seed inference and sample
uncertainty differ. No artifact certifies novelty, absence of data leakage or
publication readiness. Independent replication/literature verification remain.

Optional `evaluation.discriminative.robustness` reuses deterministic raw token/
image degradation with unchanged IDs/labels, fixed thresholds and direct reports.
It is shipped disabled and is not claimed as measured. Shared YAML-configured
train/validation/test locks bind all seeds, and validation references verify the
checkpoint's exact validation fingerprint before capture.
