# Sequential agent handoff prompts (copy/paste, one at a time)

**Current objective:** canonical YAMLs select discriminative utility-driven
geometry. Read `docs/DISCRIMINATIVE_PROTOCOL.md` and the active section of
`docs/CORE_SPEC.md` before applying historical prompts below. Preserve archived
alignment results as historical. The new CE surrogate is not a QP; CAR uses a
held-out official-train role; oracle labels are validation diagnostics only.
Do not add permanent smoke scripts/datasets, version-suffixed implementation
copies, or claims that synthetic checks establish benchmark improvements.

**Agent operating rules for ALL prompts:** Read `README.md`, all `docs/*.md`, both dataset YAML files, `src/bmrga/` and `scripts/` before modification. Preserve `python scripts/<name>.py config/<dataset>.yaml` for benchmark entrypoints. Preserve the explicitly requested zero-argument raw acquisition helper `python3 data_unzip.py`, which reads `config/data_download.yaml`; importing it must not download data. No giant monolithic files, no stub/pass/empty modules, no graph/GNN/LLM, no benchmark-derived mechanism claims, no test-label leakage. Every code change requires exact import/call-site integration, relevant synthetic smoke check with <=4 samples per split, proof of test result, and cleanup of all temporary smoke/test folders and `.idea/` / `__pycache__`. Do not download/run full benchmarks on local GPU. Retain YAML as the sole source of hyperparameters and paths.

## PROMPT 1 — Audit raw dataset adapters, enforce official protocols

> Act as a multimodal data-engineering auditor. Inspect `src/bmrga/data/prepare.py`, `schema.py`, `loader.py`, `config/*.yaml` and `docs/DATA_CONTRACT.md`. Use real source examples of MiRAGeNews and MM-Health once raw datasets are available. Confirm official split keys/labels and exact image pairing. Correct only the dataset adapters and YAML with no guessed test labels, no split leakage, and no silent skips. MM-Health Task 1 original/AI pairing must explicitly match the chosen study protocol; preserve article IDs and document any article-level duplicates. Audit full counts in a *separate server run*, not on local. Verify 2-4 sample smoke per split and remove temporary files. Update DATA_CONTRACT.md with evidence and any unresolved mismatches. Do not proceed to model changes until D1 gate passes.

## PROMPT 2 — Transformers and hardware compatibility

> Focus only on `models/encoders.py`, `data/loader.py`, `engine/runner.py`, and environment dependency constraints. Validate the intended SigLIP2 and DeBERTa AutoModel output contracts using the actual installed Transformers version, with fallbacks that are correct—not catch-all silent failures. Test pretrained forward/backward for <=2 batches on GPU if available; check BF16 encoders + FP32 geometry, gradient checkpointing, tokenizer/image processor, Dataloader pinned memory and worker auto settings, optimizer and scheduler resume correctness. Benchmark num_workers=4,8,12,16 only on the rented GPU with matching tiny data; record throughput/peak VRAM. Fix version-specific code and README accordingly. Never install packages interactively mid-training; change requirements.txt and reinstall once before smoke. Do not alter geometric mechanism.

## PROMPT 3 — Mathematical BMRGA core audit (highest priority)

> Read `docs/CORE_SPEC.md` and rigorously audit `models/geometry.py`. Derive the per-sample coupled objective and each analytic gradient. Check shapes for C=2/3/4, K=2/3/4, r=8/16, preserving PSD and exact box constraints. Verify gradient by autograd/finite differences on random vectors, check solver convergence/stationarity with step-size sweeps; compare at tiny dimensions against an independent exact CPU convex QP reference. Add an OPTIONAL exact solver backend only if mathematically consistent and measured as practical; keep the default GPU-friendly backend, and never describe approximate unrolling as an exact QP. Test cross-conditioning both ways: perturb text and verify impact on visual geometry and vice versa. Do not add attention/GNN/LLM. Report how binary single-label C=2 avoids—or still suffers—collapse to score modulation. Update CORE_SPEC with formal correctness and diagnostic limitations. Run <=4 sample smoke and delete temporary artifacts.

## PROMPT 4 — Eliminate degeneracy and establish scientific novelty boundary

> Carefully examine conditional metric learning, hypernetworks, bilinear fusion, low-rank Mahalanobis learning, dynamic prototypes, margin regularization, constrained multi-modal optimization, and HERI. Determine whether BMRGA's learned R/b operator can memorize the decision (classifier bypass) or the metrics merely rescale logits. Implement *controlled ablation modes* (same encoders, input, train budget, output) for static metric, independent directional modulation, w/o relation, w/o preservation, and matched-parameter conditional gating. Do not invent a new architecture just for leaderboard gains. Implement diagnostics of per-sample metric change, class-neighborhood ranking, preserved-margin violations and gradient flow. Update YAML to toggle ablations and docs with a specific novelty-risk matrix. Do NOT label the resulting method novel unless it survives prior art and ablations.

## PROMPT 5 — Training / threshold / evaluation rigor

> Audit all `engine/*.py`, `scripts/*.py`, config and I/O. Every train epoch MUST directly call and print `sklearn.metrics.classification_report(y_true,y_pred,...)`; every test split MUST call/print it BEFORE writing `summary.csv`. Binary threshold selected ONLY on validation, persisted in best checkpoint, never tuned with test. Check early stopping metric and resume; history append on resume, no checkpoint selection leakage; train loss weighted by classes if config. Validate all progress stages use tqdm or explicit stage logging; unknown/corrupted image must raise. For 3/4 class switch thresholds off and show sklearn report. Generate predictions, summary.csv, confusion matrix in standardized reproducible columns; add calibration split support if repeated validation threshold search causes overfitting. Prove on 2-4 sample manifests; clean temporary smoke data.

## PROMPT 6 — GPU profiling, scaling and reproducible experiment suite

> On the Vast.ai 48GB or up to 96GB GPU, run small feature-complete smoke first. Profile peak memory, per-step time, solver fraction of training time, CPU utilization and data-loader throughput; adjust YAML batch size, gradient accumulation, workers, image sizes, pin_memory and checkpointing, not hardcoded script constants. Make <=4 sample local tests; full benchmark trials only after gates D1-D5 are signed off. Freeze dataset fingerprints, seed list, package versions, trained checkpoints and threshold rules. Conduct >=3 independent full runs for each selected benchmark and mechanistic ablation, exact comparable backbone/compute settings. Update docs/STATUS.md and record source of each claim. Leave project clean and zip-ready with no smoke scripts, caches or IDE files.

## Contract for agent final handoff

For each prompt, the agent must return: changed files, their responsibilities, new config keys and defaults, exact Python command(s), smoke checks executed and result, any discovered scientific risks, and proof that source imports/entrypoints still connect. Do not claim full-data training/testing if only unit smoke checks ran.
