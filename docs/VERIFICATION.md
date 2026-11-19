# Data-stage implementation and verification: 2026-11-16

**2026-11-20 SNLI-VE follow-up:** [SNLI_VE_VERIFICATION.md](SNLI_VE_VERIFICATION.md)
records 253 tests (251 pass, 2 skips), all-source metadata/image audit, real
96-row preparation and the 29-row documented alias check. The raw release
fails strict image-content disjointness; this finding is retained.

**2026-11-19 research update:** [RESEARCH_VERIFICATION.md](RESEARCH_VERIFICATION.md)
records the current full suite: 227 tests, 225 passed and 2 skipped, plus a real
14-row MiRAGeNews preparation smoke. Historical stage results below are retained.

**Task 6 final integration:** [FINAL_AUDIT.md](FINAL_AUDIT.md) is authoritative:
one connected raw-Parquet-to-summary test passed in18.062s with one epoch and
one five-split evaluation pass; 105 selected regressions passed103/skipped2 in
34.673s, then seven focused final-audit tests passed in7.610s. The stage used
only tiny fixtures/synthetic tensors and actual pipeline modules, with test-only
backbone loading. Actual environment preflight and pip check each returned1;
GPU/pretrained/scientific readiness is not claimed. Exact deployment/full-data
validation steps are in STATUS. Historical stage evidence below is retained.

**Task 5, 2026-11-17:** [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) and [ABLATIONS.md](ABLATIONS.md) record the current handoff. Full suite: **102 tests in 30.314s, 100 passed, 2 skipped**; final focused evaluation after log-collision hardening: **5 passed in 15.622s**. Two examples per all five MiRAGeNews test splits and the MM test verified checkpoint/threshold restoration, direct sklearn reports before summary, IDs/probabilities/labels, common headers, provenance and collision/config rejection. Nine modes passed synthetic C2/3/4 forward/backward; active gate parameter counts match BMRGA. No real trained ablation or full benchmark metric was produced. Older stage results below remain historical.

**Task 4, 2026-11-17:** authoritative training evidence is in [TRAINING_PROTOCOL.md](TRAINING_PROTOCOL.md). Final full command `python -B -m unittest discover -s tests -v` ran **89 tests in 28.625s: 87 passed, 2 skipped**. Four train/four validation fixtures, batch2 and one epoch passed actual-entrypoint training, backward/update, tqdm, direct sklearn report, validation-only threshold, checkpoint/RNG/no-op resume and artifact recovery. Tiny units cover next-update optimizer/scheduler continuity, history append, partial weighted accumulation, stopping, AMP skip policy and strict serialization. No real-pretrained or CUDA training was claimed. Both production YAMLs retain their original full-run values; temporary artifacts were removed. Earlier statements below about unchanged engine/no training describe the historical data-stage scope only. Supplied sibling raw datasets are now present as documented in DATA_CONTRACT, while real-data protocol verification remains pending.

**Task 3, 2026-11-17:** the current mathematical handoff is [CORE_SPEC.md](CORE_SPEC.md): explicit coupled objective/gradients, stable attached Lipschitz step, feasible traces, diagnostics and independent test-only QP reference. Final full suite: **64 tests in 28.730s, 62 passed, 2 skipped**. The mathematical checks used two synthetic examples with no pretrained/data loading. Numerical and identification limits, including nonzero default-10-step stationarity and relational classifier-control capacity, remain explicit. Earlier fixed-step/read-only status below is historical.

**Task 2 completion, 2026-11-17:** see [ENCODER_COMPATIBILITY.md](ENCODER_COMPATIBILITY.md) for the current encoder/runtime changes and evidence. Final full suite: **42 tests in 26.942s, 40 passed and 2 skipped**, including two raw text/PIL examples through local processors, tiny real architectures and backward. The actual one-YAML environment CLI correctly exited 1 for installed Transformers 4.48.3 below the declared floor. Target pretrained/GPU execution remains unverified. This document's earlier statements about unchanged model/entrypoint code describe its historical data-stage scope, not the later authorized Task 2 work.

**Task 1 follow-up:** the report below records the earlier 14-test stage. The current expanded data contract and latest run are documented in [DATA_CONTRACT.md](DATA_CONTRACT.md): `python -B -m unittest discover -s tests -v` ran **26 tests in 19.825s: 25 passed, 1 conditional symlink skip**. Additional changes cover YAML dataset confinement, exact official splits, original IDs/source provenance, within-split duplicates, bounded smoke I/O, exact image resolution, archive CRC/collision checks, full batch correspondence and data-local preparation logging. `scripts/prepare_data.py` was updated in this follow-up; the older statement below about unchanged entrypoint implementation describes the earlier stage only. Model/training code remains unchanged. Real-data protocol verification remains pending.

The repository has not reached research completion. Only the first implementation stage was changed. Official raw data are absent, so D1 has **not** passed; AGENT_PROMPTS Prompt 1 requires D1 before model changes. The mathematical and engine audits are read-only evidence for later stages. No training epoch, pretrained forward/backward, benchmark metric, full-data preparation, model/dataset download, dependency installation or official split change was performed.

## Changed files and responsibilities

| Files | Change and reason |
|---|---|
| `src/bmrga/data/schema.py` | Enforce normalized integer labels, IDs, split membership, text/path types and full image decoding. Audit exact paired content and source article overlaps; make stages visible through logging/progress. |
| `src/bmrga/data/prepare.py` | Reject malformed/conflicting split records and missing/reused article IDs. Require an explicit numeric MM label mapping, retain source/selection metadata, select the configured image index, use configured archive/read settings, validate before JSONL publication and refuse existing preparation destinations before writes. |
| `src/bmrga/data/loader.py` | Validate the prepared manifest before iteration so manually supplied manifests cannot bypass the normalized contract. Existing per-item image errors still raise with identity. |
| `src/bmrga/utils/config.py` | Validate data settings, unique/safe split names, disjoint tests, source audit switches, sample limits, JPEG settings, source mapping and image-index policy. Preserve existing model/training configuration behavior for later stages. |
| `config/mirage_news.yaml`, `config/mm_health.yaml` | Add explicit preprocessing/protocol settings; retain official split lists and `max_samples_per_split: null`. MM numeric mapping stays `null` until actual source labels are audited. |
| `requirements.txt` | Documentation comments clarify FixRes versus native Siglip2/NaFlex. No dependency specifiers changed and no additional package is needed for the regression suite. |
| `tests/test_data_contract.py` | Permanent deterministic regressions with two generated records per split and automatically removed fixture directories. Actual preparation entrypoint and real local processors are exercised without downloads. |
| `README.md`, `docs/STATUS.md`, `docs/DATA_CONTRACT.md`, `docs/CORE_SPEC.md` | Document current behavior, YAML settings, evidence boundaries and unresolved gates. |
| `docs/SOURCE_AUDIT.md`, `docs/ENGINE_AUDIT.md`, `docs/GEOMETRY_AUDIT.md`, this file | Retain primary sources, actual tiny-check commands/outcomes, critical defects and precise verification limits. |

No `models/`, `engine/`, runtime or executable entrypoint implementation was edited. All four production entrypoints retain `python scripts/<name>.py config/<dataset>.yaml` with one positional YAML argument. Regression and stdin diagnostic commands are developer checks, not new production interfaces.

New keys/defaults: `reject_cross_split_source_ids` is false for MiRAGeNews and true for MM-Health; MiRAGeNews `parquet_batch_size: 32`; MM-Health `pairing_protocol: single_variant`, `raw_label_mapping: null`, `image_index: 0`, and the two official archive paths in `data.archives`. See DATA_CONTRACT for their full meaning. Existing numerical model/training hyperparameters were unchanged.

## Executed checks and actual outcomes

Commands ran from `D:\task-November\BMRGA-Net` in PowerShell, using Python 3.10.0. `-B` prevents retained repository bytecode.

Final regression command:

```powershell
python -B -m unittest discover -s tests -v
```

Actual result:

```text
Ran 14 tests in 16.817s

OK
```

Coverage: corrupt image and normalized field rejection; malformed/scalar/empty source records; split conflicts and missing split identity; duplicate record/article IDs; explicit variant/index selection; numeric source label refusal and explicit test mapping; invalid YAML; paired-content and article leakage; ZIP traversal and ambiguous basename rejection; two-row-per-split MM and named-shard MiRAGeNews preparation; no manifests on leakage; byte-preserving refusal of reruns against existing outputs; and one real local-processor DataLoader batch. The test label mapping is a fixture assertion, not a claim about MM-Health source labels.

The entrypoint regression executes this command through `subprocess.run` with its auto-cleaned fixture YAML, temporary output directory, two examples per split and no additional script arguments:

```text
<current Python interpreter> scripts/prepare_data.py <temporary fixture.yaml>
```

Actual assertions passed: return code 0, `Preprocessing COMPLETE` in logs and the test manifest exists. The fixture uses the same one-YAML interface as the shipped configurations; it does not overwrite either official YAML.

Source import, syntax and shipped-configuration verification:

```powershell
@'
from pathlib import Path
import importlib
import sys
sys.path.insert(0, 'src')
from bmrga.utils.config import read_config
modules = set()
for path in sorted(Path('src/bmrga').rglob('*.py')):
    module = '.'.join(path.relative_to('src').with_suffix('').parts)
    if module.endswith('.__init__'):
        module = module[:-9]
    importlib.import_module(module)
    modules.add(module)
for path in [*Path('src').rglob('*.py'), *Path('scripts').glob('*.py'), *Path('tests').glob('*.py')]:
    compile(path.read_text(encoding='utf8'), str(path), 'exec')
for filename in ['config/mirage_news.yaml', 'config/mm_health.yaml']:
    cfg = read_config(filename)
    assert cfg['data']['max_samples_per_split'] is None
    assert cfg['model']['geometry_mode'] == 'bmrga'
    print(filename, 'valid, full split limit null, mechanism unchanged')
print('Imported modules:', len(modules), '| all source/scripts/tests compile: PASS')
'@ | python -B -
```

Actual output:

```text
config/mirage_news.yaml valid, full split limit null, mechanism unchanged
config/mm_health.yaml valid, full split limit null, mechanism unchanged
Imported modules: 16 | all source/scripts/tests compile: PASS
```

Dependency compatibility was checked **before** runtime verification using installed distribution metadata and `packaging.Requirement` against every non-comment line in requirements. All project specifiers passed except Transformers: installed `4.48.3`, required `>=4.49,<6`. `python -m pip check` also reported existing global `mumin` versus Torch/pandas and `typer` versus Click conflicts; details and exact commands are in ENGINE_AUDIT. The data tests exercised APIs available locally; their success does not certify the intended pretrained stack. No installation was attempted while D1 remains open.

`nvidia-smi` displayed a 4 GiB NVIDIA RTX 3050, but `torch.__version__` was `2.8.0+cpu` and CUDA was unavailable. Tests used CPU. The real tokenizer and SiglipImageProcessor were constructed from local objects, not loaded with `from_pretrained`; this verifies the loader/processor contract only. The configured SigLIP 2 FixRes model uses the older `siglip` architecture, whereas native `siglip2`/NaFlex requires ordinary Transformers 4.50.0+ and is outside the adapter contract. Primary evidence is in SOURCE_AUDIT.

Read-only mathematical checks, with exact commands in GEOMETRY_AUDIT, observed:

- All 18 `C=2/3/4`, `K=2/3/4`, rank `8/16` forward/backward combinations passed on two tiny embeddings.
- Coupled analytic gradients versus finite differences: maximum error `7.69e-11`.
- Independent four-variable active-set QP reference versus sufficiently iterated PG: objective gap `5.55e-17`; the default ten-step unroll remains approximate.
- Reciprocal conditioning, per-iterate feasibility, PSD reconstruction and finite end-to-end gradients passed in the tested examples.
- A valid aligned-basis counterexample oscillated with the default fixed step, increasing the objective from `2281.76` to `11852.51` after ten updates. This is an unresolved critical numerical limitation, not a benchmark observation.

Independent code review found and led to fixes for failed-rerun overwrites and malformed source rows. Final read-only re-review found no additional blocking data-code issue **within the supported schema**; it does not validate unseen official metadata.

## Remaining work and limits

D1 requires actual raw JSON/Parquet and image membership/decoding, verified source label polarity, article identity scope, pairing policy and official counts/overlaps. Local inspections must remain at 2–4 records per split; full counts belong on the server. No source split may be invented or silently changed. MM `single_variant`/one selected image must not be advertised as full official Task 1 reproduction.

Later repairs remain necessary for solver step safety/stationarity, checkpoint threshold association, effective accumulation normalization, sample-weighted validation loss, fixed-class F1 consistency, resume/config/RNG equivalence and AMP scheduler behavior. Ablations, pretrained/GPU validation, full benchmark trials, multiple seeds and all performance claims remain unverified. These have not been silently deferred as completed gates.

Temporary fixture datasets, YAMLs, logs and output folders were removed by `TemporaryDirectory` cleanup. Repository inspection found no `.data-audit-*`, `__pycache__`, `.pytest_cache`, IDE metadata, pretrained cache or generated checkpoint/result files. `data/` and `outputs/` retained only their original directory skeletons and `.gitkeep` files. Permanent regression tests and audit documents are intentional deliverables.
