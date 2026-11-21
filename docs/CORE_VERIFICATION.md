# Reliability-aware core verification

Date: 21 November 2026. Source baseline: commit 429c0d6. All checks use CPU
synthetic tensors or schema-valid temporary fixtures. No pretrained weights or
benchmarks were downloaded. Official dataset splits and legitimate result CSVs
were not modified. Verification logs are retained deliberately as requested
deliverables; temporary datasets/checkpoints are automatically cleaned.

## Executed commands and results

Checks ran sequentially in Python, using `unittest.defaultTestLoader` with `src`
and `tests` on the module path. A stdin runner redirected actual stdout/stderr to
the named UTF-8 log; no temporary executable script is required. The actual
invocation form was `@'<runner source>'@ | python -B -` in PowerShell.

| Runner module selection | Result / log |
|---|---|
| test_reliability, test_weighted_reference, test_auxiliary_objective, test_reliability_geometry, test_geometry, test_qp_reference, test_ablations, test_fusion_controls, test_mechanism, test_reliability_config, test_research_integration | [88 tests, 32.892s; 86 passed, two CUDA skips](verification/core_final.txt) |
| test_reliability_config, test_research_integration, test_benchmark_pipeline, test_experiment_design_statistics, test_auto_batching, test_encoders_runtime | [45 tests, 66.005s; 44 passed, one CUDA skip](verification/core_integration.txt) |
| Historical exact-compatibility case, then selected test-only-CSV one-epoch training/resume case | [Both passed, 2.182s and 11.882s](verification/training_resume.txt) |

The groups contain 127 distinct test cases: 124 passed, three skipped because
CUDA is unavailable. Seven integration cases overlap the final core group; the
expanded compatibility case is another execution of an already-counted case.
A final [confidence-contract check](verification/confidence_contract.txt) reran
two counted mathematical cases after adding explicit shape/device/finiteness and
[0,1] validation for externally supplied conditional coefficients; both passed.
Exactly one end-to-end training epoch ran, with four train/four validation
examples and two batches each. Both optional auxiliary coefficients were 0.1 in
that smoke; production defaults remain zero. Research evaluation used two
examples per named split and real BMRGANet/geometry with test-only encoders.
No smoke score is presented as a benchmark result.

Individual permanent modules can be reproduced without the stdin runner:

```bash
python -B -m unittest discover -s tests -p test_reliability_geometry.py -v
```

```bash
python -B -m unittest discover -s tests -p test_weighted_reference.py -v
```

```bash
python -B -m unittest discover -s tests -p test_auxiliary_objective.py -v
```

The final core runner itself was:

```python
import contextlib, sys, unittest
from pathlib import Path
root = Path.cwd()
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(root / 'tests'))
modules = ['test_reliability', 'test_weighted_reference',
           'test_auxiliary_objective', 'test_reliability_geometry',
           'test_geometry', 'test_qp_reference', 'test_ablations',
           'test_fusion_controls', 'test_mechanism',
           'test_reliability_config', 'test_research_integration']
with (root / 'docs/verification/core_final.txt').open('w', encoding='utf8') as log:
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
```

Do not run every historical integration test repeatedly: several independently
perform their own epoch. The selected training case above is the only such epoch
executed for this redesign.

## Actual numerical witnesses

The revised objective is independently re-expressed in the tests rather than
reusing the production gradient. Maximum conditional derivative error was
1.755e-10. FP32 unrolled input finite-difference errors were 1.071e-5 and 1.289e-5
for requested caps 0.012 and 1.0. All retained iterates received finite gradients,
remained inside their boxes and descended under the declared step policy.
The tiny four-variable reference comparison used 1,200 FP64 projected updates
as a mathematical test, not a training budget; maximum objective gap was
6.939e-18. No arbitrary convergence curve was generated.

The compatibility test loads the original geometry implementation from Git
429c0d6 **in memory**, then compares strict state dictionaries and exact predictions
on both archived configurations and all nine geometry modes. A shallow clone
without that object explicitly skips this comparison; it never downloads history
or substitutes a fabricated reference. A full local clone passed.

Adaptive research capture was tested with two maximum steps: normal Full and
mechanism interventions share the adaptive policy, base is zero-step, and explicit
solver sweeps/reference remain separately labeled. Reference output records its
actual numerical optimizer iterations. Sensitivity plans use effective revised
coefficients. Artifact tampering still prevents checkpoint retirement.

The initial [geometry regression log](verification/geometry_regressions.txt)
contains one fixture failure: changing only the old scalar radius no longer makes
confidence-conditioned budgets zero. The fixture now sets both rho endpoints to
zero, and [all 40 regressions passed](verification/geometry_regressions_final.txt).
The initial [component checks](verification/core_components.txt) and
[revised mathematical checks](verification/reliability_geometry.txt) are retained
with their original scopes; later final checks supersede them.

## Dependencies, limitations and deployment gates

[Environment metadata](verification/environment.txt) records Python 3.10.0,
PyTorch 2.8.0 CPU, SciPy 1.15.2 and the existing package versions. Transformers
4.48.3 is below the declared >=4.49,<5 production range and gdown is missing.
No dependencies were installed. All new production imports are covered by the
existing requirements. In-memory compilation covered 99 Python files; the
[package import audit](verification/imports.txt) loaded all modules without
constructing a model or downloading pretrained files.

GPU/BF16/Blackwell behavior, actual peak VRAM, real pretrained compatibility,
full-data convergence and discriminative benefit remain unverified. Entropy can
be overconfident and wrong; a soft drift penalty need not preserve predictions.
The small reference agreement does not establish convergence of every trained
ten-step problem. See [RELIABILITY_GEOMETRY.md](RELIABILITY_GEOMETRY.md) for the
objective, guarantees and remaining scientific risks.

The actual dataset and encoder sections of both canonical YAMLs remain equal to
the baseline. Archived base configurations equal all original nine sections.
Existing supplied result hashes remain:

- summary.csv: `25dc9df9c849940c8d38b0fe5872a311dcbd0b784d0e7ee1d79ac9868e9e7c94`
- aggregate.csv: `2acd15c4db11596ecabd2336aeade4c48963c0cb6f0c3e3438e4484efcc3d3d7`
