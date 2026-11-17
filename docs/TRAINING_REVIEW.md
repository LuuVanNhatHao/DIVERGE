# Task 4: epoch-boundary resume design review

Audit date: 2026-11-17. This is read-only design/reproduction evidence for the
training-engine work. It does not claim that the final rewritten runner or a full
GPU training experiment has passed. No production source was edited by this
review, and no encoder, dataset, download, installation or training epoch was
used. The main Task 4 handoff should identify the implementation and smoke tests
which actually passed.

## Required state and protocol invariants

1. Save the threshold calibrated on the validation predictions of the **same
   model weights** in each checkpoint. `last.pt` needs its current threshold;
   `best_threshold`/`best_epoch` are separate bookkeeping fields. A best epoch's
   threshold must not accompany unrelated last-epoch weights.
2. Resume from a completed epoch, after all accumulated gradients have been
   applied or explicitly skipped and gradients are zeroed. Save model,
   optimizer, scheduler, scaler, completed epoch number, successful optimizer
   update count, threshold and early-stop state together.
3. Preserve the original scheduler horizon. LambdaLR serializes its counters and
   rates, **not the Python closure's `total_steps` or warmup policy**. Changing
   planned epochs, batch count, accumulation, dataset length or warmup after
   loading its state silently changes subsequent learning rates.
4. Compare saved scientific/runtime configuration and train/validation identity
   before overwriting snapshots/history or restoring weights. Ignore only an
   explicitly documented set of nonsemantic keys such as the resume flag.
   Device/AMP/fused-optimizer changes do not justify an exact-continuity claim.
5. Reconstruct processors/model/optimizer/loaders first; then restore Python,
   NumPy, CPU Torch and applicable CUDA RNG **last**. Constructor random draws
   must not occur after restored training RNG unless intentionally reproduced.
6. Isolate sampler and worker-seed generators from model/global RNG. An
   epoch-derived shuffle seed makes the next epoch's order independent of
   persistent DataLoader iterator recreation. The current dataset preprocessing
   is deterministic; equivalence for future random worker transforms is not
   established by this policy alone.
7. Persist history in the authoritative checkpoint or validate an external CSV
   against it. Epoch numbers must be contiguous and agree with checkpoint epoch.
   Missing/mismatched history must not silently become an empty list. Define how
   a crash between CSV and checkpoint publication is recovered.
8. Persist `best_score`, `best_epoch`, `best_threshold`, `bad_epochs` and the
   early-stopped state. Loading an already completed or early-stopped run should
   perform no additional epoch. Best selection and early-stop significance must
   use the same documented `min_delta` policy.
9. Fresh non-resume training must not mix old best/last/history artifacts into a
   new run. Resume validation should access train/validation identity only;
   training does not need test manifests/predictions to select thresholds.

Manifest-only hashing detects row changes but not modified image bytes. Any
dataset identity claim must state whether image content hashes are included.
Saving RNG state also does not imply bitwise GPU determinism when deterministic
algorithms are disabled or when packages/hardware change.

## Actual tiny reproductions

The following PowerShell stdin command was executed from the repository root.
It uses two synthetic optimizer updates and four scalar sample IDs, with zero
workers and no training epoch. No files or cache artifacts are written.

```powershell
@'
import copy
import math
import torch
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

def make(horizon):
    parameter=torch.nn.Parameter(torch.tensor(1.0))
    optimizer=torch.optim.AdamW([parameter],lr=1.0)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step:.5*(1+math.cos(math.pi*min(step,horizon)/horizon)))
    return parameter,optimizer,scheduler

p,o,s=make(10)
for _ in range(2):
    p.grad=torch.tensor(1.0)
    o.step();s.step()
state_o=copy.deepcopy(o.state_dict())
state_s=copy.deepcopy(s.state_dict())
outputs=[]
for horizon in (10,4):
    rp,ro,rs=make(horizon)
    ro.load_state_dict(state_o)
    rs.load_state_dict(state_s)
    rp.grad=torch.tensor(1.0)
    ro.step();rs.step()
    outputs.append(rs.get_last_lr()[0])
print('Same saved scheduler state, next LR with original/changed horizon:',outputs)
assert abs(outputs[0]-outputs[1])>.1

data=TensorDataset(torch.arange(4))
torch.manual_seed(42)
loader=DataLoader(data,batch_size=2,shuffle=True,num_workers=0)
before=torch.get_rng_state().clone()
next(iter(loader))
print('Default loader consumes global Torch RNG:',
      not torch.equal(before,torch.get_rng_state()))

def isolated_order():
    sampler=RandomSampler(data,generator=torch.Generator().manual_seed(123))
    loader=DataLoader(data,batch_size=2,sampler=sampler,num_workers=0,
                     generator=torch.Generator().manual_seed(456))
    before=torch.get_rng_state().clone()
    order=torch.cat([batch[0] for batch in loader]).tolist()
    assert torch.equal(before,torch.get_rng_state())
    return order

first=isolated_order()
torch.rand(13)
second=isolated_order()
assert first==second
print('Isolated sampler/worker generators preserve global RNG and sample order:',first)
print('Read-only resume design diagnostics: PASS; no training epoch or output artifacts')
'@ | python -B -
```

Actual output:

```text
Same saved scheduler state, next LR with original/changed horizon: [0.7938926261462366, 0.14644660940672627]
Default loader consumes global Torch RNG: True
Isolated sampler/worker generators preserve global RNG and sample order: [2, 0, 1, 3]
Read-only resume design diagnostics: PASS; no training epoch or output artifacts
```

These checks establish the closure and global-RNG hazards, not full model resume
equivalence. They deliberately do not spawn persistent workers or exercise CUDA.

## AMP and accumulation review limits

Finite loss must be checked before backward. Nonfinite unscaled gradients need an
explicit policy: strict failure, or native FP16 GradScaler skip/backoff with a
visible warning/counter. Scheduler advancement must correspond to an actual
optimizer update. Calling nonfinite-error gradient clipping before allowing
GradScaler to skip is a strict-failure policy, not overflow recovery.

Effective gradient-accumulation windows need their actual sample/class-weight
denominators; dividing every minibatch mean by the configured accumulation count
underweights partial windows and can misweight unequal batches. Validation/test
loss must aggregate summed per-sample losses over the whole split. Tiny matrix
checks are appropriate for these numerical properties, while the feature-complete
training smoke remains limited to one epoch and at most four train/validation
examples. Synthetic smoke metrics must not be described as scientific results.
