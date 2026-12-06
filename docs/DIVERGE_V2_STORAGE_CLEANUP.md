# Mirage-only disposable input cleanup on Vast.ai

This maintenance job removes only the researcher-selected `data.zip` and
`data/MM-Health`. It never targets `outputs`, completed experimental artifacts,
Mirage-news data, pretrained caches, source, roles or approvals. MM-Health is
outside this Phase B Mirage-news cohort; restore its original raw dataset before
any future MM-Health work. Do not run acquisition/extraction during cleanup.

The helper is separate from the Phase B dispatcher. Training, evaluation and
reporter file inventories and all existing scientific approvals remain unchanged.
This is disk maintenance, not experimental verification or a new retention rule.

On Vast, with all training/data writers stopped:

```bash
git pull --ff-only origin main

# Metadata only: lists exact paths, sizes and plan ID; removes nothing.
python tools/diverge_v2_cleanup.py config/diverge_v2_cleanup_mirage_news.yaml
```

Read the plan's two targets. To apply that exact saved plan on Vast:

```bash
cp config/diverge_v2_cleanup_mirage_news.yaml outputs/cleanup_mirage_news.yaml
sed -i 's/action: plan/action: apply/; s/accept: false/accept: true/; s/remote_verification: false/remote_verification: true/' outputs/cleanup_mirage_news.yaml

# Full retained-file and manifest checks are I/O only and execute on Vast.
# Then removes just the two targets and writes a completion/failure receipt.
python tools/diverge_v2_cleanup.py outputs/cleanup_mirage_news.yaml

df -h /workspace

# Recalculate actual capacity for all 65 future core bundles.
export PHASE_B_CONFIG=config/diverge_v2_phase_b_compact_mirage_news.yaml
python tools/diverge_v2_phase_b.py config/diverge_v2_phase_b_jobs/storage_core_65.yaml
```

Application requires explicit acceptance and remote verification. It rejects
changed target metadata, changed model configs/manifests, symlinks/junctions,
mounts, special files and model/experimental evidence inside the disposable
directory. It checks all prepared Mirage image paths still exist inside Mirage
data, without using labels or running inference. Before deleting the ZIP it
checks every retained extracted member outside MM-Health against ZIP size and
CRC. No archive is extracted, downloaded or duplicated. Failure of these checks
leaves both targets intact. Existing active-cohort and MM-Health writer locks
are respected. A small plan, intent and result are kept in
`outputs/storage_cleanup`; targets changing during cleanup or filesystem errors
can produce a recorded partial failure, never an invented success.

The reported logical size is a planning number. Use the actual post-cleanup
disk budget to decide whether storage passes; hard links, sparse files and other
writers can make filesystem free-space changes differ from logical sizes.
Do not lower the reserve, remove required bundles or start core while preflight
remains blocked. `data.zip` is about 9 GiB in the researcher's listing and the
entire `data/` directory is about 14 GiB, of which MM-Health is only a part.
These two removals alone cannot close the earlier roughly 60 GiB shortfall.

Local checks use two fake Mirage rows, tiny fake raw files and a tiny ZIP,
with zero Torch imports, zero optimizer steps and no real dataset processing:

```powershell
python -B -m unittest discover -s tests -p test_diverge_v2_cleanup.py -v
```
