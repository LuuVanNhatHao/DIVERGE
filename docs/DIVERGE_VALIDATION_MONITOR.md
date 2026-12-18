# Live sklearn classification reports

The inherited training selection routine already uses sklearn for metrics, but
calls `score_records` with `print_report=False`. The main training log therefore
prints selection mean macro-F1 rather than the complete precision/recall/F1/support
table. Its epoch validation is development selection held out from official train;
the filtered official validation split is evaluated later by the external pipeline.

The current cohort source, data request and registration are frozen. This monitor
is a separate read-only observer outside those source inventories. It adds live
classification tables without changing the active trainer, restarting stages,
modifying approvals or invalidating source/checkpoint bindings.

In a **second terminal** on Vast, while training continues in the first:

```bash
cd /workspace/DIVERGE
git pull origin main &&
python tools/diverge_validation_monitor.py config/diverge_validation_monitor.yaml
```

The monitor prints sklearn tables for each saved best development snapshot, with
separate clean and stress views and the exact selected threshold. It prints each
new snapshot once, checks paired IDs, sample counts and macro-F1 against its
selection metadata, and retries incomplete writes. It does not fit a threshold,
read weights, construct a model, perform inference, use CUDA or write training
artifacts. Ctrl+C in this second terminal stops only the observer.

To print currently available reports once and exit:

```bash
python tools/diverge_validation_monitor.py config/diverge_validation_snapshot.yaml
```

The current trainer retains detailed predictions when a new best epoch is saved.
Non-best epochs retain aggregate metrics in history rather than their prediction
rows. Consequently this monitor reports **saved best epochs**, not classification
tables for every epoch. It never presents an older best snapshot as the latest
non-best epoch or pools paired clean/stress rows as independent samples.

For the posted MM-Health example, 380 development records contain clean/stress
views of 190 held-out train observations. The separate official validation split
contains 420 observations and does not select the epoch checkpoint or threshold.

Local tests use only four synthetic prediction rows for two paired sample IDs,
zero optimizer steps and no real data or pretrained weights. They verify sklearn
table parity, use of the stored threshold, snapshot coherence, change detection
and byte-identical training inputs after observation. Real report output remains
to be observed on Vast.
