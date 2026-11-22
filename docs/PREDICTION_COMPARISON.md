# Paired prediction comparisons

Compare actual `predictions_<split>.csv` files produced by evaluation. Supply one
checkpoint and one training seed per side; the two sides must share the same
dataset, protocol, class mapping, seed, test sample set and targets. Pairing uses
`(split,id)`, independent of CSV order. Each side retains its own saved validation
threshold. No test threshold is selected by this command.
When present, `decision_rule` and `threshold_applied` must agree with binary
thresholding versus multiclass argmax semantics.

```powershell
python scripts/compare_predictions.py config/mirage_news.yaml
```

Set all paths and settings under `prediction_comparison` in the dataset YAML.
The supplied declaration compares Full and Static at seed 42; choose a fresh
`output_dir` for a different comparison. For multiple splits, populate its
`left` and `right` path lists.
Explicit grouping is required for every multi-split comparison and for SNLI-VE,
where multiple hypotheses share an image. Build a group map from audited article
identities or prepared-image/pair hashes as appropriate for the sampling unit:

```csv
split,id,group
test2_bbc_dalle,article-17,bbc-article-17
test4_bbc_sdxl,article-17-copy,bbc-article-17
```

Set `group_map: groups.csv`. Every selected pair must have a group; map rows
outside the selected splits are permitted and counted. Alternatively use
`group_column: article_group` when both exports contain the same explicit column.
Current evaluator exports `group_pair_sha256` for exact processed text–image
pairs and `group_image_id` for SNLI-VE image identities. Use
`group_column: group_pair_sha256` for MiRAGeNews exact-pair clusters, or
`group_column: group_image_id` for SNLI-VE image–hypothesis clusters.
MiRAGeNews real articles reused across generator splits must share a group even
when their split-local IDs differ. Image hashes can group shared images; pair
hashes only identify exact paired duplicates. Neither proves near-duplicate or
article independence. A single ungrouped split assumes independent observations.
For a single split with exported pair hashes, the default automatically groups
identical pairs together; known repeated MM-Health pairs therefore cannot receive
a row-level independent McNemar test. Every explicit group map or grouping column
must also keep identical pair hashes in the same group, even if a different
article/image field defines the broader resampling unit.

The output contains `comparison.json`, `metrics.csv`, `per_split.csv`, and
`paired_predictions.csv`. All deltas are **left minus right**, with scores in
`[0,1]`. A fixed NumPy RNG resamples groups with replacement, retaining all rows
of each sampled group and pairing both models. Default: 2,000 draws, RNG seed
2026; YAML controls: `iterations` (100–100,000) and `rng_seed`. Percentile 95% CIs
are computed for pooled-instance accuracy and macro-F1 over the complete class
mapping, assigning zero F1 to a class with an undefined denominator. This matches
the documented [scikit-learn F1 convention](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).
The confusion-count implementation gives exactly the same scores as copying the
sampled groups. Pooled macro-F1 differs from MiRAGeNews mean split macro-F1;
`per_split.csv` preserves observed split scores and makes that distinction explicit.

Exact two-sided McNemar uses correctness-discordant observations and the
[SciPy binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)
at probability 0.5. Zero discordances give p=1. McNemar is N/A when any group
contains multiple observations. Across multiple splits it is also N/A unless
`independent_groups: true` explicitly declares that every singleton group is
independent. This flag cannot enable a row-level test on repeated groups.

Intervals condition on the two fitted models and one matched training seed.
They do not estimate training-seed variation, correct multiple comparisons, or
establish that one architectural component caused an improvement. Group
independence remains an explicit experimental assumption. When
`group_pair_sha256` is exported, every row must contain a valid digest, both models
must have complete hash coverage, and hashes must match at every paired
`(split,id)` independently of the grouping field. Mixed coverage is refused.
Two legacy exports that both omit pair hashes remain supported, with
`input_pair_identity: unverified_legacy_missing_hashes` in the report; matching
IDs/labels alone cannot verify their input bytes. CSV identities and hashes cannot
authenticate edited CSVs, so retain evaluation manifests and test fingerprints
for the source audit.
