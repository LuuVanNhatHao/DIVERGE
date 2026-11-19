# SNLI-VE: image premise and text hypothesis

## Current supplied Parquet release

`config/snli_ve.yaml` now targets the actual supplied directory
`D:/task-November/data/SNLI-VE` through the relative sibling path
`../data/SNLI-VE`. It reads the 160 Parquet shards with embedded image bytes;
no separate Flickr30k download or JSONL conversion is needed. Full metadata
counts match 529,527 / 17,858 / 17,901 pairs, with disjoint image IDs.
Full image verification found one identical train/test image under different
IDs. The main configuration preserves published membership using an explicit
two-ID/source-hash/processed-hash exception, and reports image-content
disjointness as false; other content overlaps remain forbidden.
See [local audit](SNLI_VE_LOCAL_AUDIT.md),
[research assessment](SNLI_VE_RESEARCH_REVIEW.md) and
[end-to-end commands](SNLI_VE_RUNBOOK.md).

The source columns are `image`, `filename`, `premise`, `hypothesis`, `label`.
Only `image` and `hypothesis` enter the classifier. The adapter never selects
`premise` into prepared rows. Source label metadata determines the integer-to-name
mapping, normalized to the class order below. Source shard/row identities replace
the unavailable original pairID transparently. Each repeated filename must have
identical embedded bytes; only one processed image is stored for each image ID.
All annotation rows remain, including the actual duplicate/conflicting groups
documented by the metadata audit.

`data.snli_format: parquet` selects this adapter; `parquet_batch_size: 32` bounds
the read/decode batches. Complete shard sequences, schemas, ClassLabel metadata,
source-row counts, source hashes, image decode and cross-split integrity are
checked before publishing manifests. Documented image exceptions remain visible
in the integrity report and never waive exact image+hypothesis leakage checks.
`expected_split_counts` locks the supplied
release counts. Smoke sample limits do not change the underlying source counts.

## Optional author JSONL layout

`config/snli_ve_jsonl.yaml` retains the author JSONL visual entailment task. The
class order is **entailment = 0, neutral = 1, contradiction = 2**. Classification
uses argmax; binary validation threshold selection is disabled. The same pinned
DeBERTa-v3 and SigLIP 2 backbones, geometry and optimizer are used by default.
Evaluation provenance records `decision_rule: argmax` and
`threshold_applied: false`. The numeric checkpoint/CSV threshold remains `0.5`
as an unused compatibility sentinel; it is never applied to three-class
predictions. The legacy `threshold_source` field describes checkpoint provenance
and does not imply binary threshold search ran for SNLI-VE.

Place the author-distributed annotations and separately obtained Flickr30k images
at these explicit paths, or update the YAML to the equivalent paths inside the
dataset's raw tree:

```text
data/SNLI-VE/
  snli_ve_train.jsonl
  snli_ve_dev.jsonl
  snli_ve_test.jsonl
  flickr30k_images/
    1000092795.jpg
    ...
```

Run `python scripts/prepare_data.py config/snli_ve_jsonl.yaml` to prepare and audit, or
`python scripts/run.py config/snli_ve_jsonl.yaml` for the existing prepare/train/evaluate
workflow. Full training requires the actual dataset and model weights. No
SNLI-VE result is supplied by this implementation.

The adapter requires `pairID`, `gold_label`, `sentence2` and a Flickr image ID.
For example, an annotation may contain:

```json
{"pairID":"1000092795.jpg#0r1e","Flickr30K_ID":"1000092795","gold_label":"entailment","sentence2":"Two people stand outside.","sentence1":"Original caption, excluded from model input."}
```

The [author generator](https://github.com/necla-ml/SNLI-VE/blob/master/vet/tools/snli_ve_generator.py)
writes `Flickr30K_ID`; the
[earlier author parser](https://github.com/necla-ml/SNLI-VE/blob/master/vet/tools/snli_ve_parser.py)
documents `Flikr30kID`. Both spellings, plus `Flickr30kID`, are accepted. If more
than one appears they must agree with each other and the image prefix of
`pairID`. Images resolve only as `<flickr_image_dir>/<numeric ID>.jpg`; arbitrary
paths and basename searches are refused. Missing images, unlabelled `-` rows,
duplicate JSON fields and invalid labels fail explicitly. This adapter expects
the released SNLI-VE annotations rather than raw SNLI text-only splits.

Only `sentence2` becomes `text`. The original textual premise `sentence1` is
discarded, including from normalized manifest metadata. Official `dev` maps to
the engine's `validation` name. Pair IDs are unique. Repeated image premises
with different hypotheses remain distinct training/evaluation records, while
each unique image is processed once per split. The explicit
`within_split_duplicates: retain_official_annotations` policy preserves repeated
image-plus-hypothesis observations under distinct official pair IDs, including
conflicting annotation labels. The integrity report lists these groups, original
IDs and labels and counts conflicting groups. No row is silently cleaned,
majority-voted or relabelled. Setting this policy to `error` requests strict
exact-pair rejection instead.
These groups are supported protocol cases; their occurrence in a particular
release remains unmeasured until its full local audit completes. The automated
tests use small synthetic annotations to verify retention and conflict reports.

Before manifests are published, the adapter and shared audit reject cross-split
pair IDs, Flickr image IDs, exact paired content and identical processed image
content (even under different image IDs). The three split manifests and
`integrity_report.yaml` preserve these checks. `snli_ve_audit.yaml` records
per-class retained counts, unique image counts, annotation paths, source byte
counts and SHA256 provenance. A sampled preparation uses
`max_samples_per_split`; its audit labels the source digest as a consumed prefix,
and its configuration cannot be reused as full preparation by the workflow.
Lines are streamed with a byte limit before JSON parsing; no full annotation
file is loaded just to select a smoke sample.

The [official dataset repository](https://github.com/necla-ml/SNLI-VE) reports
529,527 train, 17,858 dev and 17,901 test pairs, with image-disjoint splits and
multiple hypotheses per image. These are expected source statistics, not claims
about locally observed counts. A completed local integrity report is required
to establish counts for the supplied release. Near-duplicate image analysis and
label correction are not performed; the original label order and split
membership are preserved. Any use of e-SNLI-VE corrections needs a separate
protocol and configuration.
