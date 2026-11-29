# DIVERGE estimator roles (2026-11-29)

The new `config/diverge_*.yaml` files preserve both canonical dataset sections. Grouped official-train fit/CAR membership remains approximately 80/20 with actual counts in its lock. S4 explicitly subdivides only the held-out CAR role into group-disjoint probe-fit and probability-calibration cases; actual deployed CAR still uses the entire CAR role and is exported without post-hoc fitting. Scalar-confidence calibration and linear-probe calibration never fit official validation/test labels. T1 reports actual parent/child supports from manifests/receipts, and missing Health train/validation information remains pending. See `docs/DIVERGE_PROTOCOL.md` for the estimator-budget distinction.

## Bounded inspection of the actual raw data, 2026-11-29

Read-only inspection used `D:/task-November/data/Mirage-news` and
`D:/task-November/data/MM-Health`, with four decoded records per split. The
MiRAGeNews named Parquet footers contain 10,000 train, 2,500 validation and 500
records in each of the five named tests. Actual fields are `image` (bytes/path
struct), `text` (string) and `label` (int64). Generic `test-*.parquet` aliases
and every prepared/smoke directory were excluded from this inspection.

The Health JSON is 134,937,187 bytes. Bounded decoding inspected explicit
`Med-MMHL -> train/val/test` article arrays, nested `text.original` and
`image.original`, the configured first image and source-local article IDs.
All 12 selected original image paths resolved exactly under the raw root and
decoded successfully. The complete metadata and other source groups were not
parsed. This confirms the sampled schema/pairing, not global clean counts.

All first-four sampled raw labels happened to be 1 in both datasets. This
sample therefore does not independently confirm both raw classes. Existing
published semantic mappings remain the authority: MiRAGeNews real=0/fake=1;
Health raw 1=reliable (canonical 0), raw 0=unreliable (canonical 1). Both-class
loader/loss checks use explicitly synthetic fixtures. No actual pretrained
tokenizer was loaded for this raw inspection. Global leakage, real prepared
membership, role inventories and Health cleaning remain pending their actual
preparation artifacts; a 40-image check cannot certify leakage absence.

Hashes, paths, schemas, sampled identities and dimensions are recorded in
`verification/diverge_real_schema_audit.json`. No source dataset was modified,
no image/manifest was generated and no archive was extracted by this audit.

The following sections preserve the predecessor specification and verified data history.

# Dataset contract and Task 1 verification

## Calibration roles for discriminative BMRGA, 2026-11-25

Both canonical YAML `data` sections are unchanged: raw/prepared paths, label
mappings, sample IDs, MM-Health cleaning policy and all five official MiRAGeNews
test memberships remain reusable. Only official train is partitioned into seeded
fit/calibration roles, grouped by exact image bytes. Every record appears exactly
once; both roles require all classes. IDs, labels, image/pair hashes and roles are
locked under the new experiment directory. Base/JDE never use calibration labels;
CAR uses frozen-base correctness targets on calibration only. Validation/test
never supply training targets. No raw data or official manifest is rewritten.

The default 20% calibration role reduces base fitting to approximately 80% of
official train and must be disclosed; grouping can alter exact percentages.
Exact-byte grouping does not detect perceptual/semantic overlap. This integration
does not certify real datasets free of leakage or replace earlier documented
protocol caveats. See [DISCRIMINATIVE_PROTOCOL.md](DISCRIMINATIVE_PROTOCOL.md).

## Task 3 preparation reuse and dataset-table attribution

The existing MiRAGeNews official membership and MM-Health
`clean_exact_pairs_v1` protocol remain unchanged. Clean preparation reuse now
checks the input inventory and reconstructs exclusion/priority accounting:
for each split and class, input count equals retained plus excluded count.
Recorded overlap groups, retained IDs and exclusion counts must agree with the
declared priority. A changed or inconsistent report fails explicitly; no raw
record or official split is silently rewritten.

The normalized paper loader uses actual manifests and preparation/integrity/
cleaning reports for T1. MM counts before exclusion refer to the restricted
original/original protocol input, not all expanded official variants. Retained
counts are kept separate. Limited smoke fixtures have unavailable original
counts rather than extrapolated totals. This Task 3 audit used tiny fixtures;
it did not repeat a whole-dataset leakage or image-similarity audit. Earlier
verified mappings and benchmark caveats below remain applicable.

## Scientific protocol locks, 2026-11-22

Task 2 retains the existing raw paths, preprocessing and split memberships.
Train/validation fingerprints are locked before optimization, each test split is
locked before prediction, and a combined data seal is written after complete
evaluation. Byte identity enforces consistent input data across seeds and
controls; it is not a leakage audit. No full dataset was read or reprocessed
locally for this task. Shared reliability subsets use independently trained
unimodal predictions from the same seed, rather than seed 42 for all models.
MM-Health remains independently supervised under its declared clean protocol.

## Shared research pipeline and controlled degradation, 2026-11-21

Both canonical dataset YAMLs now declare the same research workflow under
`experiments`. Generated per-run configurations copy the selected research
protocol into `evaluation.research`; they omit controller declarations to avoid
recursive execution. Original raw/prepared paths, label mappings, membership
and preprocessing settings are unchanged. Existing prepared data is reused only
after its preparation snapshot matches. No full dataset was reprocessed locally
for this update.

The dataset-statistics table uses checkpoint record counts and the actual
normalized train/validation manifests for class counts, plus completed test
summary supports. It never substitutes raw pre-clean MM-Health counts for
retained counts. Missing or inconsistent evidence fails explicitly.

Controlled degradation preserves IDs, labels, order and original pair hashes.
PIL RGB blur, Gaussian noise and JPEG round-trip are applied before the image
processor; token masking and suffix-content truncation act before the text
encoder. Special tokens remain intact and truncation suppresses the selected
content positions in the attention mask without retokenizing. Positive-severity
JPEG requires explicit quality; severity zero is exact identity, with no
unnecessary re-encoding. SHA-derived randomness depends on seed, split, sample
ID and condition, so worker/batch order does not change the perturbation. Raw
files and official prepared manifests are never overwritten by corruption tests.

Every method/seed is analyzed using the same declared seed-42 text-only and
image-only reference predictions. Both-correct, text-dominant, image-dominant and
both-wrong groups are retrospective; targets define reported groups only.
Matching IDs, input hashes, labels, protocol and checkpoint provenance are
required. Confidence/disagreement bin edges are fixed in YAML before execution,
not fitted to test labels. Group support and class balance accompany scores;
empty groups have unavailable metrics. Per-stratum training-seed intervals are
distinct from paired sample/group bootstrap uncertainty.

The DOCX's MM-Health historical result (96.03% accuracy, 93.82% Macro-F1,
threshold 0.32) and the later user-provided console result (97.67%, 96.28%,
threshold 0.05; 1,159 test examples) are separate observations. Neither is
imported into new result CSVs. Their associated full artifacts, cleaned retained
counts and source identities require server verification. This update does not
turn the restricted clean original/original first-image protocol into the
official expanded MM-Health benchmark, nor remove the MiRAGeNews near-image
reuse findings documented below.

Local verification uses temporary fixtures only: four train/validation examples
for one training epoch, and two examples per named test split for research
evaluation. It checks RGB decoding, tokenization, IDs/pair hashes, corruption
determinism and complete research artifacts. See
[RESEARCH_VERIFICATION.md](RESEARCH_VERIFICATION.md) for actual outcomes and
the distinction between fixture tests and unverified real-pretrained execution.

## Full raw MiRAGeNews leakage audit, 2026-11-20

The user requested a renewed audit of the actual source directory
`D:/task-November/data/Mirage-news`, explicitly excluding smoke-test folders.
This dedicated read-only data audit supersedes earlier footer-only/fixture
verification for the checks completed here. It did not run production
preprocessing, load pretrained encoders, train a model or evaluate a checkpoint.
Raw files, official memberships, production YAMLs and existing smoke directories
were left unchanged. No subdirectory of the supplied source root was opened.

All **15,000 rows in nine named labeled Parquet shards**, totaling
**2,082,145,220 source bytes**, were inspected: 10,000 train, 2,500 validation
and 500 in each of the five official test splits. Each split is balanced under
the published mapping **0=real, 1=fake**. All images fully decoded; no invalid
label, missing image or image-decode failure was found. The five generic
unlabeled `test-*` files were excluded from sample comparisons; only their
footers were read to establish their lack of labels.

Whole-file SHA256 and byte sizes of all nine selected shards match the current
official Hugging Face release. Saved source identity and checksum comparison
are local evidence of the audited copy; they do not identify the files on the
user's remote training server.

| Completed check | Result |
|---|---|
| Train/validation/test crossings of exact full text, normalized text or lexical-normalized text | None found. Normalization uses Unicode NFKC, casefold and collapsed whitespace; lexical normalization additionally joins Unicode word tokens. |
| Train/validation/test crossings of encoded image bytes, EXIF-transposed RGB pixels or normalized JPEG92 bytes | None found. |
| Train/validation/test crossings of the corresponding exact image-text pairs | None found. |
| Near-image screening and visual review | **Four train-validation photo-reuse pairs** were confirmed by targeted raw-image/hash checks and visual inspection; see below. |
| Test-related near-image candidates | All 49 train-test and 23 validation-test candidates at pHash distance at most 12 were visually reviewed; none reused the same photograph. This is a bounded-screen result, not a guarantee against every transformation. |

The initial pass used pHash64 Hamming distance at most 6 and word-bigram/trigram
TF-IDF cosine at least 0.85. The completed extended pass used distance at most
12 and cosine at least 0.70. Each pass compared all **58,750,000 unordered
cross-split row pairs** using derived fingerprints/text. The extended pass
produced 102 train-validation, 49 train-test and 23 validation-test image
candidates. All **174 image candidate pairs** were reviewed across 15 contact
sheets: four train-validation pairs show the same underlying photograph;
the other 170 depict different photographs at the inspected resolution.
All 314 selected source images used to construct the broader review evidence
were rechecked against their original raw-image SHA256.

Four near-text candidate pairs involved train-validation, one of which is the
confirmed Coney Island image pair. The other three comparisons show distinct
photos with related captions; source-article/event identity was not established.
No train-test or validation-test caption pair reached cosine 0.70. Similarity
thresholds retrieve candidates and do not prove exhaustive semantic or crop
independence. The four confirmed photo pairs are the complete positive findings
within this reviewed candidate screen, not an assertion that no missed
transformation or source-family overlap exists.

| Train row | Validation row | Confirmed photo content | Labels |
|---|---|---|---|
| `train-008696` | `validation-002261` | Oscar Pistorius at court; near-identical photo with different encoding/caption | Both real |
| `train-006828` | `validation-001865` | Coney Island screening of *Grease*; reused photo with crop/size/caption differences | Both real |
| `train-009589` | `validation-002151` | Michael Flynn and Vladimir Putin at the 2015 RT event; reused photo with crop/caption differences | Both real |
| `train-009007` | `validation-002300` | Mario Woods protest at San Francisco City Hall; same placards, people and scene after crop/color changes | Both real |

These matches mean the supplied official membership cannot be certified
photo-content-disjoint between training and validation. A passed exact-pair
guard does not catch these transformed-image matches, and high validation
scores do not establish their absence. This finding does not by itself
establish train-test contamination or quantify any effect on model metrics.
The four affected validation rows are **0.16% of validation**, all real. This
fraction is not an estimate of validation-score or test-score inflation.
The current production MiRAGeNews integrity guard is still an exact full-text
plus prepared-image check; it does not enforce near-image disjointness.

Expected test-only reuse is reported separately: tests 2/4 share **418 exact
captions and 209 exact real image-text pairs**; tests 3/5 share **422 exact
captions and 211 exact real image-text pairs**. The paper explicitly reuses
textual data across the DALL-E/SDXL conditions. Such test-test reuse is not
train-test leakage, but those observations must not be pooled as independent
articles for uncertainty estimation. Within splits, the audit also found
three repeated-text groups in train and five in validation, with four of the
validation groups spanning different labels and different images. Those are
text-only ambiguities, not contradictory labels for an identical multimodal
pair. Three decoded-RGB image groups repeat within train.

The historical local-artifact directory was
`outputs/mirage_leakage_audit_20261120/`, containing `audit_exact.json`,
`audit_near.json`, `published_source_identity.json`,
`published_checksum_comparison.json`, `targeted_candidate_verification.json`,
`confirmed_findings.json`, `candidate_image_evidence/confirmed_four_pairs.png`,
`extended/audit_extended.json`, `extended/visual_train_validation_review.json`
and `extended/visual_review/visual_test_review.json`.
These ignored local artifacts are unavailable in the current checkout and were
not regenerated during Task 3. Recover the retained original reports or repeat
the raw-data audit before relying on these historical findings for publication.
Source-shard/row provenance, hashes, thresholds and per-split results were
recorded with those reports; they are forensic findings, not benchmark metrics.

The audit entry points used were:

```powershell
python -B -u outputs/mirage_leakage_audit_20261120/audit_exact.py outputs/mirage_leakage_audit_20261120/audit_config.yaml
python -B -u outputs/mirage_leakage_audit_20261120/audit_near.py outputs/mirage_leakage_audit_20261120/audit_config.yaml
python -B outputs/mirage_leakage_audit_20261120/audit_extended.py outputs/mirage_leakage_audit_20261120/audit_extended_config.yaml
```

Existing evidence destinations refuse overwrites; reproduction needs a fresh
audit destination. These are dedicated forensic artifacts, not production
training entry points. The initial command used PowerShell log redirection;
later commands used Python subprocess logging wrappers.

Execution accounting: the exact-stage artifacts reached `complete` with
15,000 records, but PowerShell reported shell exit code 1 after treating native
Python/tqdm stderr as `NativeCommandError`. That invocation is not reported as
a clean command pass. Independent record/count, checksum and source-stat
validation passed; the derived initial and extended near-screening Python
subprocesses both exited 0. The evidence export and final four-pair raw-image
rechecks also exited 0. Exact-audit helpers passed an in-memory comparison of two image encodings;
near-screen helpers passed three independent small-array tests.
Logs and status JSON retain the distinction between shell outcome and completed
audit artifacts.

Limits remain explicit: the local pinned tokenizer was unavailable, so actual
DeBERTa truncation equivalence was not checked. Bicubic RGB resizing to 224 is
a screening proxy, not verified Hugging Face SigLIP model-input equivalence.
Lexical/perceptual screening does not exhaust paraphrases, heavy crops, source
article/generation families, events or pretrained-model contamination. The
published three-field schema has no authoritative parent/article ID. Remote
prepared manifests, checkpoints, input bytes and the provenance of reported
server scores were not audited here.

Primary references: the
[official dataset card](https://huggingface.co/datasets/anson-huang/mirage-news/raw/main/README.md)
defines the schema, labels and seven named splits; the
[paper, sections 2.1/2.2 and Table 1](https://arxiv.org/html/2410.09045v1)
describes real/fake generation and textual reuse across OOD generators.

## Authorized separate MM clean protocol, 2026-11-18

After the confirmed cross-split collision documented below, the user explicitly
selected a separate clean protocol so research can continue. This authorization
changes only the derived MM membership protocol; raw metadata, images, article
IDs, labels and original split declarations remain intact. MiRAGeNews keeps its
existing configuration and official split behavior.

Current MM YAML:

```yaml
project:
  run_name: clean_original_v1
data:
  split_protocol: clean_exact_pairs_v1
  clean_split_priority: [test, validation, train]
  prepared_dir: data/MM-Health/prepared_clean_original_v1
  image_dir: data/MM-Health/prepared_clean_original_v1/images
  prepare_log: data/MM-Health/prepared_clean_original_v1/preparation.log
```

This is a separately named **exact-cross-split-clean original/original,
first-image protocol**, not a reproduction of unchanged official membership,
all human/AI variant combinations or the original multiple-image input.

| Rule | Defined behavior |
|---|---|
| Inventory | Include every selected input article before exclusion; record canonical ID, original split, label and pair fingerprint. |
| Exact pair | Hash length-delimited full UTF-8 text and the prepared JPEG bytes; preserve text case and whitespace. |
| Priority | Test first, then validation, then train, as declared in YAML. |
| Cross-split group | Keep every article already in the highest-priority represented split; exclude every lower-priority member from the new manifests. |
| Membership | Never move a record to another split or rewrite a raw split; retained rows keep original ID, label and split. |
| Test | Preserve all original test article memberships and order. |
| Within-split repeats | Retain distinct valid article IDs with equal labels, including cross-source identities in clean mode; repeated inputs are not independent content units. |
| Invalid records | Fail on contradictory labels or reused canonical article IDs across the complete input inventory, even if an offending row would otherwise be excluded. |
| Empty results | Fail if any required split becomes empty. |
| Final integrity | Keep cross-split content/source-ID checks enabled after cleaning; remaining leakage is an error. |

Priority uses input identity and declared split, not prediction performance or
the distribution of test labels. Labels are checked for contradictions rather
than used to choose the winning split. Any later checkpoint/threshold selection
continues to use the retained validation set only.

Successful preparation saves `cleaning_report.yaml` alongside the final
`integrity_report.yaml` and `preparation_config.yaml`. The cleaning audit records
input inventory and pair fingerprints, cross-split groups, preserved IDs/splits,
every excluded ID with its original split and reason, input/retained/excluded
counts and class counts, and source metadata path/SHA256/byte count. Retained
manifest rows carry `official_split`, `data_protocol` and `pair_sha256`
provenance. Checkpoint configurations lock
these data settings; evaluation identity, CSVs and manifest expose `data_protocol`.
The selection audit initially has `status: selection_complete`; it becomes
`complete` only after final strict cross-split checks and manifest/integrity
publication, before the success configuration snapshot is saved. Clean data
loading requires that complete report and matching data configuration snapshot,
then verifies retained ID/order/count/label/hash against the input inventory
minus exclusions. Tagged legacy rows or altered content cannot certify a clean
preparation. Processed images generated for excluded rows in the fresh attempt
are removed only from its confined image directory after selection audit;
raw files and earlier failed/completed preparations remain protected.
Audit class counts use normalized indices **0=reliable, 1=unreliable**; they
must not be confused with the opposite raw numeric polarity documented below.

The actual retained train/validation counts, exclusion count and full overlap
inventory are unknown until full server preparation completes. Local fixtures
cannot establish them. The supplied pre-clean counts of 4,154 / 463 / 1,159 must
not be reused as purported clean train/validation counts. Test membership is
preserved by the algorithm, but full server success still needs its own audit.

An absent `split_protocol`, or explicit `official`, preserves the prior strict
behavior. Official mode does not filter this overlap and still fails on it;
select fresh output/run destinations when switching protocols. Clean results
belong under `outputs/mm_health/clean_original_v1/` and must be identified as
clean protocol in tables/papers. Published official scores are not directly
comparable; rerun baselines on these exact cleaned manifests and report counts,
fingerprints, source revision, seed, backbone and training budget. Near-duplicate,
text-only/image-only and encoder-truncation/resizing equivalence are outside this
exact full-text/prepared-image check.

The existing one-YAML commands remain unchanged: run `prepare_data.py`, then
`train.py`, then `evaluate.py` with `config/mm_health.yaml`. No local full-data
preprocessing, encoder download or training is required to implement this mode.

### Current bounded verification

The implemented clean protocol passed these exact local commands:

| Command | Actual outcome |
|---|---|
| `python -B -m unittest discover -s tests -p test_clean_protocol.py -v` | 16 tests in 20.779s, OK |
| `python -B -m unittest discover -s tests -p test_data_contract.py -v` | 33 tests in 26.558s, OK; one Windows symlink-privilege skip |
| `python -B -m unittest discover -s tests -p test_mm_duplicate_policy.py -v` | 7 tests in 14.318s, OK |
| `python -B -m unittest discover -s tests -p test_workflow.py -v` | 12 tests in 3.422s, OK |
| `python -B -m unittest discover -s tests -p test_clean_training_integration.py -v` | 1 test in 16.848s, OK |

Combined: **69 cases, 68 passed and one platform skip**. Fixtures contain at
most four records per split. Coverage includes all priority combinations,
unchanged test membership/order, same-split cross-source retention, conflicting
labels and reused IDs even in excluded rows, empty results, exact exclusion
inventories/counts, raw/earlier-output protection, completed-audit/configuration
requirements, content/provenance tampering and foreign-protocol result reuse.

The connected case used three train/two validation/two test raw fixture articles,
retained two per split, and exercised actual preparation, real local tokenizer
and image processing, tiny test encoders with real BMRGA geometry, **one CPU
training epoch/update**, validation classification report, best/last checkpoint
protocol/threshold, a no-op resume preserving checkpoint bytes/history, and
**one test pass** with report before CSV serialization. Summary, predictions
and manifest retained `data_protocol` and the saved validation threshold. This
was the only training epoch and evaluation pass for the stage; no pretrained
weights or GPU operation was validated by it.

Both YAMLs passed validation, and configuration comparison confirmed only the
authorized MM protocol/priority, run name and three preparation paths changed.
MiRAGeNews YAML, models, generic training runner and requirements stayed
unchanged. All 47 Python files compiled in memory and 32 local documentation
links resolved. These are engineering checks, not real-data clean counts,
scientific MM scores or a guarantee against near-duplicate leakage.

## Historical official-mode MM train–validation blocker, 2026-11-18

The next supplied server run passed within-split validation for all 5,776
articles, retaining three same-label content duplicates within train and two
within test. The cross-split check then stopped at validation article
`["MMCoVar","210"]`. A targeted read-only audit of the supplied local raw
copy identified its counterpart as `["ReCOVery","237"]` in train. Both raw
labels are 1 (reliable), the original texts have 8,798 identical characters, and
`human_data/ReCOVery/237.jpg` / `human_data/MMCoVar/210.jpg` are byte-identical.

Verified hashes:

- Text: `2ac4e998c1051974ae8b2c28602f056712d52d4ad442d90046a98aea9c07f3ba`.
- Raw image: `baa6f4e4b48a7dbc02cd110f1cc15c41cbf01b1578f04f7459441510c50bbede`.
- Quality-92 processed pair: `87a2a2b442d7be5cf709ee1d808d723b929ad84be98ea28fa2cadcc5609d456e`.

Only these two target articles/images were decoded locally, without writing raw
or processed data. This confirms leakage in the supplied local copy and agrees
with the server error; it is not a complete remote-file or overlap audit. The
server stopped before finishing validation integrity and before the test
cross-split audit, so the total number of cross-split overlaps remains unknown.

This remains a **scientific blocker for unchanged official membership**, not a reason to extend same-split
retention across splits. No complete manifests/success snapshot were published
by the failed run. Official memberships and strict rejection remain unchanged.
The separately named clean protocol above was subsequently authorized by the
user. It still requires a full server overlap inventory and excluded-ID audit;
it must not be silently substituted for the original benchmark.

## Historical MM article-content duplicate retry, 2026-11-18

The supplied full-server preprocessing parsed 5,776 article entries, then stopped
while validating train: distinct source-qualified IDs `["MM-COVID19","4415"]`
and `["MM-COVID19","3815"]` produced the same selected original-text/image pair.
This is a genuine selected-content collision, not an ID namespace collision.
No train/validation/test manifest was published by that failed attempt.

A bounded read-only check of the supplied raw data verified these two records:

| Source | Official split | Raw article ID | Raw label | Original text length | Selected original image |
|---|---|---:|---:|---:|---|
| MM-COVID19 | train | 4415 | 0 | 120 | `human_data/MM-COVID19/4415_2.jpg` |
| MM-COVID19 | train | 3815 | 0 | 120 | `human_data/MM-COVID19/3815_2.jpg` |

The exact original text matches (SHA256
`a1978039892f3ee0fe38e3d71dc19f8c59525152d1c0ee097f67bb886fd48911`).
The two selected raw image files also match byte-for-byte (SHA256
`096c4b1844cc25e6221259361effcd3dfe04bb84c4294ae9f230daeb64c6797c`),
and their decoded RGB/quality-92 JPEG pair content matches. Both article image
lists have two entries with different reference paths (`4415_2.jpg`, `4415_1.jpg`
versus `3815_2.jpg`, `3815_1.jpg`). Only the selected first images were decoded
and byte-compared; equality of the second-image contents was not checked.
The metadata search stopped after finding these two target records, scanning
42,857,778 bytes; only two selected images were decoded in memory. This is not
a full-dataset image or duplicate inventory, and wrote no raw/processed data.

The [paper's article-level split procedure](https://arxiv.org/html/2505.18685#S3.SS2)
and [official evaluator](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/main_experiment.py#L43-L49)
justify retaining the distinct official article entries: the evaluator processes
every test-list article, identified by source and array position, without a
paired-content deduplication step. The [dataset card](https://huggingface.co/datasets/zzha6204/MM-Health/raw/main/README.md)
defines article IDs and lists the published 4,154/463/1,159 human split counts.
Neither paper nor inspected official code/card states an explicit duplicate or
cross-split leakage exception. The handling below is this repository's documented
article-unit interpretation, not a claim of author-approved duplicate filtering.

At this historical repair, MM YAML explicitly set
`within_split_duplicates: retain_same_label_articles` in official mode.
It retains a colliding pair only within one split, with equal labels, the same
source group and distinct valid source-qualified article identities/provenance.
Repeated IDs, conflicting labels and different-source collisions still fail.
The default when the key is absent is `error`; MiRAGeNews retains that default.
The retained groups are logged visibly and serialized in `integrity_report.yaml`;
each original article remains one manifest row, with its original split and label.
This changes neither sampling weights nor membership, although identical inputs
mean the number of independent content units is smaller than the article count.

All MM cross-split paired-content and source-ID checks remain strict. If another
collision crosses train/validation/test, preprocessing must fail; it is not
silently retained, dropped or reassigned. The complete server integrity audit
remains pending and can still expose a scientific protocol blocker.

The first-image original/original restriction remains explicit. The upstream
evaluator passes the selected full image list; retaining official article entries
does not establish equivalence to its multiple-image or human/AI variant suite.

The failed attempt left images in the old `prepared/` destination. That MM retry
used fresh `data/MM-Health/prepared_original_v2` for manifests, images, preparation
log and integrity report. The old incomplete output and raw data are preserved;
the overwrite guard remains active. After updating, run the same one-YAML command
`python scripts/prepare_data.py config/mm_health.yaml`. Successful complete MM
preparation/training/evaluation is not yet verified by the supplied log.

Local verification for this repair (no model training or full preprocessing):

```text
python -B -m unittest discover -s tests -p test_mm_duplicate_policy.py -v
Ran 7 tests in 30.065s: OK
python -B -m unittest discover -s tests -p test_data_contract.py -v
Ran 33 tests in 39.701s: OK (skipped=1, Windows symlink privilege)
```

The combined result is 39 passed and one platform skip. New checks retain four
train/two validation/two test fixture articles, serialize one three-member
duplicate group without double counting, construct a real local-processor batch
with both classes, reject conflicting IDs/labels/sources, and keep cross-split
content/source leakage strict even if generic rejection flags are disabled.
Interrupted-generation protection and successful retry into fresh YAML paths
passed while preserving the earlier fixture images. Existing MiRAGeNews overlap,
source-label/path/archive, actual preparation CLI and DataLoader checks passed.
All temporary fixtures were removed. Production sample limits remain null and
the MiRAGeNews YAML is unchanged, preserving its completed run configuration.
Imports, 44 Python files compiled in memory, 30 local documentation links and
Git whitespace checks passed. A separate two-example synthetic geometry
forward/backward produced finite `[2,2]` logits and input/parameter gradients;
no pretrained checkpoint or training epoch was used.

## Current Vast data paths, 2026-11-18

The shipped YAMLs now use `data.storage_root: data`, relative to the repository
root. The supplied server listing places the raw folders at:

| Dataset | Current input root | Current processed root |
|---|---|---|
| MiRAGeNews | `/workspace/BMRGA/data/Mirage-news` | `/workspace/BMRGA/data/Mirage-news/prepared` |
| MM-Health clean | `/workspace/BMRGA/data/MM-Health` | `/workspace/BMRGA/data/MM-Health/prepared_clean_original_v1` |

Every associated raw, Parquet/JSON, image-search and preparation-log setting uses
these same confined dataset roots. The additional lowercase folders shown by
`ls` are not automatically selected or merged. No raw file has been moved,
renamed or deleted for this path correction. The explicitly authorized MM clean
derived-membership changes are defined above; raw split declarations and label
mapping remain unchanged.

Previously, `../data` resolved to `/workspace/data`; the user's failing run found
only a newly created `prepared/` directory there and no training Parquet shards.
The user's listing confirms the intended dataset directories inside the repo,
but does not verify their shard inventory, JSON schema or image contents.
Successful full preparation on Vast remains pending. Earlier Windows sibling
paths below describe the historical local audit, not the current defaults.

The user-supplied Vast check log passes dependency/import checks and finite tiny
CUDA FP32/BF16 forward/backward on RTX 5090 (`sm_120`). It does not establish
pretrained encoder execution or dataset integrity. For separate first-run stage
commands, see [VAST_RUNTIME.md](VAST_RUNTIME.md).

Verification for this path correction: both YAMLs passed `read_config` and
`validate_data_paths`; comparison against the previous commit confirmed only
`../data` to `data` path prefixes changed, with every other setting equal.
`python -B -m unittest discover -s tests -p test_data_contract.py -v` ran
33 tests in 50.746s: **32 passed, one Windows symlink-privilege skip**. These
checks used at most two temporary fixtures per split; no full dataset, pretrained
encoder, training epoch or research output was processed for this correction.

## Verified release corrections, 2026-11-18

Executed after these corrections:

```text
python -B -m unittest discover -s tests -p test_data_contract.py -v
Ran 33 tests in 25.904s
OK (skipped=1)
```

**32 passed**, including positive raw-numeric label normalization, exact raw-ID
retention, source-local ID reuse, same-source leakage rejection, logged real test
overlap and rejection of fake/train/validation/unlisted overlaps. The skip is the
existing Windows symlink-creation privilege limitation (WinError1314). Actual
preparation entrypoint, local processors and correctly paired image/text batches
passed with at most two fixture records per split. Python syntax and Git
whitespace checks for the owned files passed. No real full-dataset preparation,
model loading, training or evaluation was run for this data correction.

The subsequent read-only metadata audit establishes MM-Health's source-local
article identity and numeric label polarity, and a narrowly documented
MiRAGeNews test overlap. These findings supersede the earlier unresolved
metadata statements below. Full image existence/content audit and scientific
benchmark reproduction are still pending; no full dataset was preprocessed or
trained locally to implement these corrections.

- The actual MM JSON contains **5,776 source articles** (4,154 train, 463 val,
  1,159 test), not 34 thousand independent source records. Each has six text
  variants and six image-variant lists. The 34,656 text variants and 97,412 image
  reference strings must not be confused with independent article units.
- Raw reliability labels are **0=misinformation/unreliable,
  1=real_information/reliable**. Five local article/image references matched the
  official Task 1 examples and their explicit expected reliability classes. The
  YAML mapping is therefore `{"0": unreliable, "1": reliable}` against this
  repository's normalized `[reliable, unreliable]` order. Explicit class-name
  strings remain accepted; missing/unknown/boolean labels still fail.
- Raw MM IDs are local to Med-MMHL, MM-COVID19, ReCOVery or MMCoVar. Across the
  file there are 1,443 colliding raw-ID groups, whereas `(source,id)` has exactly
  5,776 unique values and no cross-split collision. Treating raw IDs as global
  creates false duplicate/leakage failures.

New MM preprocessing constructs both manifest `id` and `source_id` as the
canonical JSON string `[source_group,str(raw_id)]`, using compact separators and
unescaped Unicode. For example, source Med-MMHL and integer raw ID180 produce
`["Med-MMHL","180"]`. Tuple encoding avoids ambiguous separator concatenation.
`original_id` retains the original integer/string **without changing its type**;
`source_group`, original `source`, traversal path, source label, source image path
and selected variants remain explicit. The source field must agree with its
metadata ancestry. A conflicting or absent source namespace fails rather than
being guessed from text or filenames. Same-source repeated IDs within/across
splits remain errors. No article is dropped or reassigned.

For source-polarity evidence, the matched references include:

| Official image reference | Local source/article | Raw label / official class |
|---|---|---|
| `human_data/Med-MMHL-merge/1452_1.jpg` | Med-MMHL/train/180 | 0 / misinformation |
| `human_data/MM-COVID19/16_36.jpg` | MM-COVID19/train/16 | 1 / real_information |
| `machine_data/image/ReCOVery/news-data-sd15/sd15_1601.jpg` | ReCOVery/train/1601 | 1 / real_information |
| `machine_data/image/ReCOVery/news-data-flux/flux_1694.jpg` | ReCOVery/train/1694 | 0 / misinformation |
| `machine_data/image/Med-MMHL/news-data-sdxl/sdxl_517_32.jpg` | Med-MMHL/train/349 | 0 / misinformation |

The [official Task 1 examples](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/llms/prompts/task1_few_shots_articles.py)
and [evaluator ordering](https://github.com/grantzyr/MM-Health-Dataset/blob/main/src/main_experiments/base_experiment.py)
provide the class semantics. No label was inferred from article content.

MiRAGeNews's named test2/test4 and test3/test5 settings share real source pairs;
the [paper Table1](https://arxiv.org/html/2410.09045v1) describes shared textual
data across image generators. Local scalar checks found 418 common `(text,label)`
pairs in test2/test4 and 422 in test3/test5; two selected real image pairs per
combination were byte-identical. The generic `test-*` shards have no label column
and are not extra labeled test splits.

`data.allowed_test_pair_overlaps` lists only these two official test-pair
combinations in the MiRAGeNews YAML; it is empty for MM-Health. The integrity
checker permits an exact pair only when **both rows have integer real label0**
and their named test split pair is explicitly listed. It logs the first example
and total shared real-pair count per combination. It retains every original row
and split. Fake overlaps, all train/validation overlaps, unlisted test overlaps,
within-split duplicates outside the explicit MM article-preservation policy and
MM article leakage still fail with strict flags.
This exception is not a general deduplication opt-out. Every prior occurrence of
the fingerprint is checked, so an allowed pair cannot mask an unallowed third
split.

Successful preparation now atomically writes `preparation_config.yaml` with the
exact `data` settings after all manifests are published. The one-command pipeline
can reuse prepared data only when every required split manifest and that snapshot
match its current configuration. A smoke sample limit therefore cannot silently
be reused as a full dataset. Missing/mismatched snapshots require an explicit
fresh preparation; old user data and research outputs are not deleted.

Manually supplied legacy normalized fixtures with a nonempty `source_id` remain
readable in official mode; if `source_group`/`original_id` provenance is present,
identity must match both fields. Clean manifests require valid original
source/article identity plus `data_protocol: clean_exact_pairs_v1`, an
`official_split` matching the retained split and a matching `pair_sha256`;
the loader additionally checks the completed audit/configuration snapshot.
They cannot silently inherit
legacy manifests without clean provenance. Existing preparations should be rebuilt into fresh YAML paths
for the source-local identity contract, rather than silently rewriting IDs in
place. The original/original **first-image** protocol is still restricted and
does not reproduce full multiple-image/variant evaluation. Exact original-text
overlaps and image-content leakage remain separate scientific audit questions.

Task 6 integration follow-up: the full raw-Parquet -> preparation -> training ->
checkpoint -> evaluation -> summary path passed with two fixtures per official
split, without touching supplied raw files. Preparation log paths must end in
.log and stay inside prepared outputs. `max_samples_per_split` limits preparation,
not an already existing loader manifest; use an isolated tiny prepared directory
for smoke. Generated manifests contain absolute image paths, so recreate them or
perform an audited path migration when moving Windows preparations to Linux.
Real-data semantics/integrity below remain pending; see FINAL_AUDIT and STATUS.

Task 1 engineering is implemented and tested with temporary fixtures. **Real-data protocol verification remains pending.** Raw datasets were unavailable at the original Task 1 handoff; the subsequent local sibling-directory audit is recorded below, while current Vast defaults follow the repository-local layout above. Fixture tests establish software behavior, not full-data integrity or benchmark reproduction.

## Historical supplied local data layout, 2026-11-17

At that audit, the YAMLs used `data.storage_root: ../data`, relative to the repository root. They resolved to the following Windows paths; the current Vast defaults above supersede them:

| Dataset | Root/raw inputs | Processed outputs |
|---|---|---|
| MiRAGeNews | `D:/task-November/data/Mirage-news` (Parquet shards directly inside) | `D:/task-November/data/Mirage-news/prepared` |
| MM-Health | `D:/task-November/data/MM-Health` (JSON plus extracted `human_data`, `machine_data`, `text_data`) | `D:/task-November/data/MM-Health/prepared` |

MM `raw_json` points directly to `train_test_splited_data.json`; `extracted_image_root` and the exact `image_search_roots` point to the MM dataset root. Archives are already extracted, so `archives: []` and `auto_extract_archives: false` are explicit. No files were moved, copied, extracted or preprocessed to adapt these paths.

Read-only local verification used Parquet **footers only** for the seven named MiRAGeNews splits: fields `image,label,text`, counts 10,000 train, 2,500 validation and 500 each named test. Tests 2/3 have two shards; other named splits have one. Five generic test shards remain excluded. No Parquet images/rows were decoded for this path audit.

The initial MM probe read only the first **128 KiB** and decoded four complete `Med-MMHL -> train` articles. Actual keys were `index,id,label,text,image,source,is_english`; IDs were 1044, 3272, 3403, 1354. That prefix alone did not establish polarity, so the mapping was initially null. The subsequent 2026-11-18 metadata/source checks above verify polarity and source-local identity; the prefix-only record is retained as historical evidence.

Both shipped YAMLs were loaded with `read_config`; every selected source root/file and named Parquet shard group was checked against the actual supplied locations. The follow-up `python -B -m unittest discover -s tests -v` passed **42 of 44 tests in 20.880s**, with the same two explicit symlink/CUDA skips. New regressions cover flat pre-extracted roots, empty archives only when extraction is disabled, prepared/source separation and published folder-name identity. Fixtures stayed inside repository-local test roots with `storage_root: data`; no supplied raw files or prepared outputs were written.

Task 1 modified files and reasons:

| Files | Responsibility |
|---|---|
| `src/bmrga/data/prepare.py` | Source provenance/IDs, strict pairing, bounded smoke I/O, archive integrity, progress and audited manifests |
| `src/bmrga/data/schema.py` | Confined images, same-split duplicates and cross-split integrity |
| `src/bmrga/data/loader.py` | Complete manifest/image path validation and finite, correctly shaped processor outputs |
| `scripts/prepare_data.py` | One-YAML entrypoint with data-local logging and visible class counts |
| `config/mirage_news.yaml`, `config/mm_health.yaml` | Explicit source/search/log paths and bounded preprocessing settings |
| `src/bmrga/utils/config.py` | Shared path confinement and exact official-split validation used at configuration and data entrypoints |
| `tests/test_data_contract.py` | Permanent tiny regressions, batch correspondence and cleanup |
| `docs/DATA_CONTRACT.md`, `docs/SOURCE_AUDIT.md`, `docs/STATUS.md`, `docs/VERIFICATION.md` | Current mappings, primary evidence, actual outcomes and verification limits |

The shared configuration change is necessary for the data-path contract. Model and training implementations were not modified.

## Published source evidence

| Dataset | Verified from primary public sources | Still pending actual files |
|---|---|---|
| MiRAGeNews | Parquet fields `image`, `label`, `text`; `0=real`, `1=fake`; seven official named splits and their published counts | Inspect local released Parquet/image bytes and audit real counts/overlaps |
| MM-Health | Actual JSON confirms source-group -> split -> article-list nesting, numeric labels and source-local IDs; five raw references match official Task 1 classes; original modality variants/image counts are inspected | Full image existence/content audit, selected-image/multiple-image protocol equivalence and near-duplicate/content leakage |

Primary sources: [MiRAGeNews card](https://huggingface.co/datasets/anson-huang/mirage-news/blob/main/README.md), [MM-Health card and files](https://huggingface.co/datasets/zzha6204/MM-Health/tree/main), and [official experiment code](https://github.com/grantzyr/MM-Health-Dataset/tree/35960d4a8ad9ca39c425c3f92476321d80d0a90b/src/main_experiments). Further retrieval evidence and source revisions are recorded in [SOURCE_AUDIT.md](SOURCE_AUDIT.md).

### MiRAGeNews

The supported split lists are locked to:

| Split | Published samples | Role |
|---|---:|---|
| `train` | 10,000 | Training |
| `validation` | 2,500 | Selection/calibration |
| `test1_nyt_mj` | 500 | In-domain test |
| `test2_bbc_dalle` | 500 | OOD test |
| `test3_cnn_dalle` | 500 | OOD test |
| `test4_bbc_sdxl` | 500 | OOD test |
| `test5_cnn_sdxl` | 500 | OOD test |

These source-card counts were also confirmed from the supplied local Parquet footer metadata; row/image integrity was not audited. Only the exact named shard prefixes are selected from YAML `parquet_dir`; generic duplicate `test-*` shards are ignored. No split may be removed, renamed, combined or repartitioned in configuration. Source labels must be integer 0/1 and the class order is `[real, fake]`. Missing fields/labels raise instead of guessing.

The published three-field schema has no sample ID. A deterministic normalized ID `split-row` therefore uses official split order and the zero-based row across sorted source shards. `source_shard` and zero-based per-shard `source_row` retain the exact source position. This ID is explicitly generated provenance, not a claimed publisher ID. Image bytes and text come from the same Parquet row; external image references must resolve inside the configured dataset root. Smoke mode reduces the iterator batch size to the remaining sample limit and never loads a whole Parquet table to obtain a batch.

### MM-Health Task 1 original/original

This repository implements binary reliability classification only, with normalized classes `[reliable, unreliable]` (0 and 1 respectively). It selects **one** `text.original` and the YAML-selected index from `image.original` (`image_index: 0` by default). Nested variant mappings are required; a scalar value cannot silently bypass the requested variant. Missing variants, empty/malformed lists or out-of-range indices raise. The adapter uses canonical `(source_group,raw_id)` identities for manifest `id`/`source_id` and retains the exact raw value/type in `original_id`. Safe generated image filenames avoid treating article IDs as paths.

Original/original targets original content. It does not reproduce the whole human/AI variant suite or the upstream evaluator's multiple-image input. Selecting the first image changes the evaluation unit relative to a multiple-image article protocol; this restriction is explicit, not an official full Task 1 reproduction claim.

**Numeric polarity is now verified for the inspected local release**, using the matched raw references and official examples listed above: raw0 is unreliable and raw1 reliable. The normalized class order is reversed. Therefore:

- `raw_label_mapping: null` accepts explicit configured class-name strings and rejects numeric or boolean MM labels.
- The shipped numeric source mapping uses **quoted source-label keys to class names**: `{"0": unreliable, "1": reliable}`. Clearing the mapping explicitly retains the strict rejection of numeric labels.
- Unknown/missing/unmapped labels always raise. Neither text nor image contents are used to infer labels.

The source parser accepts explicit split keys/fields and documented aliases such as `val -> validation`; it never creates split membership. Conflicting declarations, unknown record splits, missing fields/IDs, scalar/empty article entries and duplicate JSON keys raise. The complete source traversal location is stored as `source_metadata_path`, preserving outer source-group keys and original split keys without inventing a source dataset name. The verified namespace is the explicit source group; cross-source raw-ID reuse is allowed, while repeating the same composite article key still fails.

Published [few-shot code examples](https://github.com/grantzyr/MM-Health-Dataset/blob/35960d4a8ad9ca39c425c3f92476321d80d0a90b/src/llms/prompts/task1_few_shots_articles.py) use `human_data/Med-MMHL-merge/1452_1.jpg`, `human_data/MM-COVID19/16_36.jpg`, and `machine_data/image/ReCOVery/news-data-sd15/sd15_1601.jpg`. These examples establish reference shapes, **not** actual ZIP member roots or verified raw pairs. Exact references are resolved against YAML `image_search_roots`; different exact matches raise ambiguity. Basename fallback is disabled by default. If explicitly enabled, each fallback logs a warning and retains both the original reference and resolved path for audit; it cannot establish protocol verification.

The public total 34,746 conflicts with some published split arithmetic (34,656). Actual metadata must resolve this discrepancy; no total has been corrected by guessing.

## YAML path and preprocessing policy

Every raw/processed/log path derives from YAML. `data.root` must stay under `data.storage_root` and its first directory must match the dataset identity after case/hyphen normalization (`Mirage-news -> mirage_news`, `MM-Health -> mm_health`). Versioned subdirectories and isolated fixture subroots are allowed. Other paths must stay inside that root after resolving symlinks/junctions. Raw/prepared trees normally remain disjoint; the supplied flat layout explicitly permits `raw_dir == root` with a separate prepared child. Images/logs remain inside prepared; configured source paths cannot be inside prepared. Complete manifest filenames and every referenced image are checked as well. Cross-dataset paths and escapes are rejected before access.

| YAML key | Default/policy |
|---|---|
| `storage_root` | `data`, the repository-local storage directory |
| `root`, `raw_dir`, `prepared_dir`, `image_dir` | Dataset-specific paths in each YAML; raw files are directly under the supplied dataset root |
| `prepare_log` | Inside the YAML prepared directory; MiRAGeNews uses `prepared/`, MM clean uses `prepared_clean_original_v1/` |
| `parquet_dir` | `data/Mirage-news`, no implicit directory search |
| `parquet_batch_size` | MiRAGeNews 32; reduced by smoke sample limit |
| `raw_json` | `data/MM-Health/train_test_splited_data.json` |
| `archives` | Empty for already extracted MM data; nonempty ZIP paths required only if extraction is enabled |
| `extracted_image_root` | `data/MM-Health`; optional future ZIP extraction uses archive stems |
| `image_search_roots` | Explicit extraction roots, including roots accommodating a publisher-supplied archive prefix |
| `allow_basename_fallback` | MM false; explicit warnings if enabled |
| `pairing_protocol`, `text_variant`, `image_variant`, `image_index` | MM `single_variant`, `original`, `original`, 0 |
| `raw_label_mapping` | MM `{"0": unreliable, "1": reliable}`, verified against raw records/official examples |
| `allowed_test_pair_overlaps` | MiRAGeNews's two documented real test-pair overlaps only; empty for MM |
| `within_split_duplicates` | Absent means `error`; official MM retains same-source/same-label distinct IDs; clean mode also retains valid cross-source IDs within the winning split, with audit |
| `split_protocol` | Absent/`official`: preserve membership and reject unapproved leakage; MM YAML selects `clean_exact_pairs_v1` |
| `clean_split_priority` | `[test, validation, train]` for the supported clean protocol |
| `metadata_read_chunk_bytes` | MM 65,536 bytes for visible metadata/archive I/O |
| `max_smoke_metadata_bytes` | MM 1,048,576; larger metadata is refused when a sample limit is set |
| `max_samples_per_split` | Null in both shipped YAMLs; temporary fixture YAMLs use 2 |
| `reject_cross_split_duplicates` | True in both YAMLs |
| `reject_cross_split_source_ids` | True for MM; false for MiRAGeNews because the released fields have no article ID |
| `image_format`, `image_quality` | JPEG, 92; decoded RGB copies preserve the selected pair, with EXIF transpose and explicit lossy re-encoding |

Preparation never downloads datasets/models or generates labels/splits. Full ZIP extraction is refused when a sample limit is set: local smoke must use tiny pre-extracted fixtures. This prevents a two-row smoke request from extracting gigabytes. Full metadata is parsed only without a smoke limit, or when the file is below the smoke budget; large official metadata is not parsed locally merely to get a few samples.

Extraction validates archive paths, rejects symlink/drive/traversal and duplicate normalized destinations, checks ZIP CRC while reading, and verifies CRC/size of existing extracted members before reuse. Corrupt existing files raise rather than being silently overwritten. New members are staged in temporary files and published only after successful reads; failed temporary writes are removed.

Tqdm covers archive path checks/extraction, metadata-byte reading, article parsing and selected image processing, row/image validation, paired-content integrity, split publication and per-record manifest serialization. Disabled progress bars remain a YAML runtime choice; the script also logs major phases and per-split class counts.

## Normalized manifest and DataLoader interface

Each UTF-8 JSONL record contains:

```json
{"id":"source-article-id","text":"selected original text","image_path":"data/mm_health/prepared/images/train/train-0000000.jpg","label":1,"split":"train"}
```

Required fields are a nonempty string `id`, nonempty text, an existing confined image path, integer class index and matching normalized split. Images must fully decode. New MM preparations additionally retain composite `source_id`, `source_group`, exact raw `original_id`, original `source`, `source_label`, `source_metadata_path`, `text_variant`, `image_variant`, `image_index`, `source_image_reference` and `source_image_path`. MiRAGeNews records retain `source_shard`, `source_row` and `source_label`.

The current DataLoader returns `input_ids [B,L]`, `attention_mask [B,L]`, finite floating `pixel_values [B,3,H,W]`, integer `labels [B]` and an ID list. Token/image dimensions use existing YAML model preprocessing settings. The loader validates manifests before iteration, rejects unknown splits and image/manifest path escapes, and preserves the ID/text/image/label association. No model or training interface was changed.

## Integrity and publication

The pipeline checks duplicate IDs, duplicate article IDs, invalid fields/labels, missing/unreadable images, exact paired-content duplicates within a split, and paired-content/article leakage across splits. Hashes use length-delimited exact UTF-8 text plus prepared image bytes, preserving text case/whitespace. This is exact-content checking, not semantic deduplication. Same-split exact pairs raise by default; explicit MM article retention and the separately authorized clean protocol are described above. Clean exclusions have serialized IDs/reasons and final leakage checks remain strict. No row is silently skipped or deduplicated to make a benchmark pass.

All required splits must be nonempty and validated before cross-split checks and JSONL publication. Existing manifests or nonempty image destinations cause an error before writes, protecting an earlier preparation. Each manifest is atomically replaced; publication across all files is not a single filesystem transaction. A failed fresh attempt can leave images without manifests. Inspect/remove only that failed attempt's artifacts or choose fresh versioned YAML paths before retrying. Official raw data and split files must remain intact.

A deliberately disabled cross-split audit switch is an explicit protocol deviation and must be justified in the experiment record. Shipped switches remain strict; only the explicitly listed real test-pair exception above is permitted and counted without altering membership.

## Local verification and pending real-data gate

The permanent suite runs with:

```powershell
python -B -m unittest discover -s tests -v
```

It creates auto-cleaned temporary roots inside the corresponding dataset directory, at most two schema-valid examples per split, and both binary classes. It exercises both adapters, the exact seven/three split lists, the actual `prepare_data.py <fixture.yaml>` entrypoint, full image decoding, real locally constructed tokenizer/image processor objects, and one batch per dataset. Assertions cover dimensions, dtypes, finite pixels, original IDs, labels, tokens and selected-image correspondence. No `from_pretrained`, downloads, model forward/backward or training is used.

Negative checks cover invalid/missing labels/fields, duplicate JSON keys, malformed/conflicting splits, wrong official split lists, same/cross-split duplicates, escaped/cross-dataset paths, conditional symlink escapes, corrupt/missing images, invalid image references, ZIP traversal/CRC/collisions, protected reruns and smoke extraction/metadata budgets. Tests are software evidence; they do not verify the real released samples.

Actual final result on 2026-11-16:

```text
Ran 26 tests in 19.825s

OK (skipped=1)
```

**25 passed; one conditional symlink test was skipped** because Windows denied symlink creation with `WinError 1314`. Directory and manifest symlink escape execution is therefore unverified locally; resolved containment is implemented and ordinary absolute/traversal/cross-dataset escapes passed. Both dataset batches had pixels `[2,3,224,224]` and tokens `[2,256]`; MM original IDs, `[0,1]` labels, tokenizer output and selected-image correspondence passed. Temporary fixtures/logs/outputs were cleaned, leaving only original data skeletons. The prior 14-test run is historical evidence in [VERIFICATION.md](VERIFICATION.md).

Dependency metadata was checked without installation. Local PyTorch is `2.8.0+cpu`, Transformers `4.48.3` (below the project's declared `>=4.49` floor), Pillow `11.3.0`, PyArrow `25.0.0`, and tqdm `4.67.1`. The local tokenizer/SiglipImageProcessor APIs used by fixture tests worked; this does not certify intended pretrained model compatibility. No dependency range change or additional package was needed for Task 1. No pretrained or GPU execution was attempted.

Final stdin-only `python -B -` checks imported all **16 package modules**, compiled every source/script/test in memory, reloaded both shipped YAMLs with their official splits and null sample limits, verified direct data API split rejection and original source traversal provenance, and checked documentation links/cleanup: **PASS**. No temporary scripts were retained.

Before claiming real-data D1 completion, finish image existence/content and
near-duplicate auditing on the intended server, confirm the selected-image
evaluation unit and report its restriction relative to multiple-image input.
Numeric polarity/source-local identity are now established above, and the local
metadata count is 5,776 article units; retain the documented discrepancy with
34,746 advertised expanded units. Exact original-text overlap across MM splits
remains a scientific concern even when composite IDs are unique. Keep local
image/sample inspections at 2–4 per split, preserve official membership, and
document every handling rule. **Full real-data/protocol validation remains
pending; the metadata corrections do not certify benchmark reproduction.**
