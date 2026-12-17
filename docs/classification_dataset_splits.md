# Reproducible classification dataset splits

This module provides deterministic split generation and verification. It does
**not** integrate or load the real ACSS dataset by itself. Examples and CI tests
use synthetic fixtures only.

## Dataset and feature contract

The generator requires string columns `ticket_id`, `ticket_text`, and `type`;
the label vocabulary is the existing ACSS set. IDs are required for generated
splits and must be non-empty, unique, and already canonical: leading or trailing
whitespace is rejected, never stripped. Unicode IDs are accepted. The general
`validate_classification_frame()` helper still permits an absent ID column when
`require_ticket_id=False`, but generation and the classification loader require
IDs.

Optional metadata columns are preserved but are not model features.
`TextClassificationSplit.metadata` holds them alongside the unchanged `texts`
and `labels` model interface. `ticket_id` is kept only for integrity checks and
is not returned as model input. The classification service trains and evaluates
using only `.texts` and `.labels`. Per-language evaluation is not automatically
performed.

Missing text, target, or ID is invalid. Missing optional metadata is allowed and
represented as `None`; an empty optional metadata value remains an empty string.
The loader does not normalize metadata values beyond the CSV contract.

## CSV contract and legacy files

Classification CSV files use UTF-8. Empty strings are literal empty strings.
Missing cells use `__ACSS_NULL_V1__`; literal values equal to that token or
beginning with `__ACSS_ESC_V1__` are escaped with the escape prefix. The reader
disables pandas' implicit NA vocabulary, so `NA`, `N/A`, `NULL`, `null`, and
`None` remain ordinary strings. CSV quoting preserves commas, quotes, embedded
newlines, and Unicode. Values are read as strings; CSV does not preserve Python
numeric types.

Use `read_classification_csv()` and `write_classification_csv()` for this
contract. Incoming source files must encode actual missing optional values with
the null token. A literal source value equal to a reserved token must be escaped
before reading, otherwise it is interpreted as the token. This is a reserved
format contract, not an automatic way to infer the meaning of arbitrary source
CSV blanks.

`load_classification_splits()` is the legacy-compatible loader. It accepts the
three CSVs without requiring a manifest, but does not verify their publication
provenance or fingerprints. Legacy blank optional cells now load as empty strings,
not as missing values; migrate them to the explicit null-token contract when
missingness matters. Use `load_generated_classification_splits()` for output from
the current generator. It requires and verifies the versioned manifest, files,
schema, row counts, byte hashes, split fingerprint, and train-only fingerprint.
Do not treat a legacy load as a verified generated publication.
Integrity validation does not guarantee that a split is usable for model fitting
or evaluation: the current trainer and evaluator require all expected labels in
their respective splits and will reject a sparse partition explicitly.

```python
from ai_engine.classification.data import load_generated_classification_splits

splits = load_generated_classification_splits("D:/approved-output/multilingual-type")
```

The training CLI requires an explicit `--data-format` choice. Use
`--data-format generated` for output from the current split generator; its
manifest and file integrity are verified before training starts. Use
`--data-format legacy` only when intentionally loading a legacy three-CSV
directory without manifest verification.

## Generate splits

```powershell
python scripts/create_classification_splits.py `
  --input D:\approved-data\classification.csv `
  --output-dir D:\acss-generated\multilingual-type `
  --dataset-name approved-dataset-id `
  --dataset-source approved-source-id `
  --dataset-version v1 `
  --train-ratio 0.70 --validation-ratio 0.15 --test-ratio 0.15 `
  --seed 42 --stratify-by type --duplicate-policy reject `
  --allowed-language en --allowed-language fr --allowed-language ar `
  --minimum-metadata-count 5
```

`dataset_name`, `dataset_source`, and `dataset_version` must be approved,
controlled values. Their token syntax check prevents paths and many arbitrary
strings, but **does not guarantee privacy**. Do not put usernames, customer or
ticket identifiers, absolute paths, or sensitive project details in them. The
language allowlist is validation configuration; its values are intentionally
not copied to the manifest, which records only whether an allowlist was
configured.

The CLI refuses an existing output directory. Output is refused inside the Git
repository unless `--allow-repository-output` is explicitly supplied for
synthetic fixtures. This is only a path guard: it does not enforce filesystem
permissions, encryption, retention, or access control. Generated CSVs retain
the source ticket text. For approved real data, use an access-controlled output
location and do not use the repository override.

## Allocation and feasibility

Ratios must be finite, positive, and sum to 1.0 within the configured numeric
tolerance. Integer partition sizes use largest remainder with stable
train/validation/test tie order; all three partitions must be non-empty.

Target-stratified allocation is a deterministic min-cost flow over class counts
and the three exact partition capacities. For class `c`, its quota in split `s`
is `n_c * ratio_s`; the solver minimizes total absolute deviation from these
quotas among allocations satisfying all constraints. Classes with at least three
rows have a lower bound of one row in every split. Classes with two rows occupy
two distinct splits; the global solution chooses which two, rather than fixing
them to the locally largest ratios. A singleton occupies one split. These
constraints preserve every class in `min(n_c, 3)` distinct partitions. They do
not guarantee every class occurs in every partition when it has fewer than three
rows.

The solver enforces `sum_s x[c,s] = n_c`, `sum_c x[c,s] = T_s`, integer
non-negative counts, and the per-class representation bounds. It uses
successive shortest augmenting paths with Bellman-Ford on a graph with `O(C)`
nodes and edges (`C` is the number of classes; the ACSS label set has four).
Quota costs are compressed into at most three constant-cost segments per
class/split cell. Worst-case time is `O(N * V * E)` for `N` residual rows and
graph sizes `V` and `E`; memory is `O(C)`. Stable class ordering, split ordering,
and edge ordering resolve equal-cost solutions deterministically. The algorithm
does not enumerate allocations exponentially.

Split-size quotas normalize the accepted ratios by their exact decimal
representations before largest-remainder allocation. This keeps integer totals
exact even when a ratio sum differs from 1 only within the configured tolerance
and the dataset is very large.

If the flow cannot satisfy the exact capacities and representation bounds, the
stratified call reports infeasibility. A caller may explicitly choose
`on_stratification_failure="unstratified"`; only then does the generator use
the recorded non-stratified fallback. There is no silent fallback. The fallback
preserves row totals but may leave classes absent from a split.

This is allocation feasibility and quota balancing, not a guarantee of
statistically identical distributions. Language is not jointly stratified;
language is validated and reported after splitting.

## Language metadata and report suppression

When a `language` column exists, values must match a compact BCP47-style syntax:
two or three ASCII letters followed by optional hyphenated subtags. Codes are
normalized to lowercase. Missing values are counted as `<missing>`. A caller
may configure an allowlist using repeated `--allowed-language` options or
`SplitConfig(allowed_languages=(...))`; codes outside it cause an aggregate
error that does not reveal the values. No global language vocabulary is assumed.

Manifest class and language distributions suppress categories below
`minimum_metadata_count` (default 5) into one `<suppressed>` count. This reduces
some disclosure but does not guarantee anonymity; counts and larger categories
remain visible, and inference from totals may still be possible. The default is
a technical setting, not an approved publication threshold. The CLI prints only
status and row counts, never ticket content, IDs, language values, or paths.

## Duplicate and ID semantics

The default duplicate-text policy is `reject`. Equality is exact and
case-sensitive by Unicode code point: case changes, whitespace changes, and
Unicode normalization differences are distinct. `remove` drops exact duplicate
texts before splitting, keeping the first row in canonical full-row order.
`report` keeps same-label duplicates only if they remain within one partition;
cross-partition exact-text overlap is rejected. Identical exact text with
conflicting labels is rejected before any duplicate policy. Ticket IDs are
compared exactly after requiring no surrounding whitespace; duplicate exact IDs
are rejected. Missing IDs and empty IDs produce separate validation errors.
Fuzzy, case-insensitive, whitespace-normalized, and semantic duplicate matching
are not implemented; decide and validate such rules with the data owner before
using them for real records.

## Manifest and integrity fingerprints

The current manifest schema is
`acss-classification-split-manifest-v3`. It records the split names and schema,
configuration, suppressed aggregate distributions, row counts, code/runtime
provenance, source input fingerprint, train-only fingerprint, canonical
split-content fingerprint, and SHA-256 byte hashes for the three published CSVs.
It contains no ticket text, ticket IDs, input filename, or absolute input path.
The caller-supplied dataset identifiers remain in the manifest and require
governance review.

The strict loader requires the v3 dataset identity, split configuration,
suppression settings, aggregate summaries, timestamp, runtime versions, code
provenance, and content fingerprints. It validates their types and consistency
with the actual split files, including the configured ratios and row counts. A
generated directory must contain exactly the three CSV files and `manifest.json`;
unlisted files are rejected.

Input fingerprints use SHA-256 over canonical JSON with sorted column names and
rows. Values have type tags; null is distinct from strings, booleans from
integers, finite floats use `float.hex()`, and date/time values use ISO format.
Strings are codepoint-exact; no Unicode normalization is applied. Row and column
order do not affect canonical fingerprints; duplicate row multiplicity does.
The input fingerprint covers all source columns, including IDs. The canonical
split fingerprint covers partition membership and metadata. The train-only
fingerprint covers train text and labels, and is distinct from the service's
train-plus-validation fingerprint.

`generate_classification_splits()` seals the generated split content and
generation manifest. `write_split_generation()` rejects changed text, labels,
metadata, or manifest content before publication. A row-only reorder does not
change canonical membership fingerprints; the writer hashes the exact serialized
CSV bytes and records those hashes in the publication manifest. It reloads and
validates staged CSVs and recomputes semantic fingerprints from those serialized
contents before moving any files to the destination.

The strict loader verifies the CSV byte hashes and recomputes the split and
train-only content fingerprints. The source `input_dataset_fingerprint` describes
the pre-split input and cannot be recomputed from output partitions when a
duplicate policy removed rows; the loader checks its format, not its relationship
to the unavailable source file. The manifest integrity digest detects accidental
changes to manifest fields, but is an unkeyed checksum, not a signature or proof
of authenticity. Anyone able to rewrite a manifest and its checksums can create a
new internally consistent publication.

Fingerprints identify content for integrity and matching; they are not dataset
identity, anonymization, or pseudonymization. Unsalted hashes may be sensitive,
can permit matching known datasets, and may be vulnerable to dictionary attacks.
Restrict access to manifests and fingerprints under the dataset's access policy.

## Publication and recovery guarantees

The writer stages output in a temporary sibling directory on the destination
filesystem, reloads and checks the three CSVs, validates fingerprints, and writes
the manifest into staging. It then reserves a previously nonexistent destination
directory with `mkdir()` and moves each CSV before moving `manifest.json` last.
Existing destinations are never replaced. The directory as a whole is **not**
published atomically: readers may observe an incomplete directory during the
file moves. A failed move triggers best-effort removal of the reserved output;
cleanup failures emit a `RuntimeWarning` and may leave an unmarked directory.
Staging cleanup is also best-effort. No failure path intentionally moves the
manifest before all CSVs are moved.

The strict loader rejects missing manifests, missing files, invalid schema or
version, wrong row counts, byte-hash mismatches, and content-fingerprint
mismatches. Therefore an incomplete unmarked directory is not accepted by the
strict loading API. The legacy loader does not check for a manifest and must not
be used when verified-publication semantics are required. The writer cannot
guarantee recovery from power loss, filesystem corruption, permission changes,
or cleanup failure; inspect and remove unmarked outputs only under the applicable
data-retention policy.

## Reproducibility limits and governance

Same data, seed, and compatible Python, pandas, NumPy, scikit-learn, and code
versions are expected to produce the same membership. The manifest records
these versions and code provenance for investigation. It does not contain the
source dataset, the actual language allowlist, or every platform/filesystem
detail. Exact cross-version or cross-platform membership is not guaranteed.
Split reproducibility does not imply model-training reproducibility or model
quality.

Keep approved real datasets outside Git in access-controlled storage, with a
documented owner, purpose, retention period, and deletion procedure. Do not put
real ticket text in fixtures, logs, manifests, or CI. CI uses synthetic data and
requires no private datasets, credentials, external APIs, MLflow, or PostgreSQL.

Use train for fitting and validation for model/configuration selection. Freeze
the pipeline and selection rule before evaluating test. Never use test results
to choose hyperparameters, preprocessing, or a model family.
