# Dataset Layout

The dataset folder now contains one active ABSA dataset. Previous versions
(annotated silver v2, the old `dataset/dataset/` extraction, and the derived
`processed/` table) were removed because they are superseded by `absa_v3/` and
are kept in the project backup.

```text
dataset/
├── README.md                      # this file
├── raw/
│   └── PRDECT-ID Dataset.csv      # original review corpus (overall sentiment reference)
└── absa_v3/                       # active ABSA dataset (clause level, three classes)
    ├── DATA_CARD.md               # dataset description and limitations
    ├── config.yaml                # build configuration (seed, split ratio, synthesis)
    ├── data/
    │   ├── aspect_detection_train.csv
    │   ├── aspect_detection_val.csv
    │   ├── aspect_detection_test.csv
    │   ├── aspect_detection_challenge_test.csv
    │   ├── aspect_sentiment_train.csv
    │   ├── aspect_sentiment_val.csv
    │   ├── aspect_sentiment_test.csv
    │   ├── aspect_sentiment_challenge_test.csv
    │   ├── gold_annotation_batch.csv
    │   ├── review_clauses_ambiguous.csv
    │   └── manifest.json
    ├── metrics/
    │   ├── validation.json
    │   ├── baseline_report.json
    │   ├── audit_v2.json
    │   └── build_report.json
    └── src/                       # build/audit scripts (provenance only)
```

## Task contracts

- **Aspect detection** (`aspect_detection_*.csv`): one row per review with five
  binary labels (`Pengiriman`, `Produk / Barang`, `Penjual / Toko`, `Packaging`,
  `Kesesuaian Produk`). `split`, `source`, `n_aspects`, and `aspect_list` are
  metadata. Rows with `n_aspects == 0` are intentional hard negatives and must
  stay in detection training.
- **Aspect sentiment** (`aspect_sentiment_*.csv`): one row per aspect-bearing
  clause. `clause` is a verbatim substring of `review`; `span_start`/`span_end`
  are its character offsets. `label` is `Negative`, `Neutral`, or `Positive`.
  A review can contribute several clauses (and several rows) for the same
  aspect, so the row key is `(review_id, aspect, clause)`, not
  `(review_id, aspect)`.
- **Gold batch** (`gold_annotation_batch.csv`): 360 real rows (24 per
  aspect × label cell) prepared for human verification. `label_human`,
  `clause_ok_human`, and `notes` are empty until a human fills them. It is an
  evaluation/annotation aid, not training data.

## Splits

The files are already split 70/15/15 by `review_id` (train / val / test). Test
is real-only and frozen; synthetic training rows never enter validation or test.
The split is authoritative for the notebooks: **Notebook 02 must use the
provided `split` column and must not re-split the data**, otherwise the frozen
test set is lost.

`aspect_sentiment_challenge_test.csv` and
`aspect_detection_challenge_test.csv` contain synthetic rows generated from
template families held out of training. They are a sanity/coverage check only:
the templates are lexicon-driven, so near-perfect scores there do not measure
free-text generalization.

## Label provenance and limitations

Labels are rule-derived silver labels (`label_rule` records which rule fired),
not human gold. `DATA_CARD.md` and `metrics/baseline_report.json` document the
known limitations: the rule labeler scores 1.000 on the frozen test because the
test was labeled by the same rules, and `Neutral` is partly assigned when the
lexicon finds no polarity cue. See the data card before interpreting metrics.

## Build inputs

`absa_v3/src/` and `config.yaml` document how the dataset was built from the
silver v2 annotations. The build inputs (`data/input/annotated/*.csv`) are not
shipped in this folder; rebuilding requires restoring the silver v2 archive from
the backup. Training does not need those inputs.
