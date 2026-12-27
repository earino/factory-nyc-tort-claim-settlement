---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-3b90075188c66baf**

[Dataset website](https://earino.github.io/factory-nyc-tort-claim-settlement/versions/v-3b90075188c66baf/) · [GitHub release](https://github.com/earino/factory-nyc-tort-claim-settlement/releases/tag/v-3b90075188c66baf) · [Hugging Face](https://huggingface.co/datasets/earino/factory-nyc-tort-claim-settlement/tree/v-3b90075188c66baf) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: dd6ad05c558205d961ee4d9400614a0796bdb4304d22ef3129b29b8012c92191
<!-- /dataset-factory:links -->

# Will a tort claim filed against New York City result in a monetary settlement? Forward prediction from filing-time claim attributes

Will a tort claim filed against New York City result in a paid settlement within three years of filing?

Derived from Office of the Comptroller, City of New York (NYC Open Data). This is not its official product.

Prediction time: The claim FILED DATE, the date the notice of claim is filed with the Comptroller; filed_date is both the time column and the decision instant, before any SETTLED record exists.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.776520547523453,
    "brier": 0.15601398905252936
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.18899610456976482
  },
  "calendar_identity": {
    "auc": 0.5070575346620797,
    "brier": 0.18904745020060176
  }
}
```

## Limitations

- Current-vintage retrospective labels: the three-year outcomes are observed because the snapshot extends through FY2023, but training labels mature after later cohorts' filing dates; this does not establish historical operational availability.
- The dataset is a claim-action ledger, not a clean one-row-per-claim table: a claim can appear in FILED and multiple SETTLED rows, so construction must deduplicate by claim number and aggregate agency or borough when they differ.
- Features are coarse: there is no injury severity, medical cost, demand amount, claimant demographics, or litigation history; the agency field is the alleged agency, not an adjudicated liability finding.
- The cohort is limited to FY2017-FY2020 so every claim has a full three-year follow-up; later claims are censored.
- The dataset is refreshed annually and the 2025-01-13 snapshot may not include later corrections; the Socrata portal may rate-limit or block non-browser clients, so use a normal User-Agent and cache the downloaded file.
- Disposition amounts are gross settlement amounts, not inflation-adjusted or net of liens and costs; the binary target ignores amount magnitude.
- Upstream records remain subject to NYC Open Data Law; any CC0 dedication applies only to our derived construction code and labels, not to the upstream dataset.
- Current-vintage retrospective ledger: no historical as-of snapshots or full-row availability ledger were supplied. Historical feature availability at each filing date is assumed from the current export, not proven.
- Training labels mature after later cohorts are filed. training_label_timing is unverified, so this is not a historical forecasting claim.
- Publisher CLAIM TYPE is a subject-matter taxonomy, not literal PI or PD codes. The repair treats a parenthesized (PI) suffix as personal injury and unsuffixed values as property damage; that mapping is an assumption from observed value naming, not a publisher data dictionary read in this phase. The frozen PI-or-PD population is implemented by retaining all filed tort claims with complete filing-time fields.
- Claims with no qualifying positive settlement but with ambiguous settlement evidence are excluded as unknown rather than labeled negative.
- Multiple FILED rows for a claim are collapsed by first source-order FILED record; conflicting agency, borough or claim-type values in duplicate FILED records are counted but not reconciled.
- The source ledger can contain claims only as SETTLED; those are outside the FILED cohort.
- Features are coarse and omit injury severity, demand, medical cost and litigation history; AGENCY is alleged responsibility, not adjudicated liability.
- DISPOSITION AMOUNT is gross and not inflation-adjusted; the binary target ignores amount magnitude.
- No persistence score column is available; persistence reference is null.
- The annual current snapshot may omit later corrections, and Socrata access can rate-limit.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
