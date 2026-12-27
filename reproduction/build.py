from __future__ import annotations

from pathlib import Path
import hashlib
from collections import Counter

import numpy as np
import pandas as pd

from source_io import fetch

SOURCE_URL = 'https://data.cityofnewyork.us/api/v3/views/ex6k-ym48/export.csv?accessType=DOWNLOAD'
SOURCE_NAME = 'nyc_claims_report_ex6k_ym48.csv'
EXPECTED = ['FISCAL YEAR (FY)', 'CLAIM #', 'BOROUGH', 'OCCURRENCE DATE', 'FILED DATE', 'CLAIM TYPE', 'DISPOSITION DATE', 'DISPOSITION AMOUNT', 'AGENCY', 'CLAIM ACTION']
FEATURES = ['claim_type', 'borough', 'agency', 'occurrence_month', 'days_to_file', 'filed_month']
TARGET = 'paid_settlement_3y'
ID_COLUMN = 'claim_id'
TIME_COLUMN = 'filed_date'
OUTPUT_COLUMNS = [ID_COLUMN, TIME_COLUMN] + FEATURES + [TARGET]
TRAIN_START = pd.Timestamp('2016-07-01')
TRAIN_END = pd.Timestamp('2018-07-01')
EVAL_END = pd.Timestamp('2019-07-01')
HOLDOUT_END = pd.Timestamp('2020-07-01')
SNAPSHOT_END = pd.Timestamp('2023-06-30')


def _check(name, observed, expected, passed, kind=None):
    item = {'check': str(name), 'observed': str(observed), 'expected': str(expected), 'passed': bool(passed)}
    if kind is not None:
        item['kind'] = str(kind)
    return item


def _bounded(value, limit=4000):
    return str(value)[:limit]


def _field_failure(message, observed_header, missing, member):
    text = message + '. Observed source headers were ' + repr(list(observed_header)) + '. Missing required names were ' + repr(list(missing)) + '. Selected source file was ' + str(member) + '.'
    return AssertionError(_bounded(text))


def _clean_text(series):
    text = series.astype(str).str.strip()
    return text.mask(text.str.upper().isin(['', 'NA', 'N/A', 'NULL', 'NONE', 'NAN']))


def _claim_key(series):
    text = _clean_text(series).str.upper().str.replace(' ', '', regex=False)
    return text.fillna('')


def _parse_dates(series):
    text = _clean_text(series)
    parsed = pd.to_datetime(text, errors='coerce')
    try:
        if parsed.dt.tz is not None:
            parsed = parsed.dt.tz_localize(None)
    except Exception:
        pass
    return parsed.dt.normalize()


def _parse_amounts(series):
    text = _clean_text(series)
    text = text.str.replace('$', '', regex=False)
    text = text.str.replace(',', '', regex=False)
    text = text.str.replace(' ', '', regex=False)
    paren = text.str.startswith('(', na=False) & text.str.endswith(')', na=False)
    text = text.str.replace('(', '', regex=False)
    text = text.str.replace(')', '', regex=False)
    values = pd.to_numeric(text, errors='coerce')
    values = values.where(~paren, -values.abs())
    return values


def build(output: Path, cache: Path):
    output = Path(output)
    cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)

    local = Path(fetch(SOURCE_URL, cache, SOURCE_NAME))
    checks = []
    if not local.is_file() or local.stat().st_size == 0:
        raise AssertionError('Source download was missing or empty. Selected source file was ' + local.name + '.')

    digest = hashlib.sha256()
    with local.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    source_sha = digest.hexdigest()
    checks.append(_check('Source download resolves to a nonempty local CSV', 'size bytes ' + str(local.stat().st_size) + ' and sha256 ' + source_sha, 'source_io.fetch returns the cached publisher CSV', local.stat().st_size > 0))

    observed_header = [str(column) for column in pd.read_csv(local, nrows=0, encoding='utf-8-sig').columns]
    missing = [name for name in EXPECTED if name not in observed_header]
    checks.append(_check('Required publisher field names are present in the source header', 'observed headers ' + repr(observed_header), 'required names ' + repr(EXPECTED), len(missing) == 0))
    if missing:
        raise _field_failure('Required publisher field names were missing', observed_header, missing, local.name)

    action_counts = Counter()
    frames = []
    offset = 0
    for chunk in pd.read_csv(local, dtype=str, keep_default_na=False, chunksize=50000, encoding='utf-8-sig', usecols=EXPECTED):
        chunk = chunk.copy()
        for name in EXPECTED:
            chunk[name] = chunk[name].astype(str).str.strip()
        actions = chunk['CLAIM ACTION'].str.upper()
        action_counts.update(actions.value_counts().to_dict())
        keep = actions.isin(['FILED', 'SETTLED'])
        if bool(keep.any()):
            selected = chunk.loc[keep, EXPECTED].copy()
            selected['_claim_action'] = actions.loc[keep].to_numpy()
            selected['_source_order'] = np.arange(offset, offset + len(chunk), dtype=np.int64)[keep.to_numpy()]
            frames.append(selected)
        offset += len(chunk)

    if not frames:
        raise AssertionError(_bounded('No FILED or SETTLED records were read. Observed source headers were ' + repr(observed_header) + '. Selected source file was ' + local.name + '.'))

    rows = pd.concat(frames, ignore_index=True)
    filed_actions = int(action_counts.get('FILED', 0))
    settled_actions = int(action_counts.get('SETTLED', 0))
    other_actions = {str(key): int(value) for key, value in sorted(action_counts.items()) if key not in ('FILED', 'SETTLED')}
    action_ok = filed_actions > 0 and settled_actions > 0
    checks.append(_check('Claim action values provide filed records and later settlement records', 'counts ' + repr(dict(sorted(action_counts.items()))) + ' and other counts ' + repr(other_actions), 'FILED records define the cohort and SETTLED records supply labels; other action values are counted and not used', action_ok))
    if not action_ok:
        raise AssertionError(_bounded('Source lacked usable FILED or SETTLED records. Observed action counts were ' + repr(dict(sorted(action_counts.items()))) + '. Selected source file was ' + local.name + '.'))

    filed = rows.loc[rows['_claim_action'] == 'FILED'].copy()
    settled = rows.loc[rows['_claim_action'] == 'SETTLED'].copy()
    filed['claim_id'] = _claim_key(filed['CLAIM #'])
    settled['claim_id'] = _claim_key(settled['CLAIM #'])
    filed['filed_dt'] = _parse_dates(filed['FILED DATE'])
    filed['occ_dt'] = _parse_dates(filed['OCCURRENCE DATE'])
    filed['claim_type_norm'] = _clean_text(filed['CLAIM TYPE']).str.upper()
    filed['borough_norm'] = _clean_text(filed['BOROUGH'])
    filed['agency_norm'] = _clean_text(filed['AGENCY'])

    type_counts = {str(key): int(value) for key, value in filed['claim_type_norm'].value_counts(dropna=False).to_dict().items()}
    blank_type_filed = int(filed['claim_type_norm'].isna().sum())
    pi_marker_filed = int((filed['claim_type_norm'].fillna('').str.contains(r'\(PI\)', regex=True) | filed['claim_type_norm'].fillna('').eq('PERSONAL INJURY')).sum())
    pd_marker_filed = int(len(filed) - pi_marker_filed - blank_type_filed)
    type_ok = bool(pi_marker_filed > 0 and pd_marker_filed > 0)
    checks.append(_check('Claim type values are classified by the publisher PI suffix without requiring literal PI or PD codes', 'filed claim type counts ' + repr(type_counts) + '; personal-injury-marked rows ' + str(pi_marker_filed) + '; unsuffixed property-damage rows ' + str(pd_marker_filed) + '; blank claim types ' + str(blank_type_filed), 'CLAIM TYPE is a subject-matter taxonomy; a (PI) suffix marks personal injury and unsuffixed values are treated as property damage; both classes are present; blanks are excluded from the cohort', type_ok))
    if not type_ok:
        raise AssertionError(_bounded('No filed records carried a usable claim type under the publisher suffix convention. Observed claim type counts were ' + repr(type_counts) + '. Selected source file was ' + local.name + '.'))

    missing_id = int(filed['claim_id'].eq('').sum())
    missing_filed = int(filed['filed_dt'].isna().sum())
    missing_occ = int(filed['occ_dt'].isna().sum())
    missing_borough = int(filed['borough_norm'].isna().sum())
    missing_agency = int(filed['agency_norm'].isna().sum())
    missing_type = int(filed['claim_type_norm'].isna().sum())

    in_window = filed['filed_dt'].ge(TRAIN_START) & filed['filed_dt'].lt(HOLDOUT_END)
    eligible = filed['claim_id'].ne('') & filed['filed_dt'].notna() & filed['occ_dt'].notna() & filed['borough_norm'].notna() & filed['agency_norm'].notna() & filed['claim_type_norm'].notna() & in_window
    filed_pop = filed.loc[eligible].copy()
    if filed_pop.empty:
        raise AssertionError(_bounded('No FILED records satisfied the frozen cohort rules. Missing counts were ' + repr({'claim_id': missing_id, 'filed_date': missing_filed, 'occurrence_date': missing_occ, 'borough': missing_borough, 'agency': missing_agency, 'claim_type': missing_type}) + '. Observed source headers were ' + repr(observed_header) + '. Selected source file was ' + local.name + '.'))

    filed_pop = filed_pop.sort_values('_source_order', kind='mergesort')
    duplicate_filed_rows = int(filed_pop['claim_id'].duplicated(keep='first').sum())
    duplicate_groups = filed_pop.loc[filed_pop['claim_id'].duplicated(keep=False)]
    if len(duplicate_groups):
        agency_conflicts = int(duplicate_groups.groupby('claim_id')['agency_norm'].nunique().gt(1).sum())
        borough_conflicts = int(duplicate_groups.groupby('claim_id')['borough_norm'].nunique().gt(1).sum())
        type_conflicts = int(duplicate_groups.groupby('claim_id')['claim_type_norm'].nunique().gt(1).sum())
    else:
        agency_conflicts = 0
        borough_conflicts = 0
        type_conflicts = 0
    cohort = filed_pop.drop_duplicates('claim_id', keep='first').copy()

    cohort_type = cohort['claim_type_norm']
    cohort_pi_mask = cohort_type.str.contains(r'\(PI\)', regex=True) | cohort_type.eq('PERSONAL INJURY')
    cohort_pi_count = int(cohort_pi_mask.sum())
    cohort_type_blank = int(cohort_type.isna().sum())
    cohort_pd_count = int(len(cohort) - cohort_pi_count - cohort_type_blank)
    cohort_type_ok = bool(cohort_pi_count > 0 and cohort_pd_count > 0 and cohort_type_blank == 0)
    checks.append(_check('Cohort claim type values remain classified after filing-time filters', 'cohort personal-injury-marked rows ' + str(cohort_pi_count) + '; unsuffixed property-damage rows ' + str(cohort_pd_count) + '; blank claim types ' + str(cohort_type_blank), 'both PI and PD classes present in the fixed cohort; no blank claim type on included rows', cohort_type_ok))
    if not cohort_type_ok:
        raise AssertionError(_bounded('Cohort claim type classification failed. Observed personal-injury rows ' + str(cohort_pi_count) + ' and property-damage rows ' + str(cohort_pd_count) + ' and blank types ' + str(cohort_type_blank) + '. Selected source file was ' + local.name + '.'))

    included_missing = {'claim_id': int(cohort['claim_id'].eq('').sum()), 'filed_date': int(cohort['filed_dt'].isna().sum()), 'occurrence_date': int(cohort['occ_dt'].isna().sum()), 'borough': int(cohort['borough_norm'].isna().sum()), 'agency': int(cohort['agency_norm'].isna().sum()), 'claim_type': int(cohort['claim_type_norm'].isna().sum())}
    required_ok = all(value == 0 for value in included_missing.values())
    checks.append(_check('Required filing-time fields are populated on cohort rows', 'source exclusions ' + repr({'claim_id': missing_id, 'filed_date': missing_filed, 'occurrence_date': missing_occ, 'borough': missing_borough, 'agency': missing_agency, 'claim_type': missing_type}) + ' and included missing ' + repr(included_missing), 'missing source values exclude a row from the cohort; no missing value is filled with zero', required_ok))
    if not required_ok:
        raise AssertionError(_bounded('Required fields were missing on included cohort rows. Included missing counts were ' + repr(included_missing) + '. Observed source headers were ' + repr(observed_header) + '. Selected source file was ' + local.name + '.'))

    id_ok = len(cohort) == cohort['claim_id'].nunique() and len(cohort) > 0
    checks.append(_check('Cohort has one FILED row per normalized claim number', 'filed cohort records ' + str(len(filed_pop)) + ', unique claims ' + str(cohort['claim_id'].nunique()) + ', duplicate FILED rows collapsed ' + str(duplicate_filed_rows) + ', agency conflicts ' + str(agency_conflicts) + ', borough conflicts ' + str(borough_conflicts) + ', claim-type conflicts ' + str(type_conflicts), 'one row per claim; first FILED record in source order is retained', id_ok))
    if not id_ok:
        raise AssertionError(_bounded('Cohort deduplication did not produce one row per claim. Observed rows ' + str(len(cohort)) + ' and unique claims ' + str(cohort['claim_id'].nunique()) + '. Selected source file was ' + local.name + '.'))

    cohort['filed_date'] = cohort['filed_dt'].dt.strftime('%Y-%m-%d')
    cohort['occurrence_month'] = cohort['occ_dt'].dt.strftime('%Y-%m')
    cohort['filed_month'] = cohort['filed_dt'].dt.strftime('%Y-%m')
    cohort['days_to_file'] = (cohort['filed_dt'] - cohort['occ_dt']).dt.days
    cohort['claim_type'] = cohort['claim_type_norm']
    cohort['borough'] = cohort['borough_norm']
    cohort['agency'] = cohort['agency_norm']
    negative_days = int((cohort['days_to_file'] < 0).sum())
    min_days = int(cohort['days_to_file'].min())
    chronology_ok = bool(cohort['days_to_file'].notna().all() and (cohort['days_to_file'] == (cohort['filed_dt'] - cohort['occ_dt']).dt.days).all())
    checks.append(_check('days_to_file uses publisher occurrence and filing dates without sign correction', 'negative day values ' + str(negative_days) + ' and minimum ' + str(min_days), 'FILED DATE minus OCCURRENCE DATE in calendar days; negative source chronology is retained and reported', chronology_ok))
    if not chronology_ok:
        raise AssertionError(_bounded('days_to_file derivation did not match the date difference. Observed negative days ' + str(negative_days) + ' and minimum ' + str(min_days) + '. Selected source file was ' + local.name + '.'))

    settled['settled_dt'] = _parse_dates(settled['DISPOSITION DATE'])
    settled['settlement_amount'] = _parse_amounts(settled['DISPOSITION AMOUNT'])
    cohort_ids = set(cohort['claim_id'])
    settled_in = settled.loc[settled['claim_id'].isin(cohort_ids)].copy()
    cohort['cutoff'] = cohort['filed_dt'] + pd.DateOffset(years=3)
    cutoffs = cohort.set_index('claim_id')['cutoff']
    settled_in['cutoff'] = pd.to_datetime(settled_in['claim_id'].map(cutoffs), errors='coerce').dt.normalize()

    settled_rows_total = int(len(settled))
    settled_rows_joined = int(len(settled_in))
    settled_claim_ids = set(settled['claim_id'])
    settled_only_claims = len(settled_claim_ids - cohort_ids)
    cohort_with_any_settled = int(settled_in['claim_id'].nunique())
    join_ok = settled_rows_joined > 0 and cohort_with_any_settled > 0
    checks.append(_check('Settlement records join to filed claims by normalized claim number', 'settled rows ' + str(settled_rows_total) + ', joined rows ' + str(settled_rows_joined) + ', cohort claims with settlement rows ' + str(cohort_with_any_settled) + ', settled-only claims excluded ' + str(settled_only_claims), 'SETTLED rows for cohort claims supply labels; claims appearing only as SETTLED are outside the frozen population', join_ok))
    if not join_ok:
        raise _field_failure('Settlement join-key check produced no usable label evidence', observed_header, [], local.name)

    amount = settled_in['settlement_amount']
    settled_dt = settled_in['settled_dt']
    cutoff = settled_in['cutoff']
    date_missing = settled_dt.isna()
    amount_missing = amount.isna()
    positive_row = amount.gt(0) & settled_dt.notna() & settled_dt.le(cutoff)
    ambiguous_row = (amount_missing & (date_missing | settled_dt.le(cutoff))) | (amount.gt(0) & date_missing)
    positive_ids = set(settled_in.loc[positive_row, 'claim_id'].tolist())
    ambiguous_ids = set(settled_in.loc[ambiguous_row, 'claim_id'].tolist())
    unknown_ids = ambiguous_ids - positive_ids

    cohort_all = len(cohort)
    cohort_labeled = cohort.loc[~cohort['claim_id'].isin(unknown_ids)].copy()
    cohort_labeled[TARGET] = cohort_labeled['claim_id'].isin(positive_ids).astype('int64')
    shipped = len(cohort_labeled)
    unknown_count = len(unknown_ids)
    positive_count = len(positive_ids)
    negative_count = len(set(cohort['claim_id']) - positive_ids - unknown_ids)
    unknown_ok = (unknown_count == cohort_all - shipped) and unknown_ids.isdisjoint(set(cohort_labeled['claim_id']))
    checks.append(_check('Unknown settlement outcomes are excluded instead of labeled negative', 'positive claims ' + str(positive_count) + ', negative claims ' + str(negative_count) + ', unknown claims excluded ' + str(unknown_count) + ', ambiguous claim IDs ' + str(len(ambiguous_ids)), 'claims with ambiguous positive or unparseable settlement evidence and no qualifying positive settlement are excluded from shipped rows, never assigned 0', unknown_ok))
    if not unknown_ok:
        raise AssertionError(_bounded('Unknown settlement evidence handling failed. Observed unknown claim count ' + str(unknown_count) + ' and shipped rows ' + str(shipped) + '. Selected source file was ' + local.name + '.'))

    pos_rows = settled_in.loc[positive_row].copy()
    if len(pos_rows):
        pos_date_min = str(pos_rows['settled_dt'].min().date())
        pos_date_max = str(pos_rows['settled_dt'].max().date())
        pos_ok = bool(pos_rows['settled_dt'].notna().all() and (pos_rows['settled_dt'] <= pos_rows['cutoff']).all())
    else:
        pos_date_min = 'none'
        pos_date_max = 'none'
        pos_ok = False
    checks.append(_check('Every positive label has settlement evidence inside the fixed horizon', 'positive settlement rows ' + str(len(pos_rows)) + ' with dates ' + pos_date_min + ' to ' + pos_date_max, 'at least one positive DISPOSITION AMOUNT with DISPOSITION DATE on or before FILED DATE plus three years', pos_ok))
    if not pos_ok:
        raise AssertionError(_bounded('No positive settlement evidence was found inside the fixed horizon. Positive rows ' + str(len(pos_rows)) + '. Selected source file was ' + local.name + '.'))

    min_filed = cohort['filed_dt'].min()
    max_filed = cohort['filed_dt'].max()
    min_cutoff = cohort['cutoff'].min()
    max_cutoff = cohort['cutoff'].max()
    leap_cutoff = (pd.Timestamp('2020-02-29') + pd.DateOffset(years=3)).normalize()
    unit_ok = bool(max_cutoff <= SNAPSHOT_END and leap_cutoff == pd.Timestamp('2023-02-28'))
    checks.append(_check('Label horizon is three calendar years in day units', 'filed range ' + str(min_filed.date()) + ' to ' + str(max_filed.date()) + '; cutoff range ' + str(min_cutoff.date()) + ' to ' + str(max_cutoff.date()) + '; leap example 2020-02-29 to ' + str(leap_cutoff.date()), 'FILED DATE plus three calendar years, with cohort windows closing on or before 2023-06-30; a fixed 1095-day count is not used', unit_ok, kind='unit'))
    if not unit_ok:
        raise AssertionError(_bounded('Three-calendar-year label horizon check failed. Cutoff range was ' + str(min_cutoff) + ' to ' + str(max_cutoff) + '. Selected source file was ' + local.name + '.'))

    cohort_labeled = cohort_labeled.reset_index(drop=True)
    out = pd.DataFrame({'claim_id': cohort_labeled['claim_id'].astype(str).to_numpy(), 'filed_date': cohort_labeled['filed_dt'].dt.strftime('%Y-%m-%d').to_numpy(), 'claim_type': cohort_labeled['claim_type'].astype(str).to_numpy(), 'borough': cohort_labeled['borough'].astype(str).to_numpy(), 'agency': cohort_labeled['agency'].astype(str).to_numpy(), 'occurrence_month': cohort_labeled['occ_dt'].dt.strftime('%Y-%m').to_numpy(), 'days_to_file': cohort_labeled['days_to_file'].astype('int64').to_numpy(), 'filed_month': cohort_labeled['filed_dt'].dt.strftime('%Y-%m').to_numpy(), TARGET: cohort_labeled[TARGET].astype('int64').to_numpy()})

    columns_ok = list(out.columns) == OUTPUT_COLUMNS
    checks.append(_check('Shipped columns match the declared ID, time, feature and target names', 'columns ' + repr(list(out.columns)), 'exact output names ' + repr(OUTPUT_COLUMNS), columns_ok))
    if not columns_ok:
        raise AssertionError(_bounded('Shipped columns did not match the declaration. Observed columns were ' + repr(list(out.columns)) + ' and expected names were ' + repr(OUTPUT_COLUMNS) + '.'))

    feature_missing = {}
    for name in FEATURES:
        series = out[name]
        missing = int(series.isna().sum())
        if series.dtype == object:
            missing += int(series.astype(str).str.strip().eq('').sum())
        feature_missing[name] = missing
    feature_ok = all(value == 0 for value in feature_missing.values()) and all(out[name].notna().any() for name in FEATURES)
    checks.append(_check('Declared feature columns are populated on shipped rows', 'missing counts ' + repr(feature_missing), 'no declared feature is shipped empty; missing source values were excluded, never encoded as zero', feature_ok))
    if not feature_ok:
        raise AssertionError(_bounded('A declared feature was empty or missing on shipped rows. Missing counts were ' + repr(feature_missing) + '.'))

    target_counts = {int(key): int(value) for key, value in out[TARGET].value_counts().sort_index().to_dict().items()}
    target_ok = bool(out[TARGET].notna().all() and set(out[TARGET].unique()).issubset({0, 1}))
    checks.append(_check('Target column is binary and complete', 'value counts ' + repr(target_counts), 'exactly 0 and 1 with no missing target rows', target_ok))
    if not target_ok:
        raise AssertionError(_bounded('Target column was not binary and complete. Observed value counts were ' + repr(target_counts) + '.'))

    train_mask = out[TIME_COLUMN].ge(str(TRAIN_START.date())) & out[TIME_COLUMN].lt(str(TRAIN_END.date()))
    eval_mask = out[TIME_COLUMN].ge(str(TRAIN_END.date())) & out[TIME_COLUMN].lt(str(EVAL_END.date()))
    holdout_mask = out[TIME_COLUMN].ge(str(EVAL_END.date())) & out[TIME_COLUMN].lt(str(HOLDOUT_END.date()))
    assigned = train_mask | eval_mask | holdout_mask
    split_counts = {'train': int(train_mask.sum()), 'eval': int(eval_mask.sum()), 'holdout': int(holdout_mask.sum())}
    split_ok = bool(assigned.all())
    checks.append(_check('Every shipped row falls in exactly one fixed half-open split', 'row counts ' + repr(split_counts) + ' and unassigned ' + str(int((~assigned).sum())), 'train from 2016-07-01 to 2018-07-01, eval from 2018-07-01 to 2019-07-01, holdout from 2019-07-01 to 2020-07-01', split_ok))
    if not split_ok:
        raise AssertionError(_bounded('Some shipped rows fell outside the fixed split windows. Split counts were ' + repr(split_counts) + ' and unassigned rows were ' + str(int((~assigned).sum())) + '.'))

    split_class = {}
    split_class_ok = True
    for name, mask in [('train', train_mask), ('eval', eval_mask), ('holdout', holdout_mask)]:
        values = out.loc[mask, TARGET]
        positives = int(values.sum())
        negatives = int(len(values) - positives)
        split_class[name] = {'rows': int(len(values)), 'positives': positives, 'negatives': negatives}
        if len(values) == 0 or positives == 0 or negatives == 0:
            split_class_ok = False
    checks.append(_check('Each fixed split has rows and both target classes', 'class counts ' + repr(split_class), 'nonempty train, eval and holdout with at least one positive and one negative in each', split_class_ok))
    if not split_class_ok:
        raise AssertionError(_bounded('A fixed split was empty or had only one target class. Observed class counts were ' + repr(split_class) + '.'))

    all_ids = out[ID_COLUMN]
    stable_ok = bool(all_ids.notna().all() and all_ids.astype(str).str.strip().ne('').all() and all_ids.is_unique)
    checks.append(_check('Stable claim IDs are unique and nonempty across all splits', 'rows ' + str(len(out)) + ', unique IDs ' + str(all_ids.nunique()) + ', blank IDs ' + str(int(all_ids.astype(str).str.strip().eq('').sum())), 'one stable claim_id per shipped claim and no overlap across splits', stable_ok))
    if not stable_ok:
        raise AssertionError(_bounded('Claim IDs were not unique and nonempty. Observed rows ' + str(len(out)) + ' and unique IDs ' + str(all_ids.nunique()) + '.'))

    failed = [item for item in checks if not item['passed']]
    if failed:
        message = ' ; '.join(item['check'] + ' observed ' + item['observed'] + ' expected ' + item['expected'] for item in failed)
        raise AssertionError(_bounded(message))

    def _write(frame, target_path):
        ordered = frame.sort_values([TIME_COLUMN, ID_COLUMN], kind='mergesort').reset_index(drop=True)
        ordered.to_csv(target_path, index=False)

    _write(out.loc[train_mask], output / 'public' / 'train.csv')
    _write(out.loc[eval_mask], output / 'public' / 'eval.csv')
    _write(out.loc[holdout_mask], output / 'private' / 'holdout.csv')
    return checks
