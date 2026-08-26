# Data Readiness and Scale Plan

## The honest answer

The original sprint plan was too optimistic about data. EIA-930 and CAMPD have
many rows, but a long hourly panel is not automatically a large independent
training set. Adjacent 24-hour forecast windows overlap heavily, and multiple
candidate sites inside one BA would repeat the same grid trajectory.

For example, six complete years contain 52,608 hours. Seven BAs therefore yield
only about 367,000 nominal hourly forecast origins before missing-data and
feature-availability filters. Those are useful for an adapter prototype, but
they do not justify pretending that we have 367,000 independent examples or
running a 114M-parameter full fine-tune for days without measuring throughput
and validation progress.

The GPU clock must start **after** the data inventory, label audit, and sample
count are known. The `$1,000` Modal budget is a ceiling for parallel experiments,
not a reason to keep a bad or exhausted run alive.

## What V0 must contain

Each retained forecast origin is identified by:

```text
BA ID
candidate site ID and coordinates
forecast cutoff timestamp in UTC
source snapshot/version
```

At cutoff `t`, the sample contains:

```text
observed grid history through t
12 two-hour energy tokens covering the previous 24 hours
24-hour and 168-hour lag features
hour-of-day and day-of-week features
future-known inputs with their publication/availability timestamps
24 hourly carbon targets from t+1 through t+24
load, renewable-share, and fossil-generation auxiliary targets
```

The primary V0 target is explicitly:

```text
average operational BA carbon intensity in gCO₂/kWh
```

It is not marginal intensity, lifecycle intensity, or a claim about the
carbon content of a particular retail electricity contract.

## Cohort policy: do not train on seven BAs by default

The first pass should inventory **all** EIA-930 BAs, then qualify a training
cohort from measured coverage. The earlier four-to-eight-BA idea is a
development/debug cohort and a possible final evaluation cohort, not a ceiling
on the training data.

Use these as planning thresholds, not fabricated guarantees:

- Target at least **20 independent BA time series** for the geographic
  generalization experiment.
- Target at least **1 million valid V0 forecast origins** after all joins and
  filters. Twenty BAs with complete 2019–2024 coverage would produce roughly
  1.05 million nominal origins before filtering.
- Require at least three continuous training years for a BA, with the full
  2019–2024 period preferred.
- Keep enough held-out BAs to evaluate geography without reducing the training
  cohort to a handful of series.
- Never increase the count by copying one BA under multiple fake site IDs. Site
  multiplication is only legitimate after native EO/site features are actually
  present.

If the data inventory falls below those targets, V0 can still be a useful
adapter pilot, but it must be labeled as a small-panel result. Do not spend the
full GPU budget or claim broad cross-BA transfer until more eligible BAs or a
better label source are available.

## Acquisition plan

### 1. Probe schemas before bulk download

For each source, download a small known date range and verify field names,
units, timestamps, revisions, and pagination. Save the probe response and
schema hash in the manifest.

Do not build the training loader around live API calls. The loader consumes
frozen local artifacts.

### 2. Download EIA-930 efficiently

Use EIA's historical bulk operating-data files for 2019 onward. Download and
freeze the source files before transformation; this pipeline does not make
live API requests for metadata, discovery, or spot checks.

Collect and normalize:

- Actual demand.
- Day-ahead demand forecast.
- Total net generation.
- Generation by energy source.
- Total interchange.
- Directional interchange between neighboring BAs.

Record the publication/availability semantics for every forecast field. A
finalized historical forecast value may not be treated as known at `t` merely
because it is present in a downloaded file today.

Expected outputs:

```text
data/raw/eia930/<snapshot>/
data/processed/eia930_hourly.parquet
data/manifests/eia930_<snapshot>.json
```

### 3. Download CAMPD in bulk, then reduce

CAMPD hourly data are plant/unit level and can be much larger than the BA panel.
Do not retrieve six years through one-row-at-a-time pagination. Use EPA bulk
files only, cache the original files, and filter to qualified facilities after
the year-specific mapping is available.

Collect at least:

- Hourly CO₂ mass.
- Hourly heat input and generation fields where available.
- Facility/unit identifiers.
- Facility and unit metadata needed for mapping and quality flags.

Record whether the value is reported or apportioned by EPA. CAMPD is a label
source in V0, never an input feature whose publication delay could leak future
information.

Expected outputs:

```text
data/raw/campd/<snapshot>/
data/processed/campd_hourly_selected.parquet
data/manifests/campd_<snapshot>.json
```

### 4. Build a year-specific plant-to-BA crosswalk

Do not apply one current mapping to all historical years. BA assignments,
ownership, and facility relationships can change. Build and audit a mapping
for each label year using eGRID historical releases plus the relevant EPA/EIA
facility metadata.

The crosswalk must preserve:

```text
plant/facility identifier
unit identifier where applicable
BA code
valid-from and valid-to year
mapping source and source version
mapping confidence/exception flag
```

Use eGRID for metadata, annual sanity checks, and coverage context. It is not a
replacement for hourly CAMPD emissions.

Expected output:

```text
data/processed/plant_ba_crosswalk_yearly.parquet
data/processed/plant_ba_mapping_audit.parquet
```

### 5. Construct labels with explicit coverage versions

Aggregate CAMPD emissions by BA and hour, join to EIA generation, and preserve
quality flags. The label builder must distinguish at least:

```text
campd_observed_co2
coverage_adjusted_co2 (only if a declared method is implemented)
label_coverage_fraction
label_quality_code
```

Do not silently call CAMPD-observed emissions total U.S. power-sector
emissions. If non-CAMPD fossil generation is estimated using eGRID rates or
other factors, version that estimator, quantify its uncertainty, and keep the
observed and adjusted labels separately available for sensitivity analysis.

For every BA/year, report:

- Hours with a valid generation denominator.
- Hours with valid CAMPD coverage.
- Emissions coverage fraction and missing runs.
- Mapping exceptions.
- Negative/impossible/extreme values.
- Hours dropped from the training sample and why.

The primary label formula remains:

$$
CI_{BA,t} =
\frac{CO_{2,BA,t}}{Generation_{BA,t}}.
$$

Expected outputs:

```text
data/processed/ba_carbon_intensity_hourly.parquet
data/processed/label_quality.parquet
data/manifests/label_definition_v0.json
reports/label_quality_v0.md
```

## As-of-time and leakage rules

The data builder must keep two times wherever they differ:

```text
observation_time: when the physical hour occurred
available_time: when the value could have been used by the forecaster
```

Apply the following rules:

- Actual demand, generation, and interchange are usable only after their
  declared reporting availability.
- Day-ahead demand forecasts are usable for future hours only when their
  publication time is before the forecast cutoff.
- CAMPD publication time is irrelevant to features because CAMPD is labels
  only; it must never be used as a contemporaneous input.
- eGRID and plant metadata are static/as-of-year covariates and need a version
  dated no later than the forecast origin.
- Split raw timelines before windowing. Purge any train window whose target
  interval crosses validation or test boundaries.
- Fit normalization, mappings, category vocabularies, and imputation rules on
  training data only.

Create an automated as-of audit that fails if any feature has
`available_time > cutoff`.

## Materialization and scale accounting

The dataset should be materialized in layers so data debugging does not require
re-downloading sources:

```text
raw external snapshots        ignored, checksummed in manifests
source-normalized records     column/unit/timestamp normalized
BA hourly panel               EIA features and interchange
hourly label panel            emissions, generation, quality flags
forecast origins              leakage-safe joined inputs/targets
model shards                  train/validation/test tensors
```

Every build must emit a volume report containing:

```text
number of source files and total bytes
source row counts before/after filtering
number of facilities/units/BAs
minimum and maximum timestamp
hour coverage by BA and year
number of valid forecast origins by split
number of origins per BA
number of BA-days and BA-weeks
feature/label missingness
number of flagged and dropped origins
```

This lets us distinguish a genuinely broad panel from a large file full of
repeated or unusable rows.

## Window count is not independent data

Hourly windows are intentionally useful for optimization, but adjacent windows
share most of their history and often their target interval. Track both:

```text
N_origins: computational training rows
N_BAs: independent geographic series
N_BA_days / N_BA_weeks: less-overlapping evaluation units
```

For training, use stride 1, 2, or 4 only after measuring validation impact. For
validation and test, retain the operational hourly forecast origins. Report
metrics aggregated by BA and contiguous time blocks, not only by raw window
count. Use BA-block or week-block bootstrap intervals if uncertainty is
reported.

## Data-readiness gate before GPU spend

The GPU matrix may launch only when all of these are true:

- EIA-930, CAMPD, and eGRID snapshot hashes are in a manifest.
- The year-specific plant-to-BA crosswalk has no unexplained high-impact
  exceptions.
- The label report separates observed and coverage-adjusted emissions.
- The chosen cohort meets the measured BA/year coverage thresholds.
- A full volume report gives `N_origins`, `N_BAs`, `N_BA_days`, and split counts.
- A sample-level as-of audit passes.
- A debug shard can be rebuilt offline from the manifest.
- A full shard can be streamed from local/Modal storage without API calls.
- The validation and test periods are frozen and have not been used for tuning.

If one of these fails, spend CPU/network time on data repair—not six A100s.

## Compute should be derived from the data

Once `N_train` is known, calculate the per-run budget instead of choosing a
wall-clock duration first:

$$
\text{steps per epoch} =
\left\lceil\frac{N_{train}}{\text{effective batch size}}\right\rceil.
$$

Choose a pre-registered epoch/step budget, measure one epoch on one A100, and
then decide how many independent seeds and ablations fit in the `$1,000`
envelope. Stop a run when it has converged, exhausted the pre-registered
schedule, or failed a gate. More GPU-hours cannot create new information from
a seven-BA panel.

The six-lane Modal plan in
[`COMPUTE_SPRINT.md`](COMPUTE_SPRINT.md) is therefore conditional:

- Six lanes are appropriate only when there are six distinct registered runs
  and enough data to support them.
- If there are fewer eligible BAs or only a few hundred thousand origins,
  prioritize adapter warm-up, seeds, and data collection rather than long full
  fine-tunes.
- A full fine-tune should be compared at equal optimizer steps and data passes,
  not equal dollars spent.

## Sources to pin in the manifest

- [EIA electric system operating data](https://www.eia.gov/opendata/browser/electricity/rto)
- [EIA API v2 documentation](https://www.eia.gov/opendata/documentation/APIv2.1.0.pdf)
- [EPA Clean Air Markets API portal](https://www.epa.gov/power-sector/cam-api-portal)
- [EPA hourly CAMPD download guidance](https://www.epa.gov/air-emissions-inventories/where-can-i-download-hourly-emissions-data-continuous-monitoring)
- [EPA eGRID detailed data](https://www.epa.gov/egrid/detailed-data)
- [EPA historical eGRID data](https://www.epa.gov/egrid/historical-egrid-data)
