# Three-Day Compute Sprint

This is the execution plan for turning the clean scaffold into the first
credible result described in [README.md](README.md), while using at most about
$1,000 of Modal GPU compute in one 72-hour window.

The sprint is for the **energy-only V0**. The data-volume, coverage, and
as-of-time requirements are specified in
[`DATA_READINESS.md`](DATA_READINESS.md): do not launch the GPU matrix until
that gate passes.

```text
EIA-930 + EPA CAMPD/eGRID
    -> site/BA samples
    -> OlmoEarth v1.2 Base with a grid-energy adapter
    -> 24 hourly average operational carbon-intensity forecasts
```

It is not the time to build the scheduler, PUE model, frontend, or a complete
EO/weather product. Those are downstream work. The sprint succeeds if the data
contract is reproducible, the model trains end to end, and the pretrained
initialization is compared fairly with an identical random-initialized model.

## Non-negotiable decisions

- **Backbone:** OlmoEarth v1.2 Base. No model tournament and no replacement
  model.
- **Sample:** one candidate site, its supplying balancing authority (BA), a
  forecast cutoff, and the available history at that cutoff.
- **Input:** `grid_energy` with shape `[T, C_grid]`; V0 uses 12 two-hour tokens
  plus 24-hour and 168-hour lag features.
- **Output:** 24 hourly values in `gCO₂/kWh`, plus auxiliary load,
  renewable-share, and fossil-generation forecasts.
- **Label:** average operational BA carbon intensity, not marginal,
  lifecycle, or consumption-based intensity:

  $$
  CI_{BA,t} =
  \frac{\sum_{p \in BA} CO_{2,p,t}}{Generation_{BA,t}}.
  $$

- **Split:** time-based train/validation/test. Target split is 2019–2024 for
  training, 2025 for validation, and 2026 for test once a complete test period
  is available. A BA-held-out split is a second evaluation, not a substitute
  for the temporal split.
- **Reference implementation:** use the local
  [`olmoearth_projects/`](olmoearth_projects/) clone for configuration,
  checkpoint, dataset, and `olmoearth_run` conventions. It is guidance only;
  do not copy its segmentation task into this project.

## The gates: no expensive training before these pass

Every gate produces an inspectable artifact. A failed gate stops the GPU
matrix; it does not trigger a larger run to "see what happens."

### Gate 0 — freeze the experiment contract

Create one versioned configuration, for example
`configs/v0_energy_only.yaml`, containing:

- BA roster and candidate site coordinates.
- Time zone convention: store and join timestamps in UTC.
- Input channels and units.
- History/token/lag construction.
- Forecast horizon and target definition.
- Train, validation, test, and BA-held-out split rules.
- Normalization statistics policy: fit on training data only.
- Seed list, batch size, maximum steps, optimizer, and layer-decay settings.

Also define a run manifest containing the repository commit, configuration
hash, source URLs/query parameters, retrieval timestamps, file checksums, and
checkpoint identifier. No experiment gets a name like `final`; name it from
its actual configuration, for example:

```text
v0-grid-pretrained-stageA-seed01
v0-grid-randominit-stageA-seed01
v0-grid-no-interchange-pretrained-seed01
```

**Exit condition:** changing a feature, split, or label requires changing the
config or manifest; there are no hidden notebook decisions.

### Gate 1 — make the environment and checkpoint boring

Replace the placeholder package dependencies with the pinned versions needed
for the first task:

- PyTorch and CUDA-compatible runtime.
- `olmoearth_pretrain` and the compatible `rslearn` integration.
- `pyarrow`/Polars or equivalent for materialized samples.
- One CPU tree baseline library, not a whole collection of model frameworks.
- Experiment logging and checkpoint storage.

Follow the northstar's `pyproject.toml`, `model.yaml`, and dataset configuration
patterns. Load the official OlmoEarth v1.2 Base checkpoint in a minimal forward
pass before writing the data pipeline around it.

The checkpoint smoke test must record:

- Model ID and checkpoint hash.
- Number of loaded, missing, and unexpected keys.
- The intentional new keys for the grid adapter, auxiliary heads, and forecast
  head.
- Output shape and dtype.
- Peak GPU memory on the selected Modal GPU.

**Exit condition:** the only missing pretrained weights are deliberately new
modules, and a fake batch reaches a `[batch, 24]` carbon output.

### Gate 2 — acquire and freeze the energy data

First inventory all EIA-930 BAs, then qualify the training cohort from
measured coverage. Four to eight BAs may be used for a debug shard or a narrow
pilot, but they are not enough to justify a broad geographic-transfer claim.
Target at least 20 independent BA series and 1 million valid forecast origins
for the full V0; see [`DATA_READINESS.md`](DATA_READINESS.md) for the
qualification rules.

Download and cache, with checksums:

- **EIA-930:** demand, day-ahead demand forecast, generation by source, and
  interchange.
- **EPA CAMPD:** hourly emissions and plant/unit information used to construct
  labels only.
- **eGRID:** plant/BA relationships, plant characteristics, emission-rate
  checks, and coverage metadata.

Use EIA bulk operating-data files and EPA CAMPD bulk downloads for large
history pulls. Download and freeze the source files before transformation;
dataset builders must not make live API requests. Produce
canonical, versioned artifacts rather than making the training loader call
external APIs:

```text
data/manifests/v0_energy_sources.json
data/processed/v0_hourly_grid.parquet
data/processed/v0_hourly_emissions.parquet
data/processed/v0_plant_ba_map.parquet
data/processed/v0_label_quality.parquet
```

The raw and processed data remain ignored locally; the manifests and schema
metadata are versioned.

**Exit condition:** the data inventory reports source bytes/rows, facility and
BA counts, time coverage, valid forecast origins by split, missingness, and
mapping exceptions. The measured cohort meets the declared thresholds (or the
run is explicitly downgraded to a small-panel pilot), and a clean rebuild from
the manifest produces the same row counts and checksums.

### Gate 3 — make the carbon label defensible

Write the label builder before the model. It must explicitly handle:

- UTC conversion and daylight-saving transitions.
- Duplicate or late-arriving hourly records.
- Plant-to-BA mapping versions.
- Generation denominator scope and units.
- Missing emissions or generation.
- Zero/near-zero denominator hours.
- Non-CAMD generation and coverage flags.
- Negative, impossible, or extreme values.
- The difference between direct operating emissions and lifecycle emissions.

Do not use CAMPD publication timing as an input feature. CAMPD is a source for
historical labels; features must be available at the forecast cutoff.
Likewise, only use a day-ahead forecast when its availability timestamp makes
it legitimately known at that cutoff.

Create a quality report with counts by BA and year, missing-hour runs,
coverage-correction counts, and a few manually inspectable days. Compare the
resulting BA intensity against the source-provided rate fields where available,
but do not silently replace the declared formula.

**Exit condition:** the label report explains every dropped or flagged hour,
and the training target is a finite, unit-tested `float32` value for each
retained forecast window.

### Gate 4 — build leakage-safe samples

Implement a deterministic sample builder. For every cutoff `t`, create:

```text
site/BA identity and coordinates
12 energy tokens covering the previous 24 hours in two-hour blocks
aligned x[t], x[t-24h], and x[t-168h] lag features
hour-of-day and day-of-week metadata
future-known features that are genuinely available at t
24 hourly carbon labels from t+1 through t+24
auxiliary future labels for load, renewable share, and fossil generation
```

The core tensor contract should be explicit:

```text
energy_history      [batch, 12, C_grid]
calendar_features   [batch, 12, C_calendar]
future_known        [batch, 24, C_future]
static_features     [batch, C_static]
carbon_target       [batch, 24]
auxiliary_targets   [batch, 24, 3]
```

Every feature also carries an availability timestamp during preprocessing
so future-known forecasts cannot be smuggled into the history branch after the
fact. Do not create extra training rows by repeating one BA under multiple site
IDs; without EO/site features those rows are duplicates.

Use a cutoff-based split. Do not randomly split overlapping hourly windows.
For the geographic experiment, hold out entire BAs and record which BA IDs
are absent from training. Fit feature normalization and category mappings on
training data only.

Materialize a small debug shard and a full training shard. The debug shard
must be sufficient to overfit and must be readable without network access.

**Exit condition:** a sample can be regenerated from `(BA, site, cutoff,
manifest)`, the data volume report gives `N_origins`, `N_BAs`, and BA-day
counts, and an automated as-of test proves that no feature availability
timestamp is later than its cutoff.

### Gate 5 — establish CPU baselines first

Run baselines on the exact same samples and splits:

1. Persistence: repeat the most recent observed carbon value or profile.
2. Seasonal naive: use the corresponding previous-day/previous-week profile as
   a secondary sanity check.
3. One tree baseline: LightGBM or XGBoost with flattened lags, calendar,
   generation mix, demand, and interchange features.

Save predictions, metrics, and configuration—not just console output. Report
MAE and RMSE by horizon, BA, season, and high-intensity event; retain Huber
loss as the training objective for the neural model.

**Exit condition:** the baseline report exists before the neural test set is
opened, and its feature list has an explicit as-of-time audit.

### Gate 6 — implement the smallest real OlmoEarth adapter

Add only the modules required for V0:

```text
src/olmoearth_carbon/data/       schema, ingestion, labels, sample builder
src/olmoearth_carbon/models/     checkpoint wrapper, grid adapter, heads
src/olmoearth_carbon/training/   staged fine-tuning and checkpoint resume
src/olmoearth_carbon/evaluation/ splits, metrics, baselines, reports
configs/                         frozen experiment configs
scripts/                         preparation and launch entry points
```

The grid adapter maps `C_grid` channels into the OlmoEarth embedding width. The
forecast head maps the resulting representation to 24 hourly outputs. Add
auxiliary heads for load, renewable share, and fossil generation. Keep the
backbone token and temporal conventions compatible with the released model;
do not increase the temporal sequence to 168 positions.

Implement two initialization modes with identical code paths after
initialization:

```text
pretrained: load OlmoEarth v1.2 Base, initialize only new modules randomly
random_init: initialize the same complete architecture randomly
```

The random-initialized control must use the same parameter count, data order,
optimizer, schedule, stopping rule, and seed set. Otherwise it is not evidence
about pretraining.

**Exit condition:** both modes pass the same forward, backward, checkpoint
save/load, and deterministic-batch tests.

### Gate 7 — run a cheap training smoke test

Before the matrix:

- Overfit 32–256 samples until carbon loss clearly decreases.
- Verify auxiliary losses are finite and have nonzero gradients.
- Verify Stage A freezes every intended backbone parameter.
- Verify Stage B unfreezes only the planned upper blocks.
- Verify Stage C applies `LayerDecayAdamW` with layer decay `0.65`.
- Kill and resume a job from its checkpoint.
- Measure samples/second and peak memory on Modal.
- Write metrics and predictions to a persistent volume.

Use one A100-80GB for this gate. The model should not require multi-GPU data
parallelism merely to fit; parallel GPUs are for independent experiments.

**Exit condition:** a resumed run matches an uninterrupted run within the
expected floating-point tolerance, and the measured throughput determines the
maximum step budget for the three-day matrix.

## Compute allocation

Modal pricing changes, so verify the [account pricing page](https://modal.com/pricing)
before launch. Using the currently listed approximate rate of **$2.50 per
A100-80GB GPU-hour**:

```text
$1,000 / $2.50 = 400 A100-80GB GPU-hours
```

This is GPU-only math; Modal can also charge for CPU, memory, storage, and
network resources. Use a hard GPU ceiling of **$960** and keep $40 for retries
or incidental usage:

```text
smoke and throughput:  24 GPU-hours  = about $60
core comparison:      288 GPU-hours  = about $720
ablations/retries:     72 GPU-hours  = about $180
                                       --------
                                       384 GPU-hours = about $960
```

The wall-clock layout is up to six independent A100-80GB lanes:

```text
6 lanes × 4 hours   smoke/calibration
6 lanes × 48 hours  core matrix
6 lanes × 12 hours  ablations or reruns
```

This schedule is conditional on the measured data inventory. Do not keep a
model running just to consume the clock: derive its steps from `N_train`,
effective batch size, and a pre-registered number of data passes. If the cohort
is too small or a run has converged, use the lane for another registered seed,
ablation, or data-quality rerun instead.

Do not launch six GPUs for one DDP job by default. Assign one experiment to
one GPU so the sprint produces comparisons and seeds instead of only a faster
single curve. Set Modal function timeouts and an account/environment budget so
a hung job cannot consume the reserve.

## Core experiment matrix

Launch this only after Gates 0–7. The exact step count comes from both the
measured dataset size and throughput; every run gets the same pre-registered
data-pass/step budget.

### Required runs

- Pretrained OlmoEarth + `grid_energy`, Stage A.
- Pretrained OlmoEarth + `grid_energy`, then Stage B/C.
- Random-initialized identical architecture, Stage A/B/C.
- Persistence and tree baselines from Gate 5.
- At least three seeds for the pretrained/random comparison if throughput
  allows; otherwise run two seeds and label the result preliminary.

### First energy ablations

- Remove interchange features.
- Remove plant/static characteristics.
- Remove 24-hour and 168-hour lags while retaining recent history.
- Remove auxiliary losses.
- Remove pretrained initialization (the random-init control).

Weather and native Earth-observation ablations are **not claimed complete in
this sprint** if those modalities have not yet been implemented. They belong
to the next sprint after the V0 adapter is stable.

## Three-day operating schedule

### Before the clock starts

Complete Gates 0–6 without spending the GPU budget. Data acquisition, label
construction, mapping audits, and the full volume report are CPU/network work
and should be finished before the 72-hour window. Upload the immutable
processed shard and manifest to the Modal Volume.

### Hours 0–4: smoke and calibration

Run Gate 7, measure throughput, confirm checkpoint resume, and launch the first
pretrained and random-init jobs. Stop immediately for shape, leakage, or
checkpoint errors; do not spend through a broken run.

### Hours 4–52: core matrix

Keep up to six GPU lanes full with distinct, registered pretrained/random
runs and seeds. Stop a lane when its pre-registered data-pass budget or
validation stop is reached; do not manufacture more effective data by
repeating duplicate BA/site rows. Use the same frozen data snapshot and split
for every lane. Monitor:

- GPU utilization and memory.
- Samples/second and effective batch size.
- Training/validation Huber loss.
- Carbon MAE/RMSE at 1, 6, 12, and 24 hours.
- Auxiliary task losses.
- Checkpoint and log freshness.

### Hours 52–64: targeted reruns

Use the remaining allocation only on runs that answer a question:

- A failed or unstable seed.
- The strongest required ablation.
- A full Stage B/C run if adapter-only training was used first.
- A geographic holdout if the sample count and pipeline support it.

Do not spend the last hours tuning against the test set.

### Hours 64–72: evaluation and preservation

Run the frozen evaluation script, produce the report, copy manifests and
checkpoints to durable storage, and record actual Modal GPU-hours. The final
artifact must distinguish measured results from hypotheses and incomplete
modalities.

## Definition of done

The sprint is complete only when all of the following exist:

```text
configs/v0_energy_only.yaml
run manifest with source/checkpoint/config hashes
data inventory and volume report with BA/year coverage
rebuildable EIA/EPA/eGRID processed shard
plant-to-BA mapping audit
label-quality report with observed/adjusted coverage flags
leakage and tensor-contract tests
persistence and tree-baseline predictions/metrics
pretrained checkpoint(s) and random-init checkpoint(s)
per-run config, seed, logs, metrics, and predictions
comparison report split by horizon, BA, season, and event
```

The scientific result is one of three outcomes:

1. **Positive:** pretrained OlmoEarth beats the identical random-init model on
   the held-out temporal task across the planned seeds, with baseline-relative
   metrics reported.
2. **Null:** the pretrained model does not beat random initialization. That is a
   useful result; do not hide it with post-hoc tuning.
3. **Inconclusive:** data coverage, convergence, or run stability is
   insufficient. Fix the failed gate before claiming transfer.

In every case, the report must say whether the model used only grid features or
also native EO/weather context. V0 is evidence about the energy adapter and
pretrained initialization; it is not yet evidence that a scheduler reduced
real data-center emissions.

## After the sprint

Only after V0 is reproducible should the project proceed to:

1. Native Sentinel/elevation/land-cover context using the northstar's geospatial
   dataset conventions.
2. HRRR weather adapter and future-known weather forecasts.
3. Strict Earth-context/weather/interchange/plant-characteristic ablations.
4. More BAs and fully held-out geographic regions.
5. Workload location/time optimization.
6. PUE and facility-energy modeling.

The $1,000 sprint buys a credible answer to the first research question. It
does not buy permission to skip the data contract or to call a partial
prototype a carbon-aware data-center system.
