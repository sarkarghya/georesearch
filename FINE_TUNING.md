# Fine-tuning OlmoEarth for 24-hour BA carbon forecasting

This guide is for this repository's first research target only:

```text
OlmoEarth v1.2 Base + EIA-930 + EPA CAMPD/eGRID
    -> 24 hourly average operational BA carbon-intensity forecasts
```

It is **not** a generic segmentation tutorial. It does not train the scheduler,
weather adapter, PUE model, or frontend. The data contract and real-source
builder are implemented; the OlmoEarth wrapper and training runner are the next
implementation step, so this document is the locked recipe rather than a claim
that a checkpoint already exists. The experiment contract is
[`configs/v0_energy_only.yaml`](configs/v0_energy_only.yaml), the GPU ceiling is in
[`COMPUTE_SPRINT.md`](COMPUTE_SPRINT.md), and the full-data gate is in
[`DATA_READINESS.md`](DATA_READINESS.md).

## 1. What we keep from the reference implementations

The local `olmoearth_projects/` clone was reviewed at its pinned commit, including the
burned-area tutorial, LFMC regression project, forest-loss time-series classifier,
`dataset.json`/`model.yaml` files, checkpoint callbacks, and resume path. We retain
these patterns:

- Versioned configuration is the source of truth.
- The official checkpoint is loaded before building a large training pipeline around
  it.
- Input names, normalization, and token ordering are explicit.
- Training writes best and last checkpoints and can resume from `last.ckpt`.
- The backbone is adapted more conservatively than new task heads.
- Train/validation/test membership is encoded in data artifacts, not chosen in a
  notebook.

The LFMC implementation is particularly relevant because it uses 12 temporal inputs
and a continuous target. It is still a per-pixel raster task, so its UNet,
`PerPixelRegressionHead`, spatial hash split, 100-epoch budget, and patch cropping are
**not** copied. Likewise, the burned-area tutorial's `olmoearth_run` window
preparer and GeoJSON polygon labels are not the right data path here: V0 samples
are timestamped BA tables with `[T, C]` energy history, so they are materialized
as immutable Parquet origins and loaded by a task-specific dataset.

The current rslearn OlmoEarth notes recommend `LayerDecayAdamW` over the older
freeze-then-unfreeze callback recipe. We use its Base defaults of 12 layers and layer
decay `0.65` for Stage C. Stages A and B remain explicit scientific probes, not a
claim that the older callback is the preferred optimizer.

## 2. Locked V0 contract

One row is one BA, one representative site, and one forecast issue cutoff. Until
native EO features are present, there is only one row per BA/cutoff; duplicating a BA
under several site IDs would create fake sample count.

At cutoff `t`:

```text
energy_history      [12, 36]  12 two-hour blocks × (12 channels × 3 lags)
calendar_features   [12, 4]   sine/cosine hour and weekday
future_known        [24, 0]   disabled until publication times are audited
static_features     [0]       coordinates remain metadata in energy-only V0
carbon_target       [24]      gCO2/kWh for the next 24 hourly periods
auxiliary_targets   [24, 3]   load, renewable share, fossil generation
```

Each two-hour token concatenates the same source channels at recent, 24-hour, and
168-hour offsets. Channel order is recorded in
[`data/examples/v0_ciso_2023_01/schema.json`](data/examples/v0_ciso_2023_01/schema.json)
and defined in
[`src/olmoearth_carbon/data/contracts.py`](src/olmoearth_carbon/data/contracts.py).

The base channels are demand, archived day-ahead demand forecast, total generation,
coal, gas, nuclear, hydro, wind, solar, petroleum, total interchange, and absolute
neighbor-interchange flow. **Previous CAMPD-derived carbon intensity is not an input.**
CAMPD is published too late for contemporaneous forecasting and is labels-only in V0.

The primary label is:

$$
CI_{BA,h} =
\frac{CO_{2,BA,h}^{CAMPD}\ [\mathrm{short\ tons}]\times907.18474\ [\mathrm{kg/ton}]}
{Generation_{BA,h}^{EIA}\ [\mathrm{MWh}]}
\quad[\mathrm{gCO_2/kWh}].
$$

The units work because one `kg/MWh` is one `g/kWh`. The debug label is named
`campd_observed_partial`: it is direct operating CO2 from mapped CAMPD plants with no
silent coverage correction. Observed and any future coverage-adjusted label must stay
separate.

## 3. Build the first real debug shard

Install the locked project environment. Source acquisition happens separately;
the builders below only read files that already exist under `data/raw/`.

```bash
uv sync

uv run python scripts/build_example_dataset.py \
  --raw-cache data/raw/v0_ciso_2023_01
```

This reads previously downloaded January 2023 CISO records from the local cache,
maps CAMPD facilities with eGRID2023 revision 2, converts CAMPD fixed
local-standard hours to UTC, and writes:

For the bulk-file path used by the ERCO shard, run:

```bash
uv run python scripts/build_bulk_example_dataset.py \
  --raw-dir data/raw/v0_erco_2023_01
```

Both commands are offline transformations. They fail if a required local source
file is missing; they do not make EIA, EPA, or other HTTP/API requests.

```text
data/examples/v0_ciso_2023_01/
├── hourly_panel.parquet          # 264 source-normalized BA hours
├── label_quality.parquet         # direct CO2, denominator, and coverage proxies
├── plant_ba_crosswalk.parquet    # 88 mapped CAMPD plants
├── forecast_origins.parquet      # 49 materialized forecast origins
├── sample_preview.json           # one human-inspectable origin
├── schema.json                   # tensor shapes and channel order
└── manifest.json                 # redacted queries, source/output hashes, assumptions
```

The checked-in shard contains real source values and is the dataset to use for the
first 32–49-example overfit test. It is **not** large enough for model comparison,
validation tuning, or a carbon-transfer claim. Its provisional one-hour EIA
availability lag is deliberately recorded in the manifest. The full data gate must
replace that assumption with a validated source/publication policy.

Run the offline contract checks with:

```bash
uv run pytest
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
```

### Full training shard

The full builder must use the same schema but inventory all EIA-930 BAs before
selecting a cohort. GPU training stays blocked until the measured shard has:

- at least 20 qualified BA series and a target of at least 1 million valid origins, or
  an explicit `small_panel_pilot` downgrade;
- year-specific plant-to-BA mappings and source checksums;
- separate CAMPD-observed and coverage-adjusted labels;
- at least three continuous training years per selected BA;
- per-feature `available_time`, with no value later than its cutoff;
- training-only normalization statistics;
- frozen 2019–2024 train, 2025 validation, and eventually complete 2026 test periods;
- purged windows whose 24-hour targets cross a split boundary; and
- counts by origin, BA, BA-day, and BA-week.

Do not make the training loader call EIA or EPA. It streams immutable local or Modal
Parquet shards and records their hashes in every run manifest.

## 4. Model wrapper: what must be new

Load exactly `ModelID.OLMOEARTH_V1_2_BASE` from
`allenai/OlmoEarth-v1_2-Base`. The matched control calls the same loader with
`load_weights=False`; after initialization both modes use the same wrapper, parameter
count, batches, optimizer, schedule, and seeds.

```python
from olmoearth_pretrain.model_loader import ModelID, load_model_from_id

model_id = ModelID.OLMOEARTH_V1_2_BASE
pretrained = load_model_from_id(model_id, load_weights=True)
random_init = load_model_from_id(model_id, load_weights=False)
```

Do not advertise that snippet as a completed smoke test until the dependency and
checkpoint hashes are pinned and a fake batch reaches `[batch, 24]`.

The upstream encoder already has linear handling for registered non-spatial temporal
modalities, but `grid_energy` is not a released modality and the v1.2 checkpoint does
not contain its projection or channel embedding. Our wrapper therefore adds, without
renaming pretrained keys:

1. a `36 -> 768` grid adapter for each of 12 tokens;
2. a `4 -> 768` calendar adapter and a learned 12-slot hourly embedding;
3. explicit concatenation of grid tokens with any available native Earth tokens;
4. learned-query attention pooling over retained tokens; and
5. a 24-value carbon head plus a `[24, 3]` auxiliary head.

The explicit hourly embedding is required: released OlmoEarth timestamps are
`[day, month, year]`, and v1.2's 3D RoPE converts dates to day-scale coordinates. It
cannot distinguish twelve two-hour slots if they are all passed as the same date.
Never encode hourly blocks as fake satellite acquisition dates.

Energy-only V0 has no native EO token. That makes V0 a test of pretrained
initialization plus a new temporal adapter, not yet proof that satellite context
helps. In the next sprint, use the northstar's rslearn/`dataset.json` conventions to
materialize Sentinel-2/elevation/land-cover context around the representative site and
ablate it explicitly.

## 5. Staged optimization

All numeric defaults below are frozen in `configs/v0_energy_only.yaml`; changing one
requires a new config hash and run name.

### Stage A — adapter probe

- Freeze every pretrained backbone parameter.
- Train grid/calendar adapters, hourly slot embeddings, pooling, and heads.
- AdamW, learning rate `3e-4`, weight decay `0.02`, at most 10 data passes.

This is the first run on the 49-origin debug shard. Overfit it until carbon loss
clearly falls; it is a pipeline test, not a result.

### Stage B — upper blocks

- Unfreeze backbone blocks 8–11 and final normalization.
- Keep patch embeddings and blocks 0–7 frozen.
- AdamW, learning rate `1e-4`, weight decay `0.02`, at most 10 data passes.

A freeze audit must list every trainable parameter before launch.

### Stage C — full encoder

- Unfreeze the complete wrapper and encoder.
- Use `LayerDecayAdamW`, base learning rate `1e-4`, 12 layers, decay `0.65`, and
  weight decay `0.02`.
- Run at most 5 additional data passes unless a new preregistered config changes it.

For a custom wrapper, set and test `encoder_prefix`; rslearn's default
`model.encoder.0` only matches its standard `MultiTaskModel` nesting. Save the actual
parameter-to-layer learning-rate table in the run artifacts.

Use bf16 mixed precision, micro-batch 32, gradient accumulation 8, effective batch 256
per GPU, gradient clipping at 1.0, and seeds 17/29/43 as starting values. The throughput
smoke test may lower the micro-batch, but pretrained and random-init runs must keep the
same effective batch and data passes.

The loss is carbon Huber loss (`delta=50 gCO2/kWh`) plus load, renewable-share, and
fossil-generation Huber losses, each weighted `0.2`. Fit all scalers on train only and
serialize them with the checkpoint.

## 6. Required controls and run order

Run these on identical origins and splits:

1. persistence;
2. 24-hour and 168-hour seasonal naive;
3. one LightGBM baseline;
4. randomly initialized OlmoEarth v1.2 Base architecture; and
5. pretrained OlmoEarth v1.2 Base.

The minimum neural sequence is:

```text
checkpoint forward/shape smoke
-> 49-origin overfit
-> save/kill/resume equivalence
-> Stage A pretrained and random-init seed 17
-> Stage B/C pretrained and random-init with matched seeds
-> registered ablations only
```

Report MAE and RMSE at horizons 1, 6, 12, and 24, then by BA, season, and
high-intensity event. Do not tune against 2026 test data. A geographic experiment must
hold out entire BAs.

## 7. Fit inside the three-day compute ceiling

The budget is a ceiling, not a target. At the planning price of `$2.50/A100-80GB-hour`:

```text
smoke and throughput       24 GPU-hours   about $60
core matched comparison   288 GPU-hours   about $720
ablations and retries       72 GPU-hours   about $180
                           -------------------------
                           384 GPU-hours   about $960
reserve for other charges                  about $40
```

Use up to six one-GPU lanes for six independent registered runs, not one six-GPU DDP
job by default. Before launching the matrix, measure one A100 epoch and compute:

$$
steps\ per\ epoch = \left\lceil\frac{N_{train}}{effective\ batch\ size}\right\rceil.
$$

Then convert the configured data passes into a step and GPU-hour estimate. Refuse the
launch if projected GPU cost exceeds the remaining hard ceiling. Stop converged jobs;
do not repeat a small BA panel merely to consume the budget.

The first 24 GPU-hours cover checkpoint/shape, overfit, gradients, freeze maps,
throughput, and resume. The 288-hour core allocation is reserved for matched
pretrained/random-init seeds. The final 72 hours are only for a registered ablation,
failed seed, or justified rerun. Weather and Earth-context ablations are not V0 runs.

## 8. Evidence required before calling V0 complete

A complete result has source, config, checkpoint, and prediction hashes; exact loaded,
missing, and unexpected checkpoint keys; peak memory and throughput; freeze/LR maps;
resume evidence; baseline predictions; per-seed neural predictions; and sliced
metrics. The only acceptable conclusions are positive transfer, null transfer, or
inconclusive because a gate failed.

Until those artifacts exist, say only that the repository has a real-source debug
shard and a locked fine-tuning contract—not that OlmoEarth improves carbon forecasts
or that any workload's emissions were reduced.
