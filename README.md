# OlmoEarth for Carbon-Aware Data-Center Computing

> **Model selection is locked: OlmoEarth v1.2 Base.** We are not revisiting the
> foundation-model choice in this project.

This repository is being rebuilt around one research question:

> **Can an Earth-observation foundation model be adapted to forecast the carbon
> intensity of electricity available to data centers 24 hours ahead, then use
> those forecasts to shift flexible compute toward lower-carbon locations and
> times?**

The repository is an early implementation scaffold with one real-source CISO
debug shard. It does **not** yet contain a trained checkpoint, a validated full
dataset, benchmark results, or a production scheduler. The first implementation
target is intentionally narrow:

```text
OlmoEarth v1.2 Base + EIA-930 + EPA hourly CO₂
    -> 24-hour balancing-authority carbon-intensity forecast
```

No scheduler, PUE model, or frontend is part of the first milestone. The
execution gates and three-day Modal budget are in
[`COMPUTE_SPRINT.md`](COMPUTE_SPRINT.md); the data-volume and label-readiness
requirements are in [`DATA_READINESS.md`](DATA_READINESS.md). The goal-specific fine-tuning recipe and implementation contract are in
[`FINE_TUNING.md`](FINE_TUNING.md).

## Why this representation

A sample is one candidate data-center location and the balancing authority (BA)
that supplies it. We do not represent the continental grid as one enormous
image. Each sample keeps a site-centric geographic window close to OlmoEarth's
pretraining domain while adding a time series for the electricity system:

$$
\text{sample} = \{\text{location},\ \text{Earth context},\ \text{weather},\
\text{grid history},\ \text{future-known forecasts}\}
$$

The primary output is the next 24 hourly carbon-intensity values in
`gCO₂/kWh`:

$$
\hat C = [CI_{t+1}, CI_{t+2}, \ldots, CI_{t+24}].
$$

OlmoEarth's pretraining samples are 2.56 km × 2.56 km geographic samples with
satellite time series and auxiliary rasters. Site-centric windows preserve that
spatial meaning instead of using the model only as an unrelated Transformer
backbone.

## Locked backbone

The project uses the released **OlmoEarth v1.2 Base** checkpoint:

- 114M encoder parameters.
- 12-layer, 768-dimensional ViT encoder.
- Explicit spatiotemporal 3D RoPE.
- Up to 12 temporal positions in the released configuration.
- Approximately 1.03 GB checkpoint size.
- Native support for multiple spatial modalities.

Compatible pretrained weights will be loaded unchanged. New electricity and
weather input projections are the deliberately new parameters; they are not a
reason to replace or compare foundation models.

## Northstar reference clone

A shallow clone of Ai2's reference project is available locally at
`olmoearth_projects/`. It is guidance, not this project's source code, and is
ignored by the root repository so upstream code is not accidentally vendored or
modified. The clone is pinned locally at commit
`23a3d7b799ba1fbb0c9138cb1444166ae1d3dd0a`.

Use it as the northstar for:

- `dataset.json` schemas and geospatial data-source configuration.
- `model.yaml`/Lightning configuration and OlmoEarth checkpoint wiring.
- `olmoearth_run` dataset preparation and inference conventions.
- Reproducible project-level configuration and tutorials.

The carbon project will adapt those patterns to site/BA time-series forecasting;
it is not a segmentation project and should not copy its task-specific models.
Refresh the local reference when needed with:

```bash
rm -rf olmoearth_projects
git clone --depth 1 https://github.com/allenai/olmoearth_projects.git olmoearth_projects
```

## Inputs and model change

### Native Earth context

Retain useful native OlmoEarth modalities around the site, such as Sentinel-2,
elevation, and land-cover/OSM-style context where practical. The exact set is
an implementation decision, but removing all Earth context would remove the
reason to use an Earth-observation model.

### `grid_energy` modality

OlmoEarth's data machinery distinguishes spatial temporal arrays, such as
`[H, W, T, C]`, from non-spatial temporal data, such as `[T, C]`. The new
`grid_energy` input uses the latter form:

$$
X^{grid} \in \mathbb R^{T \times C_{grid}}.
$$

The initial channel set is:

```text
demand
day-ahead demand forecast
total generation
coal generation
gas generation
nuclear generation
hydro generation
wind generation
solar generation
petroleum generation
total net interchange
neighboring-BA interchange magnitude
```

This modality receives a new electricity input projection/channel embedding.
All compatible OlmoEarth backbone weights remain initialized from the released
checkpoint. CAMPD-derived previous carbon intensity is deliberately excluded
from model inputs because CAMPD is a delayed label source, not a value available
at forecast time.

### Weather modality

After the energy-only milestone, add a second dynamic modality per site/BA:

$$
X^{weather}_t = [\text{temperature},\ \text{humidity},\ \text{wind}_u,
\text{wind}_v,\ \text{solar radiation},\ \text{cloud}].
$$

NOAA HRRR is the planned source for CONUS hourly, approximately 3-km forecasts.
Weather informs both grid demand/generation and eventual data-center cooling
energy.

```text
native EO modalities ────────┐
                              │
new grid-energy adapter ──────┤
                              ├── OlmoEarth Transformer ── forecast heads
new weather adapter ──────────┤
                              │
time/location metadata ────────┘
```

## Temporal design

OlmoEarth was pretrained with at most 12 temporal observations representing
much slower Earth-observation dynamics. The first energy representation keeps
that sequence length instead of pretending that 168 hourly observations are
satellite acquisitions.

Use 12 temporal energy tokens, one per two-hour block over the previous day:

$$
T = 12 \times 2\text{h} = 24\text{h}.
$$

Each token also carries aligned lagged features:

$$
[x_t,\ x_{t-24\text{h}},\ x_{t-168\text{h}}].
$$

This exposes recent behavior, yesterday's corresponding behavior, and last
week's corresponding behavior without expanding the backbone's temporal
sequence. Add hour-of-day and day-of-week embeddings because the native
OlmoEarth timestamp representation is not an hourly electricity calendar.

## Labels and data sources

Construct BA-level labels from public U.S. energy and emissions data:

$$
CI_{BA,t} =
\frac{\sum_{p \in BA} CO_{2,p,t}}{Generation_{BA,t}}
\quad [\text{gCO₂/kWh}].
$$

The planned source roles are:

- **EIA-930:** hourly BA demand, day-ahead demand forecasts, net generation by
  energy source, and interchange between neighboring BAs.
- **EPA CAMPD:** plant/unit metadata and hourly power-sector emissions from
  downloaded bulk files.
- **eGRID:** plant/BA metadata, emission-rate sanity checks, and coverage
  corrections.
- **NOAA HRRR:** later weather inputs and future-known weather forecasts.
- **OlmoEarth native data:** satellite and auxiliary geographic context around
  each site.

Plant-to-BA mappings, source versions, time zones, unit conversions, missing
values, and coverage corrections will be versioned in manifests. No feature may
use information unavailable at the forecast issue time.

## Training plan

The complete recipe, tensor contract, real-source debug shard, and compute-aware
run order are in [`FINE_TUNING.md`](FINE_TUNING.md). Fine-tune progressively so
the new modality does not erase the pretrained geographic representation.

### Stage A — adapter warm-up

Freeze OlmoEarth and train only the new modality adapters and forecast heads:

$$
\theta_{grid},\ \theta_{weather},\ \theta_{forecast-head}.
$$

For the first milestone, `θ_weather` is omitted until HRRR is added.

### Stage B — upper-layer adaptation

Unfreeze the last several Transformer blocks while keeping early geographic
features stable.

### Stage C — full fine-tune

Fine-tune the complete encoder with aggressive layer-wise learning-rate decay.
Use the documented `LayerDecayAdamW` approach for OlmoEarth; the planned default
layer-decay rate is `0.65`.

## Objective and auxiliary tasks

Carbon intensity is the primary forecast. Auxiliary heads predict the grid
quantities that explain it:

$$
\widehat{Load}_{t+1:t+24},\qquad
\widehat{RenewableShare}_{t+1:t+24},\qquad
\widehat{FossilGeneration}_{t+1:t+24}.
$$

The planned loss is:

$$
\mathcal L = \mathcal L_{carbon}
+ \lambda_1\mathcal L_{load}
+ \lambda_2\mathcal L_{renewables}
+ \lambda_3\mathcal L_{fossil}.
$$

Use Huber loss for carbon intensity so rare grid events do not dominate the
fit. Auxiliary supervision is intended to make the representation learn why
carbon intensity changes rather than only fit the final scalar.

## Evaluation: prove that OlmoEarth mattered

The central comparison is not a broad model tournament. It is:

```text
persistence
XGBoost or LightGBM
randomly initialized OlmoEarth architecture
pretrained OlmoEarth v1.2 Base fine-tuned on the same task
```

If the pretrained model beats the identical random-initialized architecture,
that is evidence for cross-domain transfer from Earth-observation pretraining
into electricity-system forecasting.

Planned ablations remove one source at a time:

```text
− Earth observation context
− weather
− interchange
− plant characteristics
− pretrained initialization
```

Use strict temporal and geographic holdouts rather than random hourly splits:

```text
train       2019–2024
validation  2025
test        2026
```

A second experiment with entire BAs/data-center regions withheld from training
measures geographic generalization. Report error by horizon, BA, season, and
grid event, alongside baseline-relative results. Normalization, plant mappings,
and all preprocessing fit decisions must be derived from training data only.

## Data-center decision layer (phase 2)

Once the model forecasts
`CI_region,t+1:t+24`, optimize flexible workloads. A workload is:

$$
J = (P, D, t_{min}, t_{max}),
$$

where `P` is IT power, `D` is duration, and the remaining fields describe its
allowed time window and locations. Initially, energy is `P × D`, and the carbon
objective is:

$$
CO_2(r,t) = \sum_{h=t}^{t+D} P_h \cdot CI_{r,h}.
$$

Choose the feasible location and start time:

$$
(r^*, t^*) = \arg\min_{r,t} CO_2(r,t).
$$

That answers: **where should an 8×H100 training run execute tonight?**

### Phase 3 — facility energy

After carbon forecasting works, add facility power:

$$
P_{facility} = P_{IT} \times PUE,
$$

with `PUE` modeled as a function of temperature, humidity, cooling conditions,
and site characteristics. The final objective becomes:

$$
CO_2 = P_{IT} \times PUE_{site,t} \times CI_{grid,t}.
$$

This captures cases where a site wins because it has both lower grid carbon
intensity and lower cooling overhead.

## End-state architecture

```text
                 OLMOEARTH v1.2 BASE
                        114M
                          │
       ┌──────────────────┼──────────────────┐
       │                  │                  │
       ▼                  ▼                  ▼
  Earth context      Grid adapter       Weather adapter
  Sentinel / OSM     EIA-930            HRRR
  elevation          generation         temperature
  land cover         demand             wind
  location           interchange        solar
       │                  │                  │
       └──────────────────┼──────────────────┘
                          ↓
               pretrained Transformer
                          ↓
                 electricity heads
                          ↓
       ┌──────────────────┼─────────────────┐
       ↓                  ↓                 ↓
   carbon CI            load          renewable mix
   next 24 h          next 24 h        next 24 h
       │
       ↓
  data-center optimizer
       │
       ↓
  where + when should compute execute?
```

## Repository layout

The target layout is:

```text
src/olmoearth_carbon/
├── data/          # EIA, EPA, eGRID, HRRR, and EO ingestion/normalization
├── models/        # OlmoEarth adapters, heads, and checkpoint loading
├── training/      # staged fine-tuning and layer-wise LR decay
├── evaluation/    # temporal/geographic splits, baselines, ablations
└── optimize/      # phase-2 workload and PUE-aware scheduling
configs/           # immutable experiment and feature definitions
data/examples/     # small source-derived debug shards and manifests
data/raw/          # ignored source-response cache
checkpoints/       # ignored model artifacts
scripts/           # reproducible preparation/training/evaluation commands
tests/             # data-contract and model-shape tests
```

## Fine-tuning guide and first dataset

[`FINE_TUNING.md`](FINE_TUNING.md) is the goal-specific guide. It translates the
reference OlmoEarth implementations into our 24-hour BA forecasting task and
registers the three-day Modal budget rather than copying a segmentation recipe.
The first real-source fixture is documented in
[`data/examples/README.md`](data/examples/README.md) and can be rebuilt with:

```bash
uv run python scripts/build_example_dataset.py \
  --raw-cache data/raw/v0_ciso_2023_01
```

It contains 49 CISO forecast origins for offline tensor, leakage, overfit, and
resume tests. It is intentionally not a benchmark; the full cohort remains
blocked on [`DATA_READINESS.md`](DATA_READINESS.md).

## Development status

This is research code, not a production carbon accounting system. The honest
sequence is:

1. Build EIA-930 + EPA hourly CO₂ labels for one reproducible BA subset.
2. Train the energy-only 24-hour task end to end.
3. Establish persistence, tree-model, random-init, and pretrained comparisons.
4. Add HRRR and native EO context through the same site-centric sample format.
5. Run temporal and geographic holdouts plus ablations.
6. Add workload scheduling, then PUE-aware facility energy.

The checked-in `data/examples/v0_ciso_2023_01/` shard contains 49
source-derived forecast origins for contract and overfit tests; it is not a
benchmark or a substitute for the data-readiness gate. Until the full experiments
are complete, the repository must not claim that OlmoEarth improves carbon
forecasts or that compute has been shifted with a measured emissions reduction.

## Setup

Python 3.11 is the supported development version:

```bash
uv sync
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
```

Downloaded source files and checkpoints stay outside version control. Keep a
manifest with every experiment containing source URLs or file paths, retrieval
timestamps, coverage, schema versions, transformations, and the exact
checkpoint/config used. Dataset builders are offline transformations and must
not make live API requests.

## References

- [OlmoEarth pretraining README](https://github.com/allenai/olmoearth_pretrain/blob/main/README.md)
- [OlmoEarth pretraining dataset](https://github.com/allenai/olmoearth_pretrain/blob/main/docs/Pretraining-Dataset.md)
- [OlmoEarth pretraining/data machinery](https://github.com/allenai/olmoearth_pretrain/blob/main/docs/Pretraining.md)
- [OlmoEarth data constants and timestamp conventions](https://github.com/allenai/olmoearth_pretrain/blob/main/olmoearth_pretrain/data/constants.py)
- [OlmoEarth fine-tuning notes](https://github.com/allenai/rslearn/blob/master/docs/foundation_models/OlmoEarth.md)
- [NOAA READY gridded forecast data](https://www.ready.noaa.gov/READYmetdata.php)
- [EIA-930 regional data API](https://www.eia.gov/opendata/browser/electricity/rto/region-data)
- [EPA Clean Air Markets API](https://www.epa.gov/power-sector/cam-api-portal)
- [EPA eGRID](https://www.epa.gov/egrid)
