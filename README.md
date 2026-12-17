# Digital Earth Pacific GeoMAD

Annual Geometric Median and Median Absolute Deviations (GeoMAD) composites for Digital Earth Pacific, built with [`dep-tools`](https://github.com/digitalearthpacific/dep-tools) and [`datacube-compute`](https://github.com/auspatious/datacube-compute).

Outputs are Cloud Optimised GeoTIFFs (COGs) with accompanying STAC Item JSON (including a true-colour `visual` RGBA asset for Sentinel-2) written to S3 on the Pacific 10 m grid (`EPSG:3832`).

## Supported products

- **Sentinel-2 (`s2`, default)**: Level-2A surface reflectance from Element 84 Earth Search (`sentinel-2-l2a`, or `sentinel-2-c1-l2a` with `--use-collection-one`). Pixels flagged by SCL as saturated/defective (`1`) or medium/high probability cloud (`8`, `9`, cleaned with `opening(3) -> closing(3) -> dilation(3)`) are masked before compositing.
- **Sentinel-1 (`s1`)**: RTC (`vv`, `vh`, descending orbit) from Microsoft Planetary Computer (`sentinel-1-rtc`), producing GeoMAD/MADs plus per-band temporal `mean` and `stdev`.

## Usage

### Run a single tile

```bash
python src/run_task.py \
  --tile-id=68,18 \
  --datetime=2024 \
  --version=1.0.0 \
  --output-bucket=dep-public-staging \
  --base-product=s2 \
  --decimated \
  --no-all-bands \
  --memory-limit 10GB \
  --overwrite
```

A convenience target is also available in the `Makefile`:

```bash
make run-one-s2
```

### Generate task lists (for Argo / batch runs)

Use `dep-print-tasks` from `dep-tools` to output a JSON array of pending `{tile-id, dt-period, version}` tasks, optionally skipping tiles whose STAC output already exists in S3 or that have no source scenes in STAC:

```bash
dep-print-tasks \
  --years 2025 \
  --frequency annual \
  --version 1.0.0 \
  --regions FJI \
  --sensor s2 \
  --dataset-id geomad \
  --output-bucket dep-public-staging \
  --check-stac-catalog https://earth-search.aws.element84.com/v1 \
  --check-stac-collection sentinel-2-l2a
```

### Argo Workflows (Reference Implementation)

`workflows/s2-geomad-annual-1-0-0.yaml` is the reference Argo Workflow mirroring Digital Earth Pacific's 1.0.0 production pipeline.

#### Pipeline structure

1. **`generate-ids` (`dep-print-tasks`)**: Resolves the target regions/tiles and time period (`annual` `P1Y`, `semiannual` `P6M`, `quarterly` `P3M`, or `monthly` `P1M`), skips tiles that already exist in S3 (when `--no-overwrite` is set) or have no source Sentinel-2 L2A scenes in STAC, and emits the JSON task list for fan-out. Retries up to 2 times on transient STAC catalog errors.
2. **`process-id` (`src/run_task.py`)**: Runs up to `parallelism: 60` tiles concurrently (`--n-workers=4`, `--threads-per-worker=16`, `--geomad-threads=24`, `--xy-chunk-size=1600`, and default `3×3` spatial sub-tiling with `datacube-compute`).
3. **`exit-handler` (`dep-stac-geoparquet`)**: On workflow completion (whether all tiles succeeded or some failed), consolidates every STAC Item JSON under the version prefix into a single `dep_s2_geomad_<version>_items.parquet` catalog file.

#### Submitting a run

```bash
# Run all Fiji tiles for 2025 into a staging bucket
argo submit workflows/s2-geomad-annual-1-0-0.yaml \
  -p regions=FJI \
  -p years=2025 \
  -p version=1.0.0 \
  -p image-tag=1.0.0 \
  -p bucket=dep-public-staging \
  -p overwrite=--no-overwrite

# Or run specific tiles only (semicolon-separated)
argo submit workflows/s2-geomad-annual-1-0-0.yaml \
  -p tiles="063_020;065_020" \
  -p years=2025 \
  -p bucket=dep-public-staging \
  -p overwrite=--overwrite
```

#### Key production tuning notes

- **Memory & OOM retry (`podSpecPatch`):** With `3×3` sub-tiling and `datacube-compute>=0.2.0`, dense 10 m tiles peak around ~73 GiB. Pods request `100Gi` by default (fitting 1 per `m*.8xlarge` / `r*.4xlarge` or 2 per `m*.16xlarge` / `r*.8xlarge`) and automatically double to `200Gi` only if a retry follows an OOMKill (`exitCode == '137'`). Dask worker spilling/pausing/terminating is disabled so any outlier tile fails fast and retries with `200Gi`.
- **Spot instance sizing (`affinity`):** Constrained to `m` and `r` families and `≤ 64 vCPU` (`16`, `32`, `48`, `64`) via Karpenter node affinity so a single Spot interruption only affects 1–2 tiles rather than a dozen on a `48xlarge`, with `karpenter.sh/do-not-disrupt: "true"` preventing voluntary consolidation mid-tile.
- **DNS (`ndots: 2`):** Reduces redundant CoreDNS/VPC DNS search-domain lookups when making high-concurrency S3 requests.
- **Adapting to another cluster:** Update `serviceAccountName`, `bucket`, `nodeSelector`, `tolerations`, and the Karpenter `affinity` labels to match your Kubernetes setup.

### Docker

The production image is based on `ghcr.io/osgeo/gdal:ubuntu-full-3.13.3` (Python 3.14 / `x86_64` wheel for `datacube-compute`):

```bash
docker build -t dep-geomad .
```

## STAC Browser

`viewer/stac-browser.html` is a standalone single-page browser (MapLibre + deck.gl) for inspecting GeoMAD STAC items, `stac-geoparquet` files, and `visual` RGB COGs directly from public S3 buckets.

## Development & Tests

Run formatting/lint checks and unit tests:

```bash
ruff check src tests
ruff format --check src tests
pytest -v tests
```

Cloud-masking comparison scripts and visual reports live in `tests/compare_masks.py`, `tests/compare_report.md`, and `tests/cloud_mask_trial_fiji_gao/`.
