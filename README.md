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
  --source-stac-catalog https://earth-search.aws.element84.com/v1 \
  --source-stac-collection sentinel-2-l2a
```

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
