"""Compare the production S-2 cloud mask against several candidate configurations.

For each region in test_regions.geojson, loads a small Sentinel-2 chip
(capped at ~1000x1000 px), computes a full geomedian under each masking
config, and writes an RGB PNG per config to tests/output/.

Old (production, "s2_old_filter" style): dep_tools.s2_utils.mask_clouds,
filters=[("dilation", 3), ("erosion", 2)], applied to the combined
{saturated/defective, cloud shadows, cloud medium/high probability, thin
cirrus} SCL mask.

New (candidate): saturated/defective pixels masked with no morphology,
unioned with the combined cloud-medium + cloud-high mask after
opening(3) -> closing(3) -> dilation(3).

Omni (candidate): cloud detection via OmniCloudMask (a Red/Green/NIR
deep-learning segmenter) instead of the SCL band. Run per-timestep since
predict_from_array takes a single (3, H, W) scene; only thick cloud (class 1)
is masked, cleaned up with the same 3,3,3 morphology as "new".

(s2cloudless was also tried and dropped -- it needs a real B10/cirrus band,
which L2A doesn't have, and zero-filling it badly under-detects cloud.)

Tmask (candidate): vectorized Zhu & Woodcock (2014) harmonic Tmask using
asymmetric IRLS (iteratively reweighted least squares) on a 3-term seasonal
harmonic (mean + annual sin/cos) per pixel across `blue`, `green`, and
`swir16`. Because clouds are one-sided positive outliers, asymmetric IRLS
converges on each pixel's true clear-sky seasonal baseline even when 75-85%
of scenes are cloudy, and thresholding the physical reflectance residual
(`green - green_hat > 400 DN`, etc.) avoids the cloud-contaminated MAD
blowup while staying self-referencing for bright beaches/roofs.

And (candidate): intersection ensemble of the raw SCL medium+high classes
and OmniCloudMask's raw thick-cloud detection -- only masked where BOTH
agree, morphology applied to the intersection afterwards. Never masks more
than the more generous of the two, trading missed-cloud risk for keeping
more observations per pixel.

CloudSEN12 (candidate): cloud detection via `cloudsen12_models`'s
`cloudsen12l2a` model (UNet-MobileNetV2 trained on all 12 Sentinel-2 L2A
bands). Run per-timestep on `(12, H, W)` reflectance (`DN / 10_000`); only
thick cloud (class 1) is masked, cleaned up with the same 3,3,3 morphology
as "new".

Usage:
    python tests/compare_masks.py
    python tests/compare_masks.py --region fiji_gao --region fiji_suva
    python tests/compare_masks.py --region fiji_gao --masker cloudsen12 --datetime 2025
    python tests/compare_masks.py --overwrite
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import typer
from datacube_compute import geomedian_with_mads
from dep_tools.loaders import OdcLoader
from dep_tools.s2_utils import mask_clouds as mask_clouds_old
from dep_tools.searchers import PystacSearcher
from odc.algo import erase_bad, mask_cleanup
from odc.geo.geobox import GeoBox
from odc.geo.geom import Geometry
from odc.stac import configure_rio
import odc.geo.xr  # noqa: F401  (registers the .odc xarray accessor)
from omnicloudmask import predict_from_array
from PIL import Image
from typing_extensions import Annotated

CATALOG = "https://earth-search.aws.element84.com/v1/"
COLLECTION = "sentinel-2-l2a"
PACIFIC_EPSG = "EPSG:3832"
TARGET_PX = 1000

OLD_FILTERS = [("dilation", 3), ("erosion", 2)]
NEW_FILTERS = [("opening", 3), ("closing", 3), ("dilation", 3)]

SATURATED_OR_DEFECTIVE = 1
CLOUD_MEDIUM_PROBABILITY = 8
CLOUD_HIGH_PROBABILITY = 9

# Extra bands only needed to feed a masker, dropped again before the geomedian.
AUX_BANDS = ("scl", "nir08", "swir16")

# Exact 12-band Sentinel-2 L2A order expected by cloudsen12l2a (B01..B12, no B10).
CLOUDSEN12_BANDS = (
    "coastal",
    "blue",
    "green",
    "red",
    "rededge1",
    "rededge2",
    "rededge3",
    "nir",
    "nir08",
    "nir09",
    "swir16",
    "swir22",
)
CLOUDSEN12_WEIGHTS_DIR = "tests/weights/cloudsen12_models"
_CLOUDSEN12_MODEL = None


def _scl_medium_high(xr):
    """Raw, pre-morphology SCL medium+high cloud probability classes."""
    return xr.scl.isin([CLOUD_MEDIUM_PROBABILITY, CLOUD_HIGH_PROBABILITY])


def mask_clouds_new(xr):
    cloud = mask_cleanup(_scl_medium_high(xr), NEW_FILTERS)
    cloud = cloud | (xr.scl == SATURATED_OR_DEFECTIVE)
    return erase_bad(xr, cloud)


def _omni_thick_cloud(loaded):
    """Raw, pre-morphology OmniCloudMask thick-cloud (class 1) detection.
    Takes an already-`.compute()`d Dataset (predict_from_array needs numpy)."""
    red = loaded["red"].values.astype("float32")
    green = loaded["green"].values.astype("float32")
    nir = loaded["nir08"].values.astype("float32")
    mask = np.zeros(red.shape, dtype=bool)
    for t in range(red.shape[0]):
        pred = predict_from_array(np.stack([red[t], green[t], nir[t]]), no_data_value=0)
        mask[t] = pred[0] == 1
    return loaded["red"].copy(data=mask)


def mask_clouds_omni(xr):
    """OmniCloudMask instead of SCL, thick cloud only, cleaned up with the
    same opening(3)/closing(3)/dilation(3) morphology as "new"."""
    loaded = xr.compute()
    cloud = mask_cleanup(_omni_thick_cloud(loaded), NEW_FILTERS)
    return erase_bad(loaded, cloud)


def _get_cloudsen12_model():
    """Lazy-load and cache the cloudsen12l2a model."""
    global _CLOUDSEN12_MODEL
    if _CLOUDSEN12_MODEL is None:
        from cloudsen12_models import cloudsen12

        _CLOUDSEN12_MODEL = cloudsen12.load_model_by_name(
            name="cloudsen12l2a",
            weights_folder=CLOUDSEN12_WEIGHTS_DIR,
        )
    return _CLOUDSEN12_MODEL


def _cloudsen12_thick_cloud(loaded):
    """Raw, pre-morphology cloudsen12l2a thick-cloud (class 1) detection.
    Takes an already-`.compute()`d Dataset containing all 12 S2 L2A bands."""
    model = _get_cloudsen12_model()
    band_arrays = [loaded[b].values for b in CLOUDSEN12_BANDS]
    n_times, height, width = band_arrays[0].shape
    mask = np.zeros((n_times, height, width), dtype=bool)
    for t in range(n_times):
        img = np.stack([b[t] for b in band_arrays], axis=0).astype("float32") / 10_000.0
        pred = model.predict(img)
        mask[t] = pred == 1
    return loaded["red"].copy(data=mask)


def mask_clouds_cloudsen12(xr):
    """CloudSEN12 L2A model, thick cloud only (class 1), cleaned up with the
    same opening(3)/closing(3)/dilation(3) morphology as "new"."""
    loaded = xr.compute()
    cloud = mask_cleanup(_cloudsen12_thick_cloud(loaded), NEW_FILTERS)
    return erase_bad(loaded, cloud)


def mask_clouds_ensemble_and(xr):
    """Cloud only where the raw SCL medium+high classes AND OmniCloudMask's
    raw thick-cloud detection agree -- an intersection of the two RAW masks,
    cleaned up with the 3,3,3 morphology afterwards (not applied to each
    mask separately first). A cloud call from either method alone isn't
    enough on its own, so this never masks more than the more generous of
    the two; the risk is missing cloud that only one method catches."""
    loaded = xr.compute()
    cloud = _scl_medium_high(loaded) & _omni_thick_cloud(loaded)
    cloud = mask_cleanup(cloud, NEW_FILTERS)
    return erase_bad(loaded, cloud)


def _irls_harmonic_baseline(
    values: np.ndarray,
    doy: np.ndarray,
    valid: np.ndarray,
    seed_mask: np.ndarray,
    pos_scale: float = 150.0,
    neg_scale: float = 300.0,
    n_iters: int = 5,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Fit a per-pixel 3-term annual harmonic (1, cos, sin) via asymmetric IRLS.

    Clouds are one-sided positive outliers in visible/SWIR reflectance, so
    positive residuals are aggressively down-weighted (Tukey-like) while
    moderate negative residuals retain higher weight. Vectorized over all
    (H*W) pixels using batched 3x3 normal equations.
    """
    n_times, height, width = values.shape
    y = values.astype("float32").reshape(n_times, -1)  # (T, N)
    v = valid.reshape(n_times, -1)  # (T, N)
    w = (seed_mask.reshape(n_times, -1) & v).astype("float32")  # (T, N)

    # Fall back to all valid pixels where seed_mask has < 3 observations
    too_few = w.sum(axis=0) < 3
    if too_few.any():
        w[:, too_few] = v[:, too_few].astype("float32")

    omega = 2.0 * np.pi * doy.astype("float32") / 365.25
    X = np.stack([np.ones_like(omega), np.cos(omega), np.sin(omega)], axis=1)  # (T, 3)

    # Precompute outer products X[t, i] * X[t, j] for fast batched XtWX: (T, 3, 3)
    XX = X[:, :, None] * X[:, None, :]
    eye = np.eye(3, dtype="float32") * ridge
    n_px = y.shape[1]
    beta = np.zeros((3, n_px), dtype="float32")
    pred = np.zeros_like(y)

    # Process in pixel chunks to keep peak memory small
    chunk = 100_000
    for start in range(0, n_px, chunk):
        end = min(start + chunk, n_px)
        yc = y[:, start:end]
        vc = v[:, start:end]
        wc = w[:, start:end]
        m = end - start

        for _ in range(n_iters):
            # A: (m, 3, 3) = sum_t wc[t, n] * XX[t, i, j]
            A = np.einsum("tn,tij->nij", wc, XX, optimize=True) + eye
            # b: (m, 3) = sum_t wc[t, n] * yc[t, n] * X[t, i]
            b = np.einsum("tn,ti->ni", wc * yc, X, optimize=True)
            coef = np.linalg.solve(A, b[:, :, None])[:, :, 0]  # (m, 3)
            yhat = X @ coef.T  # (T, m)

            resid = yc - yhat
            # Asymmetric robust weights: squash positive (cloud) residuals hard
            pos_u = np.maximum(resid, 0.0) / pos_scale
            neg_u = np.maximum(-resid, 0.0) / neg_scale
            w_pos = 1.0 / (1.0 + pos_u * pos_u * pos_u * pos_u)
            w_neg = 1.0 / (1.0 + neg_u * neg_u)
            wc = np.where(vc, np.where(resid >= 0.0, w_pos, w_neg), 0.0).astype(
                "float32"
            )
            # Keep at least small weight on darkest valid pixels if all collapsed
            collapsed = wc.sum(axis=0) < 1e-3
            if collapsed.any():
                wc[:, collapsed] = vc[:, collapsed].astype("float32")

        beta[:, start:end] = coef.T
        pred[:, start:end] = X @ coef.T

    return pred.reshape(n_times, height, width)


def mask_clouds_tmask(
    xr,
    green_thresh: float = 400.0,
    blue_thresh: float = 350.0,
    swir_thresh: float = 300.0,
    seed_percentile: float = 20.0,
):
    """Vectorized Zhu & Woodcock (2014) harmonic Tmask with asymmetric IRLS.

    1. Seeds each pixel's initial clear set using the lowest `seed_percentile`
       of valid `blue + green` observations (brightness in visible bands is
       monotonically increased by cloud, avoiding cloud-contaminated MADs).
    2. Fits a 3-term seasonal harmonic (mean + annual sin/cos) per pixel via
       asymmetric IRLS on `blue`, `green`, and `swir16` so clouds have near-zero
       leverage even when 75-85% of dates are cloudy.
    3. Flags cloud where `green - green_hat > green_thresh` (0.04 reflectance,
       matching Zhu & Woodcock 2014) OR both `blue` and `swir16` exceed their
       seasonal clear baselines, then applies `NEW_FILTERS` and `scl == 1`.
    """
    loaded = xr.compute()
    doy = loaded.time.dt.dayofyear.values

    blue = loaded["blue"].values
    green = loaded["green"].values
    swir = loaded["swir16"].values
    valid = (blue > 0) & (green > 0) & (swir > 0)

    # Initial clear-sky seed: darkest `seed_percentile` of visible brightness
    vis = np.where(valid, blue.astype("float32") + green.astype("float32"), np.nan)
    # Guard against all-NaN pixels
    has_any = np.any(valid, axis=0)
    vis_thresh = np.full((1, *vis.shape[1:]), np.inf, dtype="float32")
    if has_any.any():
        vis_thresh[0, has_any] = np.nanpercentile(
            vis[:, has_any], seed_percentile, axis=0
        )
    seed_mask = valid & (vis <= vis_thresh)

    blue_hat = _irls_harmonic_baseline(
        blue, doy, valid, seed_mask, pos_scale=120.0, neg_scale=300.0
    )
    green_hat = _irls_harmonic_baseline(
        green, doy, valid, seed_mask, pos_scale=150.0, neg_scale=350.0
    )
    swir_hat = _irls_harmonic_baseline(
        swir, doy, valid, seed_mask, pos_scale=200.0, neg_scale=400.0
    )

    r_blue = blue.astype("float32") - blue_hat
    r_green = green.astype("float32") - green_hat
    r_swir = swir.astype("float32") - swir_hat

    cloud = valid & (
        (r_green > green_thresh) | ((r_blue > blue_thresh) & (r_swir > swir_thresh))
    )
    mask_da = mask_cleanup(loaded["red"].copy(data=cloud), NEW_FILTERS)
    if "scl" in loaded.data_vars:
        mask_da = mask_da | (loaded["scl"] == SATURATED_OR_DEFECTIVE)
    return erase_bad(loaded, mask_da)


def geobox_for(geom_json: dict, target_px: int = TARGET_PX) -> GeoBox:
    geom = Geometry(geom_json, crs="EPSG:4326").to_crs(PACIFIC_EPSG)
    bbox = geom.boundingbox
    resolution = max(bbox.span_x, bbox.span_y) / target_px
    return GeoBox.from_bbox(
        (bbox.left, bbox.bottom, bbox.right, bbox.top),
        crs=PACIFIC_EPSG,
        resolution=resolution,
    )


NODATA_COLOR = np.array([255, 165, 0, 255], dtype="uint8")  # orange, opaque


def write_rgb_png(ds, path: Path, vmin: float = 0.0, vmax: float = 3000.0) -> None:
    path.unlink(missing_ok=True)  # avoid any doubt about a stale file being seen
    rgba = ds.odc.to_rgba(vmin=vmin, vmax=vmax).values.copy()
    rgba[rgba[..., 3] == 0] = NODATA_COLOR
    Image.fromarray(rgba, "RGBA").save(path)


def main(
    datetime: Annotated[str, typer.Option(help="STAC datetime range.")] = "2024",
    regions_path: Annotated[Path, typer.Option()] = Path("tests/test_regions.geojson"),
    output_dir: Annotated[Path, typer.Option()] = Path("tests/output"),
    region: Annotated[
        list[str] | None, typer.Option(help="Filter to region name(s). May repeat.")
    ] = None,
    masker: Annotated[
        list[str] | None, typer.Option(help="Filter to masker name(s). May repeat.")
    ] = None,
    min_timesteps: Annotated[int, typer.Option()] = 5,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite", help="Redo files that already exist."
        ),
    ] = False,
) -> None:
    configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    output_dir.mkdir(parents=True, exist_ok=True)

    gdf = gpd.read_file(regions_path)
    if region:
        gdf = gdf[gdf["name"].isin(region)]

    maskers = {
        "old": lambda d: mask_clouds_old(d, filters=OLD_FILTERS, keep_ints=True),
        "new": mask_clouds_new,
        "omni": mask_clouds_omni,
        "tmask": mask_clouds_tmask,
        "and": mask_clouds_ensemble_and,
        "cloudsen12": mask_clouds_cloudsen12,
    }
    if masker:
        unknown = set(masker) - set(maskers)
        if unknown:
            raise typer.BadParameter(f"Unknown masker(s): {', '.join(sorted(unknown))}")
        maskers = {k: v for k, v in maskers.items() if k in masker}

    rgb_bands = ("red", "green", "blue")

    for _, row in gdf.iterrows():
        name = row["name"]

        pending = {tag: output_dir / f"{name}_{tag}.png" for tag in maskers}
        if not overwrite:
            pending = {tag: path for tag, path in pending.items() if not path.exists()}
        if not pending:
            print(f"[{name}] all outputs exist, skipping (use --overwrite to redo)")
            continue

        geobox = geobox_for(row.geometry.__geo_interface__)
        print(f"[{name}] geobox shape={geobox.shape}")

        items = PystacSearcher(
            catalog=CATALOG, collections=[COLLECTION], datetime=datetime
        ).search(area=geobox)
        if len(items) < min_timesteps:
            print(f"[{name}] only {len(items)} scenes (<{min_timesteps}), skipping")
            continue

        load_bands = list(dict.fromkeys(["scl", *rgb_bands, *AUX_BANDS[1:]]))
        if "cloudsen12" in pending:
            load_bands = list(dict.fromkeys([*load_bands, *CLOUDSEN12_BANDS]))

        data = OdcLoader(
            bands=load_bands,
            chunks=dict(time=1, x=1024, y=1024),
            groupby="solar_day",
            fail_on_error=False,
            nodata=0,
        ).load(items, areas=geobox)

        for tag, out_path in pending.items():
            masked = maskers[tag](data)
            drop = [v for v in masked.data_vars if v not in rgb_bands]
            masked = masked.drop_vars(drop)
            geomad = geomedian_with_mads(
                masked, work_chunks=(1000, 1000), num_threads=4, maxiters=100
            ).compute()
            write_rgb_png(geomad, out_path)
            print(f"[{name}] wrote {out_path}")


if __name__ == "__main__":
    typer.run(main)
