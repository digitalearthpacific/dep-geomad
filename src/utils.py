from logging import Logger, getLogger
import time

import dask
import numpy as np
import odc.geo.xr  # noqa: F401  registers the .odc accessor
from datacube_compute import geomedian_with_mads
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.loaders import OdcLoader
from dep_tools.processors import Processor
from odc.algo import erase_bad, mask_cleanup
import xarray
from xarray import DataArray, Dataset

# ESA adds 1000 to Sentinel-2 L2A reflectance from processing baseline 04.00
# (January 2022) on. Earth Search's COGs have it removed; the original JP2s don't.
BOA_OFFSET = 1000
BOA_OFFSET_BASELINE = 4.0

CLEAR_FRACTION_SCALE = 0.0001
UINT16_NODATA = 65535
CLEAR_FRACTION_NODATA = UINT16_NODATA
COUNT_NODATA = UINT16_NODATA
MAD_NODATA = UINT16_NODATA

SCL_VALUES = {
    "saturated or defective": 1,
    "cloud shadows": 3,
    "cloud medium probability": 8,
    "cloud high probability": 9,
    "thin cirrus": 10,
}

DEFAULT_S2_MASK_FILTERS = {
    "saturated or defective": [],
    ("cloud medium probability", "cloud high probability"): [
        ["opening", 3],
        ["closing", 3],
        ["dilation", 3],
    ],
}

DEFAULT_GEOMAD_OPTIONS = {
    "num_threads": 4,
    "work_chunks": (1000, 1000),
    "maxiters": 1000,
}


def is_jp2(item) -> bool:
    """Whether a Sentinel-2 L2A STAC Item's band assets are ESA's original JP2s
    rather than COGs. (Items with COGs also list the JP2s, as extra
    `<band>-jp2` assets.)"""
    return item.assets["red"].href.endswith(".jp2")


def has_boa_offset(item) -> bool:
    """Whether a Sentinel-2 L2A STAC Item's data still includes ESA's +1000
    offset: its band assets are JP2s, from baseline 04.00 or later."""
    baseline = float(item.properties.get("s2:processing_baseline", 0))
    return is_jp2(item) and baseline >= BOA_OFFSET_BASELINE


def remove_boa_offset(ds: Dataset) -> Dataset:
    """Subtract ESA's +1000 offset from the reflectance bands of `ds`. Nodata
    (0) stays 0 and valid values stay at least 1. The scl band is untouched."""
    for name, band in ds.data_vars.items():
        if name == "scl":
            continue
        fixed = (band.clip(min=BOA_OFFSET + 1) - BOA_OFFSET).where(band > 0, 0)
        ds[name] = fixed.astype(band.dtype).assign_attrs(band.attrs)
        ds[name].encoding = band.encoding
    return ds


def merge_by_solar_day(first: Dataset, second: Dataset, longitude: float) -> Dataset:
    """Merge two datasets into one observation per solar day, taking `first`
    where it has data and `second` where it is nodata (0)."""
    offset = np.timedelta64(int(longitude / 15 * 3600), "s")

    def by_day(ds):
        return ds.assign_coords(time=(ds.time + offset).dt.floor("D"))

    first, second = by_day(first), by_day(second)
    days = np.union1d(first.time.values, second.time.values)
    first = first.reindex(time=days, fill_value=0)
    second = second.reindex(time=days, fill_value=0)
    merged = first.where(first != 0, second)
    for name in merged.data_vars:
        merged[name].encoding = first[name].encoding
    return merged.chunk(time=1)


class Sentinel2Loader(OdcLoader):
    """An OdcLoader that makes Earth Search's JP2-only Sentinel-2 scenes match
    its COGs.

    Earth Search has no COGs for some MGRS squares (e.g. 1KAV and 1KAA, on the
    antimeridian); their Items point at ESA's original JP2s, which still include
    the +1000 reflectance offset (see :func:`has_boa_offset`). Those scenes are
    loaded separately, the offset is removed, and they fill in where the COG
    scenes have no data for the same solar day.

    Args:
        include_jp2: Set to False to leave the JP2-only scenes out altogether.
        log: Logger for warnings about skipped items.
        **kwargs: Passed to :class:`OdcLoader`.
    """

    def __init__(self, include_jp2: bool = True, log: Logger | None = None, **kwargs):
        super().__init__(**kwargs)
        self._include_jp2 = include_jp2
        self._log = log if log is not None else getLogger("GEOMAD")

    def load(self, items, areas=None):
        items = list(items)
        broken = [i for i in items if "red" not in i.assets]
        if broken:
            for item in broken:
                self._log.warning(
                    f"Skipping item {item.id} with no 'red' asset: {item.get_self_href()}"
                )
            items = [i for i in items if "red" in i.assets]
            if not items:
                raise EmptyCollectionError("No items with a 'red' asset")
        if not self._include_jp2:
            items = [i for i in items if not is_jp2(i)]
            if not items:
                raise EmptyCollectionError("No items left without the JP2-only scenes")
        offset_items = [i for i in items if has_boa_offset(i)]
        other_items = [i for i in items if not has_boa_offset(i)]
        if not offset_items:
            return super().load(items, areas)

        fixed = remove_boa_offset(super().load(offset_items, areas))
        if not other_items:
            return fixed
        longitude = areas.extent.centroid.to_crs("EPSG:4326").coords[0][0]
        return merge_by_solar_day(super().load(other_items, areas), fixed, longitude)


def _mask_halo_pixels(mask_filters: dict) -> int:
    """Compute the spatial halo radius (in pixels) needed around a sub-tile seam
    so morphological cleanup matches full-tile masking bit-for-bit."""
    max_radius = 0
    for ops in mask_filters.values():
        radius = 0
        for op, r in ops:
            if op in ("opening", "closing"):
                radius += 2 * int(r)
            else:
                radius += int(r)
        if radius > max_radius:
            max_radius = radius
    return max_radius


def _subtile_slices(ds: Dataset, dim: str, n: int) -> list[slice]:
    """Partition `dim` into up to `n` contiguous slices aligned to Dask chunks."""
    size = ds.sizes[dim]
    if n <= 1 or size == 0:
        return [slice(0, size)]

    if ds.chunks and dim in ds.chunks:
        chunk_sizes = ds.chunks[dim]
        if len(chunk_sizes) <= 1:
            return [slice(0, size)]
        groups = np.array_split(chunk_sizes, min(n, len(chunk_sizes)))
        slices: list[slice] = []
        pos = 0
        for grp in groups:
            step = int(np.sum(grp))
            slices.append(slice(pos, pos + step))
            pos += step
        return slices

    groups = np.array_split(np.arange(size), min(n, size))
    return [slice(int(g[0]), int(g[-1]) + 1) for g in groups if len(g) > 0]


def build_cloud_mask(scl: DataArray, mask_filters: dict) -> DataArray:
    """Build a boolean cloud/nodata mask from an SCL DataArray."""
    mask = scl == 0

    for label, ops in mask_filters.items():
        if isinstance(label, tuple):
            to_mask = scl.isin([SCL_VALUES[v] for v in label])
        else:
            to_mask = scl == SCL_VALUES[label]
        mask = mask | (mask_cleanup(to_mask, ops) if ops else to_mask)

    return mask


def mask_clouds(xr: Dataset, mask_filters: dict) -> Dataset:
    """Mask nodata and configured SCL classes (with optional morphological
    cleanup) from `xr`."""
    return erase_bad(xr, build_cloud_mask(xr["scl"], mask_filters))


def _as_uint16_band(
    template: DataArray,
    data: np.ndarray,
    nodata: int = UINT16_NODATA,
    scale: float | None = None,
    offset: float | None = None,
) -> DataArray:
    """Wrap a uint16 array with `template`'s coords/dims, clean nodata, and
    optional scale/offset attrs."""
    result = template.copy(data=data.astype("uint16", copy=False))
    result.attrs = {
        k: v for k, v in template.attrs.items() if k not in ("nodata", "_FillValue")
    }
    result.odc.nodata = nodata
    if scale is not None:
        result.attrs["scales"] = scale
    if offset is not None:
        result.attrs["offsets"] = offset
    return result


def _compute_clear_fraction(count: DataArray, total_count: DataArray) -> DataArray:
    """Compute clear observation fraction (`count / total_count`) as uint16
    scaled by 0.0001 (0..10000 -> 0.0..1.0), with nodata=65535 where
    `total_count == 0`."""
    c = count.values.astype("float64", copy=False)
    t = total_count.values.astype("float64", copy=False)
    valid = t > 0
    out = np.full(c.shape, CLEAR_FRACTION_NODATA, dtype="uint16")
    frac = np.clip(c[valid] / t[valid], 0.0, 1.0)
    out[valid] = np.rint(frac / CLEAR_FRACTION_SCALE).astype("uint16")
    return _as_uint16_band(
        count, out, nodata=CLEAR_FRACTION_NODATA, scale=CLEAR_FRACTION_SCALE, offset=0.0
    )


def _quantize_mad_uint16(
    da: DataArray, scale: float, already_scaled: bool
) -> DataArray:
    """Quantize a float MAD band to uint16 with nodata=65535 and scale/offset attrs.

    `emad` is already in digital-number units (1/scale of reflectance), while
    `smad` and `bcmad` are dimensionless [0, 1] floats that need dividing by `scale`.
    """
    vals = da.values.astype("float64", copy=False)
    valid = np.isfinite(vals)
    scaled = vals if already_scaled else vals / scale
    out = np.full(vals.shape, MAD_NODATA, dtype="uint16")
    out[valid] = np.clip(np.rint(scaled[valid]), 0, MAD_NODATA - 1).astype("uint16")
    return _as_uint16_band(da, out, nodata=MAD_NODATA, scale=scale, offset=0.0)


class GeoMADProcessor(Processor):
    def __init__(
        self,
        send_area_to_processor: bool = False,
        min_timesteps: int = 0,
        geomad_options: dict | None = None,
        drop_vars: list[str] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(send_area_to_processor, **kwargs)
        self.min_timesteps = min_timesteps
        self.geomad_options = (
            dict(geomad_options)
            if geomad_options is not None
            else dict(DEFAULT_GEOMAD_OPTIONS)
        )
        self.drop_vars = list(drop_vars) if drop_vars is not None else []

    def _prepare_input(self, xr: Dataset) -> Dataset:
        if xr.time.size < self.min_timesteps:
            raise EmptyCollectionError(
                f"{xr.time.size} is less than {self.min_timesteps} timesteps"
            )
        return xr.drop_vars(self.drop_vars) if self.drop_vars else xr

    def process(self, xr: Dataset) -> Dataset:
        raise NotImplementedError(
            "GeoMADProcessor is an abstract class. Use GeoMADSentinel1Processor or GeoMADSentinel2Processor instead."
        )


class GeoMADSentinel2Processor(GeoMADProcessor):
    def __init__(
        self,
        drop_vars: list[str] | None = None,
        mask_filters: dict | None = None,
        subtiles: int | tuple[int, int] = (1, 1),
        log: Logger | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            drop_vars=["scl"] if drop_vars is None else drop_vars,
            **kwargs,
        )
        self.mask_filters = (
            dict(mask_filters)
            if mask_filters is not None
            else dict(DEFAULT_S2_MASK_FILTERS)
        )
        self.subtiles = (subtiles, subtiles) if isinstance(subtiles, int) else subtiles
        self._log = log or getLogger(__name__)

    def _finalize_counts(self, geomad: Dataset, total_count: DataArray) -> Dataset:
        geomad["clear_fraction"] = _compute_clear_fraction(geomad["count"], total_count)

        # Mark pixels with no source observations (total_count == 0) as nodata
        # (65535) so observed-but-100%-cloudy pixels remain valid 0s.
        count_vals = np.where(
            total_count.values > 0, geomad["count"].values, COUNT_NODATA
        )
        geomad["count"] = _as_uint16_band(
            geomad["count"], count_vals, nodata=COUNT_NODATA
        )
        return geomad

    def process(self, xr: Dataset) -> Dataset:
        if xr.time.size < self.min_timesteps:
            raise EmptyCollectionError(
                f"{xr.time.size} is less than {self.min_timesteps} timesteps"
            )

        ny_sub, nx_sub = self.subtiles
        y_slices = _subtile_slices(xr, "y", ny_sub)
        x_slices = _subtile_slices(xr, "x", nx_sub)

        if len(y_slices) == 1 and len(x_slices) == 1:
            # Count valid (non-nodata) observations per pixel before cloud
            # masking, evaluated in the same compute pass so `scl` is read once.
            total_count = (xr["scl"] != 0).sum(dim="time", dtype="uint16")
            xr = mask_clouds(xr, mask_filters=self.mask_filters)
            xr = self._prepare_input(xr)
            geomad_lazy = geomedian_with_mads(xr, **self.geomad_options)
            geomad, total_count = dask.compute(geomad_lazy, total_count)
            return self._finalize_counts(geomad, total_count)

        halo = _mask_halo_pixels(self.mask_filters)
        height, width = xr.sizes["y"], xr.sizes["x"]
        n_total = len(y_slices) * len(x_slices)
        spectral_vars = [v for v in xr.data_vars if v not in self.drop_vars]
        is_chunked = bool(xr.chunks)

        geomad_grid: list[list[Dataset]] = []
        count_grid: list[list[DataArray]] = []
        idx = 0

        for y_slice in y_slices:
            geomad_row: list[Dataset] = []
            count_row: list[DataArray] = []
            y0, y1 = y_slice.start, y_slice.stop
            y0_pad = max(0, y0 - halo)
            y1_pad = min(height, y1 + halo)

            for x_slice in x_slices:
                idx += 1
                t0 = time.perf_counter()
                x0, x1 = x_slice.start, x_slice.stop
                x0_pad = max(0, x0 - halo)
                x1_pad = min(width, x1 + halo)

                # Pad ONLY `scl` (1 uint8 band) and rechunk spatially to a single
                # chunk so `mask_cleanup`'s map_overlap never hits small halo chunks.
                scl_padded = xr["scl"].isel(
                    y=slice(y0_pad, y1_pad), x=slice(x0_pad, x1_pad)
                )
                if is_chunked:
                    scl_padded = scl_padded.chunk({"y": -1, "x": -1})

                crop_y = slice(y0 - y0_pad, y1 - y0_pad)
                crop_x = slice(x0 - x0_pad, x1 - x0_pad)

                total_count_sub = (scl_padded.isel(y=crop_y, x=crop_x) != 0).sum(
                    dim="time", dtype="uint16"
                )
                mask_sub = build_cloud_mask(scl_padded, self.mask_filters).isel(
                    y=crop_y, x=crop_x
                )

                # Slice spectral bands unpadded on exact chunk boundaries.
                bands_sub = xr[spectral_vars].isel(y=y_slice, x=x_slice)
                if is_chunked and bands_sub.chunks:
                    mask_sub = mask_sub.chunk(
                        {"y": bands_sub.chunks["y"], "x": bands_sub.chunks["x"]}
                    )

                masked_sub = erase_bad(bands_sub, mask_sub)
                geomad_lazy = geomedian_with_mads(masked_sub, **self.geomad_options)
                geomad_sub, total_count_sub = dask.compute(geomad_lazy, total_count_sub)
                self._log.info(
                    f"Sub-tile {idx}/{n_total} (y={y0}:{y1}, x={x0}:{x1}) "
                    f"complete in {time.perf_counter() - t0:.1f}s"
                )
                geomad_row.append(geomad_sub)
                count_row.append(total_count_sub)

            geomad_grid.append(geomad_row)
            count_grid.append(count_row)

        concat_kwargs = dict(
            coords="minimal",
            compat="override",
            combine_attrs="override",
        )
        geomad = xarray.concat(
            [
                xarray.concat(row, dim="x", data_vars="minimal", **concat_kwargs)
                for row in geomad_grid
            ],
            dim="y",
            data_vars="minimal",
            **concat_kwargs,
        )
        total_count = xarray.concat(
            [xarray.concat(row, dim="x", **concat_kwargs) for row in count_grid],
            dim="y",
            **concat_kwargs,
        )
        return self._finalize_counts(geomad, total_count)


class GeoMADSentinel1Processor(GeoMADProcessor):
    def process(self, xr: Dataset) -> Dataset:
        data = self._prepare_input(xr).compute()
        stats = {}
        for var in ("vv", "vh"):
            stats[f"mean_{var}"] = data[var].mean(dim="time", skipna=True)
            stats[f"stdev_{var}"] = data[var].std(dim="time", skipna=True)

        geomad = (
            geomedian_with_mads(data, **self.geomad_options).assign(stats).compute()
        )
        geomad["count"].odc.nodata = COUNT_NODATA
        return geomad


class GeoMADPostProcessor(Processor):
    def __init__(
        self,
        vars: list[str] | None = None,
        drop_vars: list[str] | None = None,
        scale: float | None = None,
        offset: float | None = None,
        visual: bool = False,
        visual_min_dn: float = 0,
        visual_max_dn: float = 3000,
        extra_stac_properties: dict | None = None,
    ):
        drop = set(drop_vars or [])
        self._vars = [v for v in (vars or []) if v not in drop]
        self._scale = scale
        self._offset = offset
        self._visual = visual
        # Stretch the true colour image from visual_min_dn to visual_max_dn. The
        # bands are stored as digital numbers; scale/offset are only metadata, so
        # they don't change the stretch.
        self._visual_vmin = visual_min_dn
        self._visual_vmax = visual_max_dn
        self._extra_stac_properties = (
            dict(extra_stac_properties) if extra_stac_properties else {}
        )

    def process(self, xr: Dataset) -> Dataset:
        for var in self._vars:
            if self._scale is not None:
                xr[var].attrs["scales"] = self._scale
            if self._offset is not None:
                xr[var].attrs["offsets"] = self._offset

        if self._scale is not None:
            for mad, already_scaled in (
                ("emad", True),
                ("smad", False),
                ("bcmad", False),
            ):
                if mad in xr:
                    xr[mad] = _quantize_mad_uint16(
                        xr[mad], scale=self._scale, already_scaled=already_scaled
                    )

        stac_props = dict(xr.attrs.get("stac_properties", {}))
        if "count" in xr:
            count = xr["count"].values
            nodata = xr["count"].odc.nodata
            valid = (
                count != nodata
                if nodata is not None
                else np.ones(count.shape, dtype=bool)
            )
            no_clear = (count == 0) | (~valid)
            stac_props["dep:zero_count_percent"] = round(
                float(no_clear.mean() * 100), 3
            )
            stac_props["dep:mean_count"] = (
                round(float(count[valid].mean()), 2) if valid.any() else 0.0
            )
        stac_props.update(self._extra_stac_properties)
        if stac_props:
            xr.attrs["stac_properties"] = stac_props

        if self._visual:
            # uint8 RGBA, with nodata (in red) transparent
            xr["visual"] = xr.odc.to_rgba(
                bands=("red", "green", "blue"),
                vmin=self._visual_vmin,
                vmax=self._visual_vmax,
            )
        return xr
