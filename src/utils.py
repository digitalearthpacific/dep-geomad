from logging import Logger, getLogger

import dask
import numpy as np
import odc.geo.xr  # noqa: F401  registers the .odc accessor
from datacube_compute import geomedian_with_mads
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.loaders import OdcLoader
from dep_tools.processors import Processor
from xarray import DataArray, Dataset
from odc.algo import mask_cleanup, erase_bad

# ESA adds 1000 to Sentinel-2 L2A reflectance from processing baseline 04.00
# (January 2022) on. Earth Search's COGs have it removed; the original JP2s don't.
BOA_OFFSET = 1000
BOA_OFFSET_BASELINE = 4.0

CLEAR_FRACTION_SCALE = 0.0001
CLEAR_FRACTION_NODATA = 65535
COUNT_NODATA = 65535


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


def mask_clouds(xr: Dataset, mask_filters: dict) -> Dataset:
    """Takes a dictionary of value to a list of functions to mask that value in the scl
    band of the input xarray. Do this in the Datacubey way...

    Example mask_filters: {"cloud shadows":[["dilation", 5]], "cloud medium probability":[["opening", 5], ["dilation", 5]], "cloud high probability":[["opening", 5], ["dilation", 5]], "thin cirrus":[["dilation", 5]]}
    """
    SCL_VALUE_LOOKUP = {
        "saturated or defective": 1,
        "cloud shadows": 3,
        "cloud medium probability": 8,
        "cloud high probability": 9,
        "thin cirrus": 10,
    }

    scl = xr["scl"]

    # Maintain nodata (0)
    mask = scl == 0
    assert mask.dtype == bool, f"mask dtype is {mask.dtype}, expected bool"

    # For each value, apply the list of functions to mask that value in the scl band
    for value, operation in mask_filters.items():
        if isinstance(value, tuple):
            to_mask = scl.isin([SCL_VALUE_LOOKUP[v] for v in value])
        else:
            to_mask = scl == SCL_VALUE_LOOKUP[value]
        # make sure we're still using ints
        assert to_mask.dtype == bool, f"to_mask dtype is {to_mask.dtype}, expected bool"
        next_mask = mask_cleanup(to_mask, operation) if operation else to_mask
        mask = mask | next_mask

    return erase_bad(xr, mask)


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
            else {"num_threads": 4, "work_chunks": (1000, 1000), "maxiters": 1000}
        )
        self.drop_vars = list(drop_vars) if drop_vars is not None else []

    def process(self, xr: Dataset) -> Dataset:
        # Raise an exception because this does nothing
        raise NotImplementedError(
            "GeoMADProcessor is an abstract class. Use GeoMADSentinel1Processor or GeoMADSentinel2Processor instead."
        )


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
    result = count.copy(data=out)
    result.attrs = {
        k: v for k, v in count.attrs.items() if k not in ("nodata", "_FillValue")
    }
    result.odc.nodata = CLEAR_FRACTION_NODATA
    result.attrs["scales"] = CLEAR_FRACTION_SCALE
    result.attrs["offsets"] = 0.0
    return result


class GeoMADSentinel2Processor(GeoMADProcessor):
    def __init__(
        self,
        drop_vars: list[str] | None = None,
        mask_filters: dict | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            drop_vars=["scl"] if drop_vars is None else drop_vars,
            **kwargs,
        )
        self.mask_filters = (
            dict(mask_filters)
            if mask_filters is not None
            else {
                "saturated or defective": [],
                ("cloud medium probability", "cloud high probability"): [
                    ["opening", 3],
                    ["closing", 3],
                    ["dilation", 3],
                ],
            }
        )

    def _mask_clouds(self, xr: Dataset) -> Dataset:
        return mask_clouds(xr, mask_filters=self.mask_filters)

    def process(self, xr: Dataset) -> Dataset:
        # Raise an exception if there's not enough data
        if xr.time.size < self.min_timesteps:
            raise EmptyCollectionError(
                f"{xr.time.size} is less than {self.min_timesteps} timesteps"
            )

        # Count valid (non-nodata) observations per pixel before cloud masking,
        # evaluated in the same compute pass as the geomedian so `scl` is only
        # read once.
        total_count = (xr["scl"] != 0).sum(dim="time", dtype="uint16")

        xr = self._mask_clouds(xr)

        if len(self.drop_vars) > 0:
            xr = xr.drop_vars(self.drop_vars)

        geomad_lazy = geomedian_with_mads(xr, **self.geomad_options)
        geomad, total_count = dask.compute(geomad_lazy, total_count)

        geomad["clear_fraction"] = _compute_clear_fraction(geomad["count"], total_count)

        # Mark pixels with no source observations (total_count == 0) as nodata
        # (65535) so observed-but-100%-cloudy pixels remain valid 0s.
        count_vals = np.where(
            total_count.values > 0, geomad["count"].values, COUNT_NODATA
        ).astype("uint16")
        count_da = geomad["count"].copy(data=count_vals)
        count_da.attrs = {
            k: v
            for k, v in geomad["count"].attrs.items()
            if k not in ("nodata", "_FillValue")
        }
        count_da.odc.nodata = COUNT_NODATA
        geomad["count"] = count_da

        return geomad


class GeoMADSentinel1Processor(GeoMADProcessor):
    def __init__(self, **kwargs) -> None:
        super(GeoMADSentinel1Processor, self).__init__(**kwargs)

    def process(self, xr: Dataset) -> Dataset:
        # Raise an exception if there's not enough data
        if xr.time.size < self.min_timesteps:
            raise EmptyCollectionError(
                f"{xr.time.size} is less than {self.min_timesteps} timesteps"
            )

        data = xr

        if len(self.drop_vars) > 0:
            data = data.drop_vars(self.drop_vars)

        # First compute the mean and standard deviation
        data = data.compute()  # Load into memory, so we only do it once
        stats = {}
        for var in ["vv", "vh"]:
            stats[f"mean_{var}"] = data[var].mean(dim="time", skipna=True)
            stats[f"stdev_{var}"] = data[var].std(dim="time", skipna=True)
        geomad = geomedian_with_mads(data, **self.geomad_options)

        # Append the computed statistics to the geomad output
        geomad = geomad.assign(stats).compute()

        # Use 65535 as nodata so valid 0 counts aren't masked out
        geomad["count"].odc.nodata = COUNT_NODATA

        return geomad


MAD_NODATA = 65535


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
    result = da.copy(data=out)
    result.attrs = {
        k: v for k, v in da.attrs.items() if k not in ("nodata", "_FillValue")
    }
    result.odc.nodata = MAD_NODATA
    result.attrs["scales"] = scale
    result.attrs["offsets"] = 0.0
    return result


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

    def process(self, xr: Dataset):
        if len(self._vars) != 0:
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

        if "count" in xr:
            count = xr["count"].values
            nodata = xr["count"].odc.nodata
            valid = (
                count != nodata
                if nodata is not None
                else np.ones(count.shape, dtype=bool)
            )
            no_clear = (count == 0) | (~valid)
            stac_props = dict(xr.attrs.get("stac_properties", {}))
            stac_props["dep:zero_count_percent"] = round(
                float(no_clear.mean() * 100), 3
            )
            stac_props["dep:mean_count"] = (
                round(float(count[valid].mean()), 2) if valid.any() else 0.0
            )
            xr.attrs["stac_properties"] = stac_props

        if self._extra_stac_properties:
            stac_props = dict(xr.attrs.get("stac_properties", {}))
            stac_props.update(self._extra_stac_properties)
            xr.attrs["stac_properties"] = stac_props

        if self._visual:
            # uint8 RGBA, with nodata (in red) transparent
            xr["visual"] = xr.odc.to_rgba(
                bands=("red", "green", "blue"),
                vmin=self._visual_vmin,
                vmax=self._visual_vmax,
            )
        return xr
