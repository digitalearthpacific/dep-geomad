import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from run_task import S2_BANDS  # noqa: E402
from stac_metadata import (  # noqa: E402
    S2_ASSET_METADATA,
    SENSOR_COMMON_PROPERTIES,
    build_asset_overrides,
)
from utils import GeoMADPostProcessor  # noqa: E402


def test_every_s2_reflectance_band_has_eo_metadata():
    reflectance_bands = [b for b in S2_BANDS if b != "scl"]
    assert set(reflectance_bands) == set(S2_ASSET_METADATA.keys())
    for band, meta in S2_ASSET_METADATA.items():
        assert "title" in meta
        eo_bands = meta["extra_fields"]["eo:bands"]
        assert len(eo_bands) == 1
        assert {"name", "common_name", "center_wavelength", "full_width_half_max"} <= set(
            eo_bands[0].keys()
        )


def test_build_asset_overrides():
    s2 = build_asset_overrides("s2", visual=True)
    assert s2["red"]["extra_fields"]["eo:bands"][0]["name"] == "B04"
    assert s2["emad"]["title"] == "Euclidean median absolute deviation (EMAD)"
    assert s2["visual"] == {"roles": ["visual"], "title": "True colour image"}

    s2_no_vis = build_asset_overrides("s2", visual=False)
    assert "visual" not in s2_no_vis

    s1 = build_asset_overrides("s1", visual=False)
    assert "red" not in s1
    assert "emad" in s1


def test_postprocessor_adds_sensor_common_properties():
    ds = xr.Dataset(
        {"red": (("y", "x"), np.zeros((2, 2), dtype="uint16"))},
        attrs={"stac_properties": {"datetime": "2025-07-02T12:00:00Z"}},
    )
    out = GeoMADPostProcessor(
        extra_stac_properties=SENSOR_COMMON_PROPERTIES["s2"]
    ).process(ds)
    props = out.attrs["stac_properties"]
    assert props["constellation"] == "sentinel-2"
    assert props["instruments"] == ["msi"]
    assert props["datetime"] == "2025-07-02T12:00:00Z"


def test_stac_creator_end_to_end_eo_bands_and_thumbnail(tmp_path):
    from dep_tools.namers import GenericItemPath
    from dep_tools.stac_utils import EO_SCHEMA, StacCreator
    from odc.geo.geobox import GeoBox
    from odc.geo.xr import assign_crs, write_cog
    from PIL import Image

    gb = GeoBox.from_bbox(
        (3336000, -2080000, 3346000, -2070000), "epsg:3832", resolution=1000
    )
    shape = (10, 10)
    ds = xr.Dataset(
        {
            "red": (("y", "x"), np.full(shape, 1500, dtype="uint16")),
            "green": (("y", "x"), np.full(shape, 1200, dtype="uint16")),
            "blue": (("y", "x"), np.full(shape, 900, dtype="uint16")),
            "count": (("y", "x"), np.full(shape, 20, dtype="uint16")),
        },
        attrs={"stac_properties": {"datetime": "2025-07-02T12:00:00Z"}},
    )
    ds = assign_crs(
        ds.assign_coords(y=gb.coords["y"].values, x=gb.coords["x"].values), gb.crs
    )
    for b in ("red", "green", "blue"):
        ds[b].odc.nodata = 0

    out = GeoMADPostProcessor(
        vars=["red", "green", "blue"],
        scale=0.0001,
        offset=0.0,
        visual=True,
        extra_stac_properties=SENSOR_COMMON_PROPERTIES["s2"],
    ).process(ds)

    itempath = GenericItemPath(
        sensor="s2",
        dataset_id="geomad",
        version="1.0.0",
        time="2025",
        full_path_prefix=str(tmp_path),
    )
    for var in out:
        cog_path = Path(itempath.path("66,20", var, absolute=True))
        cog_path.parent.mkdir(parents=True, exist_ok=True)
        write_cog(out[var], cog_path, overwrite=True)

    item = StacCreator(
        itempath=itempath,
        with_raster=True,
        asset_overrides=build_asset_overrides("s2", visual=True),
        thumbnail="visual",
    ).process(out, "66,20")

    assert EO_SCHEMA in item.stac_extensions
    assert item.properties["constellation"] == "sentinel-2"
    assert item.properties["instruments"] == ["msi"]
    assert item.assets["red"].title == "Red (B04)"
    assert item.assets["red"].extra_fields["eo:bands"][0]["common_name"] == "red"
    assert "raster:bands" in item.assets["red"].extra_fields
    assert item.assets["count"].title == "Clear observation count"

    thumb = item.assets["thumbnail"]
    assert thumb.media_type == "image/png"
    assert thumb.roles == ["thumbnail"]
    with Image.open(thumb.href) as img:
        assert img.format == "PNG"
        assert img.mode == "RGBA"
        assert img.size == (10, 10)
