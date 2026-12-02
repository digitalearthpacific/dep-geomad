import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from utils import GeoMADPostProcessor, GeoMADSentinel2Processor  # noqa: E402


def test_processor_defaults_are_not_shared():
    p1 = GeoMADSentinel2Processor()
    p2 = GeoMADSentinel2Processor()

    p1.geomad_options["num_threads"] = 99
    p1.drop_vars.append("extra")

    assert p2.geomad_options["num_threads"] == 4
    assert p2.drop_vars == ["scl"]


def test_postprocessor_defaults_are_not_shared():
    p1 = GeoMADPostProcessor(vars=["red", "scl"], drop_vars=["scl"])
    p2 = GeoMADPostProcessor()

    assert p1._vars == ["red"]
    assert p2._vars == []


def test_mask_filters_geoparquet_serializable(tmp_path):
    import rustac

    processor = GeoMADSentinel2Processor()
    mask_filters = {
        ", ".join(k) if isinstance(k, tuple) else k: [
            f"{op}({radius})" for op, radius in v
        ]
        for k, v in processor.mask_filters.items()
    }
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": "test",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        "bbox": [0, 0, 1, 1],
        "properties": {
            "datetime": "2025-07-02T12:00:00Z",
            "dep:parameters": {"mask_filters": mask_filters},
        },
        "links": [],
        "assets": {},
    }
    out = tmp_path / "items.parquet"
    rustac.write_sync(str(out), [item])
    assert out.exists() and out.stat().st_size > 0


def test_postprocessor_scales_mads_and_writes_stac_scale_offset(tmp_path):
    import numpy as np
    import rasterio
    import xarray as xr
    from dep_tools.namers import GenericItemPath
    from dep_tools.stac_utils import get_stac_item
    from odc.geo.geobox import GeoBox
    from odc.geo.xr import assign_crs

    gb = GeoBox.from_bbox(
        (3336000, -2080000, 3346000, -2070000), "epsg:3832", resolution=1000
    )
    shape = (10, 10)
    red = np.full(shape, 1500, dtype="uint16")
    red[0, 0] = 0
    emad = np.full(shape, 1091.6, dtype="float32")
    emad[0, 0] = np.nan
    smad = np.full(shape, 0.0335, dtype="float32")
    smad[0, 0] = np.nan
    smad[0, 1] = 0.0
    bcmad = np.full(shape, 0.2901, dtype="float32")
    bcmad[0, 0] = np.nan

    ds = xr.Dataset(
        {
            "red": (("y", "x"), red),
            "emad": (("y", "x"), emad),
            "smad": (("y", "x"), smad),
            "bcmad": (("y", "x"), bcmad),
        }
    )
    ds = assign_crs(
        ds.assign_coords(y=gb.coords["y"].values, x=gb.coords["x"].values), gb.crs
    )
    ds["red"].attrs["nodata"] = 0
    for mad in ("emad", "smad", "bcmad"):
        ds[mad].attrs["nodata"] = np.nan

    out = GeoMADPostProcessor(
        vars=["red"], scale=0.0001, offset=0.0, visual=False
    ).process(ds)

    assert out["emad"].dtype == "uint16"
    assert out["smad"].dtype == "uint16"
    assert out["bcmad"].dtype == "uint16"
    assert int(out["emad"].values[5, 5]) == 1092
    assert int(out["smad"].values[5, 5]) == 335
    assert int(out["smad"].values[0, 1]) == 0  # valid zero MAD != nodata
    assert int(out["bcmad"].values[5, 5]) == 2901
    for mad in ("emad", "smad", "bcmad"):
        assert int(out[mad].values[0, 0]) == 65535
        assert out[mad].odc.nodata == 65535

    # Write real COGs via odc.geo.xr.write_cog (same writer AwsDsCogWriter uses)
    # and verify STAC raster:bands scale/offset/nodata
    from odc.geo.xr import write_cog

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
    stac_item = get_stac_item(itempath, "66,20", out, with_raster=True)

    for band, expected_nodata in (
        ("red", 0.0),
        ("emad", 65535.0),
        ("smad", 65535.0),
        ("bcmad", 65535.0),
    ):
        rb = stac_item.assets[band].extra_fields["raster:bands"][0]
        assert rb["data_type"] == "uint16"
        assert rb["nodata"] == expected_nodata
        assert rb["scale"] == 0.0001
        assert rb["offset"] == 0.0
        with rasterio.open(stac_item.assets[band].href) as src:
            assert src.scales == (0.0001,)
            assert src.offsets == (0.0,)
