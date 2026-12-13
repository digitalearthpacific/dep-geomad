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


def test_compute_clear_fraction():
    import numpy as np
    import xarray as xr
    from utils import (
        CLEAR_FRACTION_NODATA,
        CLEAR_FRACTION_SCALE,
        _compute_clear_fraction,
    )

    count = xr.DataArray(np.array([[0, 0], [5, 10]], dtype="uint16"), dims=("y", "x"))
    total = xr.DataArray(np.array([[0, 10], [10, 10]], dtype="uint16"), dims=("y", "x"))
    cf = _compute_clear_fraction(count, total)

    assert cf.dtype == np.uint16
    assert cf.odc.nodata == CLEAR_FRACTION_NODATA
    assert cf.attrs["scales"] == CLEAR_FRACTION_SCALE
    assert cf.attrs["offsets"] == 0.0
    assert cf.values.tolist() == [[CLEAR_FRACTION_NODATA, 0], [5000, 10000]]


def test_s2_processor_outputs_clear_fraction():
    import numpy as np
    import pandas as pd
    import xarray as xr

    # 4 timesteps: pixel (0,0) always nodata (scl=0); pixel (0,1) 2/4 clear;
    # pixel (1,0) 4/4 cloudy (scl=9); pixel (1,1) 4/4 clear (scl=4).
    times = pd.date_range("2025-01-01", periods=4, freq="10D")
    scl = np.array(
        [
            [[0, 4], [9, 4]],
            [[0, 4], [9, 4]],
            [[0, 9], [9, 4]],
            [[0, 9], [9, 4]],
        ],
        dtype="uint8",
    )
    red = np.where(scl == 0, 0, 1000).astype("uint16")
    blue = np.where(scl == 0, 0, 800).astype("uint16")
    ds = xr.Dataset(
        {
            "scl": (("time", "y", "x"), scl),
            "red": (("time", "y", "x"), red),
            "blue": (("time", "y", "x"), blue),
        },
        coords={"time": times, "y": [0.0, 10.0], "x": [0.0, 10.0]},
    )
    for v in ("red", "blue"):
        ds[v].odc.nodata = 0

    proc = GeoMADSentinel2Processor(
        min_timesteps=1,
        mask_filters={"cloud high probability": []},
        geomad_options={"num_threads": 1, "work_chunks": (2, 2), "maxiters": 10},
    )
    out = proc.process(ds.chunk({"time": 1}))

    assert "clear_fraction" in out
    assert out["clear_fraction"].values.tolist() == [[65535, 5000], [0, 10000]]
    # Outside-swath pixel (0,0) gets nodata=65535; 100%-cloudy pixel (1,0) stays valid 0
    assert out["count"].odc.nodata == 65535
    assert out["count"].values.tolist() == [[65535, 2], [0, 4]]


def test_postprocessor_sets_zero_count_and_mean_count():
    import numpy as np
    import xarray as xr

    ds = xr.Dataset(
        {"count": (("y", "x"), np.array([[65535, 0], [10, 20]], dtype="uint16"))},
        attrs={"stac_properties": {"datetime": "2025-07-02T12:00:00Z"}},
    )
    ds["count"].odc.nodata = 65535
    out = GeoMADPostProcessor().process(ds)
    props = out.attrs["stac_properties"]
    assert props["datetime"] == "2025-07-02T12:00:00Z"
    # Both nodata (65535) and cloudy-zero (0) have no clear data -> 2/4 = 50%
    assert props["dep:zero_count_percent"] == 50.0
    # mean_count excludes nodata (65535): mean([0, 10, 20]) = 10.0
    assert props["dep:mean_count"] == 10.0


def test_mask_halo_pixels():
    from utils import DEFAULT_S2_MASK_FILTERS, _mask_halo_pixels

    assert _mask_halo_pixels(DEFAULT_S2_MASK_FILTERS) == 15
    assert _mask_halo_pixels({"saturated or defective": []}) == 0
    assert _mask_halo_pixels({"cloud": [["dilation", 4], ["erosion", 2]]}) == 6


def test_subtile_slices():
    import numpy as np
    import xarray as xr
    from utils import _subtile_slices

    # Dask-chunked 9600x9600 (6 chunks of 1600) -> 3 exact chunk-aligned subtiles
    ds_dask = xr.Dataset({"a": (("y", "x"), np.zeros((48, 48), dtype="uint8"))}).chunk(
        {"y": 8, "x": 8}
    )
    assert _subtile_slices(ds_dask, "y", 3) == [
        slice(0, 16),
        slice(16, 32),
        slice(32, 48),
    ]
    assert _subtile_slices(ds_dask, "y", 1) == [slice(0, 48)]

    # Single-chunk Dask array falls back to 1 slice
    ds_single = xr.Dataset(
        {"a": (("y", "x"), np.zeros((16, 16), dtype="uint8"))}
    ).chunk({"y": 16, "x": 16})
    assert _subtile_slices(ds_single, "y", 3) == [slice(0, 16)]

    # In-memory NumPy array splits evenly
    ds_np = xr.Dataset({"a": (("y", "x"), np.zeros((12, 12), dtype="uint8"))})
    assert _subtile_slices(ds_np, "y", 3) == [
        slice(0, 4),
        slice(4, 8),
        slice(8, 12),
    ]


def test_subtiles_bit_for_bit_equivalent_across_seams():
    import numpy as np
    import pandas as pd
    import xarray as xr
    from utils import DEFAULT_S2_MASK_FILTERS

    rng = np.random.default_rng(42)
    n_t, h, w = 6, 48, 48
    times = pd.date_range("2025-01-01", periods=n_t, freq="ME")

    # Start with clear vegetation (SCL=4) everywhere
    scl = np.full((n_t, h, w), 4, dtype="uint8")
    # Place clouds (8, 9), nodata (0), and saturated (1) directly on and
    # within 1-15 px of the sub-tile seams at y=16, 32 and x=16, 32.
    scl[0, 13:20, 13:20] = 9  # high cloud straddling (16, 16) seam
    scl[1, 30:36, 14:22] = 8  # medium cloud straddling (32, 16) seam
    scl[2, 15:18, 28:36] = 9  # cloud straddling (16, 32) seam
    scl[3, 10:15, 31:34] = 8  # cloud within halo of y=16, straddling x=32
    scl[4, 16, 16] = 1  # saturated pixel directly on seam
    scl[5, 31:33, 31:33] = 0  # outside-swath nodata straddling (32, 32)
    scl[:, 0:2, 0:2] = 0  # permanently outside swath

    red = rng.integers(200, 2000, size=(n_t, h, w), dtype="uint16")
    green = rng.integers(200, 2000, size=(n_t, h, w), dtype="uint16")
    blue = rng.integers(200, 2000, size=(n_t, h, w), dtype="uint16")
    for band in (red, green, blue):
        band[scl == 0] = 0

    ys = np.arange(h, dtype="float64") * -10.0 + 1000.0
    xs = np.arange(w, dtype="float64") * 10.0 + 500.0
    ds = xr.Dataset(
        {
            "scl": (("time", "y", "x"), scl),
            "red": (("time", "y", "x"), red),
            "green": (("time", "y", "x"), green),
            "blue": (("time", "y", "x"), blue),
        },
        coords={"time": times, "y": ys, "x": xs},
    ).odc.assign_crs("EPSG:3832")
    for v in ("red", "green", "blue"):
        ds[v].odc.nodata = 0

    ds_chunked = ds.chunk({"time": 1, "y": 8, "x": 8})
    geomad_opts = {"num_threads": 1, "work_chunks": (8, 8), "maxiters": 20}

    out_1x1 = GeoMADSentinel2Processor(
        min_timesteps=1,
        mask_filters=DEFAULT_S2_MASK_FILTERS,
        geomad_options=geomad_opts,
        subtiles=(1, 1),
    ).process(ds_chunked)

    out_3x3 = GeoMADSentinel2Processor(
        min_timesteps=1,
        mask_filters=DEFAULT_S2_MASK_FILTERS,
        geomad_options=geomad_opts,
        subtiles=(3, 3),
    ).process(ds_chunked)

    assert set(out_3x3.data_vars) == set(out_1x1.data_vars)
    assert out_3x3.odc.geobox == out_1x1.odc.geobox
    for v in out_1x1.data_vars:
        assert np.array_equal(
            out_3x3[v].values, out_1x1[v].values, equal_nan=True
        ), f"Mismatch in band {v}"
        assert out_3x3[v].dtype == out_1x1[v].dtype
        nd3, nd1 = out_3x3[v].odc.nodata, out_1x1[v].odc.nodata
        assert (nd3 == nd1) or (
            isinstance(nd3, float)
            and isinstance(nd1, float)
            and np.isnan(nd3)
            and np.isnan(nd1)
        )

    # Verify post-processing (visual RGBA + MAD quantization + STAC props) matches
    pp = GeoMADPostProcessor(
        vars=["red", "green", "blue"], scale=0.0001, offset=0.0, visual=True
    )
    post_1x1 = pp.process(out_1x1.copy(deep=True))
    post_3x3 = pp.process(out_3x3.copy(deep=True))
    for v in post_1x1.data_vars:
        assert np.array_equal(
            post_3x3[v].values, post_1x1[v].values, equal_nan=True
        ), f"Post-processed mismatch in {v}"
    assert post_3x3.attrs["stac_properties"] == post_1x1.attrs["stac_properties"]
