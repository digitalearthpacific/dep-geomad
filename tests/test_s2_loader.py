"""Checks for the Sentinel-2 JP2 offset fix. Run with: pytest tests/test_s2_loader.py"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dep_tools.exceptions import EmptyCollectionError  # noqa: E402
from dep_tools.loaders import OdcLoader  # noqa: E402
from utils import (  # noqa: E402
    Sentinel2Loader,
    has_boa_offset,
    is_jp2,
    merge_by_solar_day,
    remove_boa_offset,
)


def _item(href, baseline):
    return SimpleNamespace(
        # COG items also list the JP2 as an extra asset
        assets={
            "red": SimpleNamespace(href=href),
            "red-jp2": SimpleNamespace(href="s3://b/R10m/B04.jp2"),
        },
        properties={"s2:processing_baseline": baseline},
    )


def _ds(times, red, scl=4):
    shape = (len(times), 1, 2)
    return xr.Dataset(
        {
            "red": (("time", "y", "x"), np.array(red, "uint16").reshape(shape)),
            "scl": (("time", "y", "x"), np.full(shape, scl, "uint8")),
        },
        coords={"time": pd.to_datetime(times), "y": [0], "x": [0, 1]},
    ).chunk(time=1)


def test_has_boa_offset():
    assert has_boa_offset(_item("s3://b/R10m/B04.jp2", "05.11"))
    assert not has_boa_offset(_item("s3://b/R10m/B04.jp2", "03.01"))  # before 2022
    assert not has_boa_offset(_item("https://b/B04.tif", "05.11"))  # COG


def test_remove_boa_offset():
    ds = _ds(["2025-01-22T22:10", "2025-01-27T22:10"], [0, 400, 1000, 1466])
    ds["red"].attrs["nodata"] = 0
    out = remove_boa_offset(ds)
    assert out.red.values.ravel().tolist() == [0, 1, 1, 466]
    assert out.red.dtype == "uint16" and out.red.attrs["nodata"] == 0
    assert (out.scl.values == 4).all()


def test_merge_by_solar_day():
    # At 180 E, 22:10 UTC is the next solar day; both sets of scenes are
    # minutes apart on the 22nd, and only the second has the 27th.
    cog = _ds(["2025-01-22T22:10"], [0, 300])
    jp2 = _ds(["2025-01-22T22:12", "2025-01-27T22:10"], [111, 222, 333, 444])
    out = merge_by_solar_day(cog, jp2, longitude=180.0)
    assert out.sizes["time"] == 2
    assert out.red.values.reshape(2, 2).tolist() == [[111, 300], [333, 444]]
    assert out.red.dtype == "uint16" and out.red.chunks[0] == (1, 1)


def test_exclude_jp2(monkeypatch):
    loaded = []
    monkeypatch.setattr(
        OdcLoader, "load", lambda self, items, areas=None: loaded.append(items)
    )
    cog, jp2 = _item("https://b/B04.tif", "05.11"), _item(
        "s3://b/R10m/B04.jp2", "05.11"
    )
    assert is_jp2(jp2) and not is_jp2(cog)
    Sentinel2Loader(include_jp2=False).load([cog, jp2])
    assert loaded == [[cog]]


def test_skips_items_without_red(monkeypatch):
    loaded = []
    monkeypatch.setattr(
        OdcLoader, "load", lambda self, items, areas=None: loaded.append(items)
    )
    cog = _item("https://b/B04.tif", "05.11")
    broken = SimpleNamespace(
        assets={}, id="bad", get_self_href=lambda: None, properties={}
    )
    Sentinel2Loader().load([cog, broken])
    assert loaded == [[cog]]
    with pytest.raises(EmptyCollectionError):
        Sentinel2Loader().load([broken])
