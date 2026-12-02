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
