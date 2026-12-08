import sys
from pathlib import Path

import pytest
from dep_tools.namers import S3ItemPath

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import run_task  # noqa: E402


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("64,20", (64, 20)),
        ("064,020", (64, 20)),
        ("64_20", (64, 20)),
        ("064_020", (64, 20)),
    ],
)
def test_parse_tile_id(raw, expected):
    assert run_task._parse_tile_id(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2025", "2025--P1Y"),
        ("2025--P1Y", "2025--P1Y"),
        ("2025-01--P6M", "2025-01--P6M"),
        ("2025-07--P6M", "2025-07--P6M"),
        ("2023-01/2023-06", "2023-01/2023-06"),
    ],
)
def test_normalize_period(raw, expected):
    assert run_task._normalize_period(raw) == expected


def test_stac_path_matches_for_comma_and_underscore_tile_ids():
    period = run_task._normalize_period("2025")
    itempath = S3ItemPath(
        bucket="test-bucket",
        sensor="s2",
        dataset_id="geomad",
        version="1.0.0",
        time=period,
        full_path_prefix="https://test-bucket.s3.us-west-2.amazonaws.com/",
    )
    expected = "dep_s2_geomad/1-0-0/064/020/2025--P1Y/dep_s2_geomad_064_020_2025--P1Y.stac-item.json"
    assert itempath.stac_path(run_task._parse_tile_id("64,20")) == expected
    assert itempath.stac_path(run_task._parse_tile_id("064_020")) == expected
