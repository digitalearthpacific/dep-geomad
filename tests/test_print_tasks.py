import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import print_tasks  # noqa: E402


def test_invalid_years_raises():
    with pytest.raises(ValueError, match="not a valid value for --years"):
        print_tasks.main(years="2020-2021-2022", version="1.0.0")


def test_filter_non_existing_tasks_with_limit_excludes_existing(monkeypatch):
    tasks = [
        {"tile-id": f"{i},99", "year": 2024, "version": "1.0.0"} for i in range(10)
    ]
    # Mark tiles 0..7 as already existing; only 8,99 and 9,99 are missing
    existing_prefixes = {f"/00{i}/099/" for i in range(8)}

    def fake_object_exists(bucket, stac_path, client=None):
        return any(prefix in stac_path for prefix in existing_prefixes)

    monkeypatch.setattr(print_tasks, "object_exists", fake_object_exists)
    monkeypatch.setattr(print_tasks.boto3, "client", lambda *_args, **_kw: object())

    result = print_tasks._filter_non_existing_tasks(
        tasks=tasks,
        output_bucket="test-bucket",
        base_product="s2",
        version="1.0.0",
        output_prefix=None,
        full_path_prefix="https://test-bucket.s3.us-west-2.amazonaws.com/",
        limit=1,
    )

    assert len(result) == 1
    assert result[0]["tile-id"] in {"8,99", "9,99"}


def test_main_check_stac_does_not_skip_s3_check_when_limited(monkeypatch, capsys):
    fake_tiles = [((i, 99), None) for i in range(6)]
    monkeypatch.setattr(print_tasks, "get_tiles", lambda **_kw: fake_tiles)
    monkeypatch.setattr(
        print_tasks, "get_s3_bucket_region", lambda _bucket: "us-west-2"
    )
    monkeypatch.setattr(print_tasks.boto3, "client", lambda *_args, **_kw: object())

    # Tiles 0..3 exist in S3; tiles 4 and 5 do not exist in S3.
    # Tile 4 has no STAC data, tile 5 has STAC data.
    def fake_object_exists(_bucket, stac_path, client=None):
        return any(f"/00{i}/099/" in stac_path for i in range(4))

    def fake_has_stac_data(tile_index, _year, _base_product, use_collection_one=False):
        return tile_index[0] != 4

    monkeypatch.setattr(print_tasks, "object_exists", fake_object_exists)
    monkeypatch.setattr(print_tasks, "_has_stac_data", fake_has_stac_data)

    print_tasks.main(
        years="2024",
        version="1.0.0",
        regions="ALL",
        limit="1",
        base_product="s2",
        output_bucket="test-bucket",
        check_stac=True,
    )

    out = json.loads(capsys.readouterr().out)
    assert out == [{"tile-id": "5,99", "year": "2024--P1Y", "version": "1.0.0"}]


def test_has_stac_data_reuses_client_and_supports_c1(monkeypatch):
    opened = []
    search_calls = []

    class FakeSearch:
        def items(self):
            return []

    class FakeClient:
        def search(self, **kwargs):
            search_calls.append(kwargs)
            return FakeSearch()

    def fake_open(url):
        opened.append(url)
        return FakeClient()

    monkeypatch.setattr(print_tasks.StacClient, "open", fake_open)
    if hasattr(print_tasks._STAC_CLIENTS, "clients"):
        delattr(print_tasks._STAC_CLIENTS, "clients")

    with patch.object(print_tasks, "bbox_across_180", return_value=[0, 0, 1, 1]):
        print_tasks._has_stac_data(
            (68, 18), "2024--P1Y", "s2", use_collection_one=False
        )
        print_tasks._has_stac_data((69, 18), "2024--P1Y", "s2", use_collection_one=True)

    assert len(opened) == 1
    assert search_calls[0]["collections"] == ["sentinel-2-l2a"]
    assert search_calls[0]["datetime"] == "2024"
    assert search_calls[1]["collections"] == ["sentinel-2-c1-l2a"]
    assert search_calls[1]["datetime"] == "2024"
