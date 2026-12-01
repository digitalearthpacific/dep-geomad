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
