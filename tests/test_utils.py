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
