"""Level parsing — every spelling the original driver accepted, plus the module-key quirk."""

import pytest

from contrib.app.LookFast.lookfast_pipeline.config.levels import Level, LevelError, merge_levels, parse_levels


@pytest.mark.parametrize(
    "value,key",
    [(0.5, "50"), (0.05, "05"), ("0.5", "50"), ("50", "50"), ("05", "05"), (50, "50"), (1, "100"), (1.0, "100"),
     (0, "00"), ("100", "100"), (95.0, "95"), (0.999, "100")],
)
def test_parse_spellings(value, key):
    assert Level.parse(value).key == key


@pytest.mark.parametrize("bad", ["", "abc", -0.1, 101, True, None, [0.5]])
def test_parse_rejects(bad):
    with pytest.raises(LevelError):
        Level.parse(bad)


def test_fraction_roundtrip():
    assert Level.parse("40").fraction == 0.4
    assert Level.parse(0.4) == Level.parse("40") == Level.parse(40)


def test_module_key_matches_stage_module_truncation():
    # The stage modules compute f"{int(f * 100):02d}"; reproduce for every 2-digit percent.
    for pct in range(0, 101):
        lvl = Level(pct)
        assert lvl.module_key == f"{int((pct / 100.0) * 100):02d}"
    assert Level.parse(0.29).key == "29" and Level.parse(0.29).module_key == "28"
    assert Level.parse(0.5).module_key == "50"


def test_parse_levels_flattens_and_dedupes():
    assert [l.key for l in parse_levels([["50", "60"], 0.5, 0.4])] == ["50", "60", "40"]
    assert parse_levels(None) == []
    assert [l.key for l in merge_levels(parse_levels([0.5]), parse_levels(["40", "50"]))] == ["50", "40"]
