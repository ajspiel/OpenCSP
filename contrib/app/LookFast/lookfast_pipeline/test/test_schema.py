"""LookFastConfig: typed accessors, overrides, level rules and the bug fixes they encode."""

from datetime import timedelta

import pytest

from contrib.app.LookFast.lookfast_pipeline.config.levels import Level
from contrib.app.LookFast.lookfast_pipeline.config.schema import (
    ConfigError,
    LookFastConfig,
    dms_to_decimal,
    hms_to_timedelta,
)


def test_dms_signed_vs_legacy():
    # Observer longitude from the end-to-end example INI.
    assert dms_to_decimal((-106, 30, 34.90)) == pytest.approx(-106.509694, abs=1e-6)
    assert dms_to_decimal((-106, 30, 34.90), "legacy") == pytest.approx(-105.490306, abs=1e-6)
    assert dms_to_decimal((34, 57, 44.56)) == dms_to_decimal((34, 57, 44.56), "legacy")
    assert dms_to_decimal((-0.0, 30, 0)) == -0.5
    with pytest.raises(ConfigError):
        dms_to_decimal((1, 2))
    with pytest.raises(ConfigError):
        dms_to_decimal((1, 2, 3), "other")


def test_hms_fix():
    assert hms_to_timedelta((1, 0, 0)) == timedelta(hours=1)  # original produced 1 day
    assert hms_to_timedelta((0, -2, 30)) == timedelta(minutes=-2, seconds=30)
    with pytest.raises(ConfigError):
        hms_to_timedelta((1, 2))


def test_real_ini_accessors(end_to_end_ini):
    cfg = LookFastConfig.from_ini(end_to_end_ini)
    assert [l.key for l in cfg.cam_levels] == ["50", "40"]
    assert [l.key for l in cfg.analysis_levels] == ["50"]
    lat, lon, elev = cfg.location("observer")
    assert lon == pytest.approx(-106.509694, abs=1e-6) and elev == 1756.8672
    assert cfg.camera_time_shift == timedelta(0)
    assert cfg.ideal_spot_cross_time.isoformat() == "2025-06-05T15:18:20-06:00"
    assert cfg.ideal_spot_details["axis_ratio"] == 1
    assert cfg.reference_pixel == (500, 900)
    assert cfg.toggle("frame_extraction", ("extracted_video_frames",)) is True
    assert cfg.toggle("preprocessing", (), default=False) is False
    assert cfg.validate_static() == []


def test_legacy_dms_setting(end_to_end_ini):
    cfg = LookFastConfig.from_ini(end_to_end_ini).with_overrides(values={"dms_convention": "legacy"})
    assert cfg.location("observer")[1] == pytest.approx(-105.490306, abs=1e-6)


def test_add_analysis_levels_extends_cam(end_to_end_ini):
    cfg = LookFastConfig.from_ini(end_to_end_ini).with_overrides(add_analysis_levels=["0.3"])
    assert [l.key for l in cfg.analysis_levels] == ["50", "30"]
    assert [l.key for l in cfg.cam_levels] == ["50", "40", "30"]
    # original config untouched (immutable)
    assert [l.key for l in LookFastConfig.from_ini(end_to_end_ini).cam_levels] == ["50", "40"]


def test_analysis_not_subset_is_error(end_to_end_ini):
    cfg = LookFastConfig.from_ini(end_to_end_ini).with_overrides(values={"analysis_fractions": "[0.5, 0.2]"})
    with pytest.raises(ConfigError, match="not in cam_intensity_fractions"):
        cfg.analysis_levels
    assert cfg.validate_static()


def test_overrides_parse_strings(end_to_end_ini):
    cfg = LookFastConfig.from_ini(end_to_end_ini).with_overrides(
        values={"camera_time_shift": "(0, 0, 5)", "primary_folder": r"C:\out\run"},
        stage_toggles={"coverage_maps": "False"},
        stage_tunables={"coverage_maps": {"batch_size": "2000"}},
    )
    assert cfg.camera_time_shift == timedelta(seconds=5)
    assert str(cfg.primary_folder).replace("\\", "/") == "C:/out/run"
    assert cfg.toggle("coverage_maps") is False
    assert cfg.tunable("coverage_maps", "batch_size", 1000) == 2000
    assert cfg.tunable("time_history", "batch_size", 500) == 500


def test_check_required_lists_all(end_to_end_ini):
    cfg = LookFastConfig.from_ini(end_to_end_ini)
    with pytest.raises(ConfigError) as e:
        cfg.check_required(["timezone", "nope_a", "nope_b"])
    assert "nope_a" in str(e.value) and "nope_b" in str(e.value) and "timezone" not in str(e.value)


def test_start_frame_zero_is_valid():
    cfg = LookFastConfig(values={"start_frame": 0})
    assert cfg.optional_int("start_frame") == 0
    assert cfg.optional_int("end_frame") is None


def test_ideal_time_accepts_list():
    # lookback_tools.custom_serializer (commit de1c688) writes tuples as JSON lists.
    cfg = LookFastConfig(values={"ideal_time_spot_cross_camera": [2025, 6, 5, 15, 18, 20], "timezone": "America/Denver"})
    assert cfg.ideal_spot_cross_time.hour == 15


def test_to_sections_roundtrip(tmp_path, end_to_end_ini):
    from contrib.app.LookFast.lookfast_pipeline.config.ini_loader import write_ini_sections

    cfg = LookFastConfig.from_ini(end_to_end_ini).with_overrides(add_analysis_levels=[0.4], stage_toggles={"maps": False})
    p = write_ini_sections(cfg.to_sections(), tmp_path / "snap.ini")
    again = LookFastConfig.from_ini(p)
    assert again.cam_levels == cfg.cam_levels and again.analysis_levels == cfg.analysis_levels
    assert again.stage_toggles == {"maps": False}
    assert Level.parse("40") in again.analysis_levels
