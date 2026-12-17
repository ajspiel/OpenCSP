"""INI parsing against the real example settings files shipped with LookFast."""


import pytest

from contrib.app.LookFast.lookfast_pipeline.config.ini_loader import (
    SettingsFileError,
    normalize_path,
    parse_value,
    read_ini,
    write_ini,
    write_ini_sections,
)

from .conftest import example_ini


@pytest.mark.parametrize(
    "text,expected",
    [("1", 1), ("0", 0), ("True", True), ("no", False), ("None", None), ("", None), ("1.2", 1.2),
     ("[0.5, 0.4]", [0.5, 0.4]), ("(34, 57, 44.56)", (34, 57, 44.56)), ('"sun"', "sun"),
     ("0.5, 0.4", [0.5, 0.4]), ("America/Denver", "America/Denver"), ('r"C:\\a\\b"', "C:\\a\\b")],
)
def test_parse_value(text, expected):
    assert parse_value(text) == expected
    assert type(parse_value(text)) is type(expected)


def test_normalize_path():
    assert normalize_path(r"\\snl\share\x.MOV") == "//snl/share/x.MOV"
    assert normalize_path(r"C:\Users\a\de430t.bsp") == "C:/Users/a/de430t.bsp"
    assert normalize_path("relative/path") == "relative/path"
    assert normalize_path(None) is None


def test_end_to_end_example(end_to_end_ini):
    v = read_ini(end_to_end_ini).values
    # Bug #12 regression: 1 and 0 must stay numbers, not booleans.
    assert v["ideal_spot_axis_ratio"] == 1 and type(v["ideal_spot_axis_ratio"]) is int
    assert v["ideal_spot_axis_orientation_angle"] == 0 and type(v["ideal_spot_axis_orientation_angle"]) is int
    assert v["sun_diameter_pad_multi"] == 1.2  # inline comment stripped
    assert v["cam_intensity_fractions"] == [0.5, 0.4]
    assert v["observer_long"] == (-106, 30, 34.90)
    assert v["reference_pixel"] == (500, 900)
    assert v["start_frame"] == 14800
    assert v["extracted_video_frames"] is True
    assert v["primary_folder"].startswith("//snl/")
    assert "\\" not in v["og_video_path"]


@pytest.mark.parametrize("name", ["end_to_end", "solar_dynamics", "template"])
def test_all_examples_parse(name):
    v = read_ini(example_ini(name)).values
    assert "cam_intensity_fractions" in v and "analysis_fractions" in v


def test_template_empty_path_becomes_none():
    v = read_ini(example_ini("template")).values
    assert v["opencsp_plotting_settings"] is None  # r"" in the template


def test_sectioned_example(sectioned_ini):
    loaded = read_ini(sectioned_ini)
    assert loaded.values["primary_folder"] == "C:/LookFast/runs/2025_06_05_cam2"
    assert loaded.values["dms_convention"] == "signed"
    assert loaded.stage_toggles["preprocessing"] is False
    assert loaded.stage_tunables["coverage_maps"] == {"batch_size": 1000, "max_workers": 4}
    assert loaded.duplicates == []


def test_write_read_roundtrip(tmp_path, end_to_end_ini):
    original = read_ini(end_to_end_ini).values
    out = write_ini(original, tmp_path / "rt.ini", header="roundtrip\nsecond line")
    assert read_ini(out).values == original


def test_sections_roundtrip(tmp_path):
    out = write_ini_sections(
        {"settings": {"a": (1, 2), "p": "C:/x y/z.ini"}, "stages": {"maps": False}, "stage.maps": {"batch_size": 3}},
        tmp_path / "s.ini",
    )
    loaded = read_ini(out)
    assert loaded.values == {"a": (1, 2), "p": "C:/x y/z.ini"}
    assert loaded.stage_toggles == {"maps": False}
    assert loaded.stage_tunables == {"maps": {"batch_size": 3}}


def test_missing_file(tmp_path):
    with pytest.raises(SettingsFileError):
        read_ini(tmp_path / "nope.ini")
