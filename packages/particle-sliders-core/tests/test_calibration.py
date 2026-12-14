"""Searched serving alpha: schema, legacy path, runtime rule and metadata-only stamping."""
import json
import struct
import warnings
from importlib import import_module
from zipfile import ZipFile

import pytest

from particle_sliders import calibration as cal


def write_safetensors(path, metadata, payload=b"\x00\x00\x80?\x00\x00\x00@"):
    header = {"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, len(payload)]},
              "__metadata__": metadata}
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    return payload


@pytest.mark.parametrize("module", ["anima_v2_audio", "joint2_audio"])
def test_calibrated_audio_header_can_start_with_zip_prefix(tmp_path, module):
    audio = import_module(f"particle_sliders.{module}")
    record = dict(format=audio.FORMAT, pg_version=audio.profile.PG_VERSION,
                  formulation=audio.profile.geometry(), **cal.calibrate(2.5, method="test"))
    path = tmp_path / "slider.safetensors"
    payload = write_safetensors(path, {"audio_slider": json.dumps(record)})
    # A valid 19,280 byte safetensors header has the little-endian length b'PK' + six zeros.
    header = path.read_bytes()[8:-len(payload)].ljust(19280, b" ")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    assert path.read_bytes()[:2] == b"PK"
    loaded = audio.read_record(path)
    assert loaded == record
    assert cal.read_calibration(loaded).dose(.5) == 1.25

    archive = tmp_path / "packet.pt"
    with ZipFile(archive, "w") as z:
        z.writestr("payload", b"checkpoint")
    assert audio.read_record(archive) is None


def kvothe_fields():
    return cal.calibrate(3.03125, method="fit-sweep+ranking", gain=0.67625, intact=True,
                         confirmation="mixed", sweep=[[0.75, 0.17125], [1.0, 0.27125], [2.1875, 0.6425]])


def test_calibrated_record_serves_relative_strength():
    record = dict(geometry={"alpha": 8, "rank": 16}, **kvothe_fields())
    found = cal.read_calibration(record)
    assert found.calibrated and found.alpha == 3.03125 and found.confirmation == "mixed"
    assert found.dose(1.0) == 3.03125
    assert found.dose(0.5) == 1.515625
    assert record["geometry"]["alpha"] == 8


def test_failed_confirmation_is_still_recorded():
    fields = cal.calibrate(2.5, method="fit-sweep+ranking", gain=0.4, intact=True, confirmation="failed")
    assert cal.read_calibration(fields).alpha == 2.5


def test_unsearched_fit_records_alpha_one_explicitly():
    fields = cal.uncalibrated()
    assert fields == {"alpha": 1.0, "alpha_detail": {
        "format": cal.FORMAT, "method": "none", "gain": None, "intact": None,
        "confirmation": "not-run", "sweep": []}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cal.read_calibration(fields).calibrated
    with pytest.raises(ValueError, match="alpha 1.0"):
        cal.calibrate(2.0, method="none")


@pytest.mark.parametrize("record", [{}, {"alpha": 3.03125, "schedule": "constant"}])
def test_legacy_records_load_raw_and_warn_loudly(record, caplog):
    # A bare top-level alpha predates the field: runtimes already multiplied it by hand.
    with pytest.warns(cal.UncalibratedWarning, match="UNCALIBRATED"):
        found = cal.read_calibration(record, source="old.safetensors")
    assert not found.calibrated and found.alpha == 1.0
    assert [found.dose(s) for s in (0.0, 1.0, 2.5, -1.0)] == [0.0, 1.0, 2.5, -1.0]
    assert "old.safetensors" in caplog.text


def test_internal_raw_loads_can_skip_the_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cal.read_calibration({}, warn=False).alpha == 1.0


@pytest.mark.parametrize("change", [
    {"alpha": 0.0}, {"alpha": float("nan")}, {"alpha": True},
    {"alpha_detail": {"method": "x"}},
])
def test_invalid_calibration_is_refused(change):
    record = dict(kvothe_fields(), **change)
    with pytest.raises(ValueError):
        cal.read_calibration(record)


def test_detail_field_validation():
    fields = kvothe_fields()
    for key, bad in (("confirmation", "maybe"), ("sweep", [[1.0]]), ("intact", "yes"), ("method", "")):
        broken = {"alpha": fields["alpha"], "alpha_detail": dict(fields["alpha_detail"], **{key: bad})}
        with pytest.raises(ValueError):
            cal.validate(broken)


def test_confirmation_status():
    assert cal.confirmation_status([]) == "not-run"
    assert cal.confirmation_status([True, True]) == "passed"
    assert cal.confirmation_status([True, False, True, False]) == "mixed"
    assert cal.confirmation_status([False]) == "failed"


def test_stamp_changes_metadata_only(tmp_path):
    source = tmp_path / "slider.safetensors"
    legacy = {"text_vibe": json.dumps({"alpha": 3.03125, "geometry": {"alpha": 8}})}
    payload = write_safetensors(source, legacy)
    with pytest.warns(cal.UncalibratedWarning):
        assert not cal.load_calibration(source).calibrated
    out = cal.stamp(source, tmp_path / "calibrated.safetensors", kvothe_fields())
    assert out.read_bytes().endswith(payload)
    assert source.read_bytes().endswith(payload)
    key, record = cal.read_record(out)
    assert key == "text_vibe" and record["geometry"] == {"alpha": 8}
    found = cal.load_calibration(out)
    assert found.calibrated and found.dose(1.0) == 3.03125
    header = cal.read_header(out)
    assert header["w"] == cal.read_header(source)["w"]
    with pytest.raises(FileExistsError):
        cal.stamp(source, out, kvothe_fields())


def test_bare_adapter_without_the_record_is_uncalibrated(tmp_path):
    source = tmp_path / "adapter.safetensors"
    write_safetensors(source, {"format": "qualified"})
    with pytest.warns(cal.UncalibratedWarning):
        found = cal.load_calibration(source, "text_vibe")
    assert not found.calibrated and found.dose(2.0) == 2.0


def test_stamp_refuses_ambiguous_metadata(tmp_path):
    source = tmp_path / "two.safetensors"
    write_safetensors(source, {"text_vibe": "{}", "anima": "{}"})
    with pytest.raises(ValueError, match="exactly one"):
        cal.stamp(source, tmp_path / "out.safetensors", kvothe_fields())
    cal.stamp(source, tmp_path / "out.safetensors", kvothe_fields(), key="anima")
    assert cal.read_record(tmp_path / "out.safetensors", "anima")[1]["alpha"] == 3.03125


def kvothe_shaped_fit(root, confirmation):
    """Same record shapes as Studio job 3debd70e's fit directory, synthetic values."""
    root.mkdir()
    ranking = {"alpha": 3.03125, "schedule": "constant", "gain": 0.67625, "intact": True, "pairs": []}
    report = {"alpha": 3.03125, "schedule": "constant", "ranking": ranking}
    if confirmation is not None:
        report["confirmation"] = confirmation
    (root / "result.json").write_text(json.dumps(report))
    sweep = [(0.75, 0.17125), (0.875, 0.2), (1.0, 0.27125), (1.0625, 0.29), (1.25, 0.35),
             (1.34375, 0.4), (1.625, 0.5), (2.1875, 0.6425), (3.03125, 0.67625)]
    rows = [{"alpha": a, "schedule": "constant", "gain": g, "intact": True} for a, g in sweep]
    rows.append({"alpha": 1.0, "schedule": "late", "gain": 0.9, "intact": True})
    (root / "strengths.json").write_text(json.dumps(rows))
    return root


def test_backfill_from_text_fit_records(tmp_path):
    fit = kvothe_shaped_fit(tmp_path / "fit", {"pairs": [{"intact": True}, {"intact": False},
                                                         {"intact": True}, {"intact": False}]})
    fields = cal.text_fit_calibration(fit)
    detail = fields["alpha_detail"]
    assert fields["alpha"] == 3.03125
    assert (detail["gain"], detail["intact"], detail["confirmation"]) == (0.67625, True, "mixed")
    assert detail["sweep"][0] == [0.75, 0.17125] and [1.0, 0.9] not in detail["sweep"]
    assert cal.text_fit_calibration(kvothe_shaped_fit(tmp_path / "plain", None))["alpha_detail"][
        "confirmation"] == "not-run"


def test_backfill_cli(tmp_path, capsys):
    fit = kvothe_shaped_fit(tmp_path / "fit", None)
    source = tmp_path / "slider.safetensors"
    write_safetensors(source, {"text_vibe": json.dumps({"alpha": 3.03125})})
    out = tmp_path / "slider.calibrated.safetensors"
    assert cal.main(["stamp", str(source), str(out), "--from-text-fit", str(fit),
                     "--confirmation", "mixed"]) == 0
    assert cal.load_calibration(out).confirmation == "mixed"
    assert cal.main(["inspect", str(out)]) == 0
    assert '"calibrated": true' in capsys.readouterr().out
