"""
Tests for model/download_model.py — the deploy-time fetch of the trained
model artifacts, which aren't committed to the repo (see the module's own
docstring). Every test runs against a throwaway tmp_path, never the real
backend/model/ directory, and never makes a real network call.
"""
from __future__ import annotations

import urllib.error

import pytest

from model.download_model import ARTIFACTS, download_if_missing


REQUIRED_ARTIFACTS = [name for name, cfg in ARTIFACTS.items() if cfg["required"]]
OPTIONAL_ARTIFACTS = [name for name, cfg in ARTIFACTS.items() if not cfg["required"]]


def _clear_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for cfg in ARTIFACTS.values():
        monkeypatch.delenv(cfg["url_env"], raising=False)


def test_required_artifacts_are_exactly_the_three_files_predictor_needs():
    # HandFlowInference.__init__ opens handflow_asl.pth, scaler.pkl, and
    # label_encoder.pkl directly with no fallback; calibration.json alone
    # has a documented graceful fallback in inference.py. If this drifts
    # from that reality, download_model.py would either hard-fail a build
    # over an artifact the app doesn't actually need, or let a real deploy
    # through without one it does.
    assert set(REQUIRED_ARTIFACTS) == {"handflow_asl.pth", "scaler.pkl", "label_encoder.pkl"}
    assert OPTIONAL_ARTIFACTS == ["calibration.json"]


def test_skips_download_when_files_already_present(tmp_path, monkeypatch):
    _clear_model_env(monkeypatch)
    for filename in ARTIFACTS:
        (tmp_path / filename).write_bytes(b"already here")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("should not attempt a download when the file already exists")

    monkeypatch.setattr("urllib.request.urlretrieve", fail_if_called)

    download_if_missing(tmp_path)  # must not raise / must not call urlretrieve

    for filename in ARTIFACTS:
        assert (tmp_path / filename).read_bytes() == b"already here"


def test_exits_nonzero_when_a_required_artifact_is_missing_with_no_url(tmp_path, monkeypatch):
    _clear_model_env(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        download_if_missing(tmp_path)

    assert excinfo.value.code == 1


def test_missing_optional_artifact_with_no_url_does_not_exit(tmp_path, monkeypatch):
    _clear_model_env(monkeypatch)
    for filename in REQUIRED_ARTIFACTS:
        (tmp_path / filename).write_bytes(b"present")
    # calibration.json intentionally left absent, no MODEL_CALIBRATION_URL set.

    download_if_missing(tmp_path)  # must not raise SystemExit

    assert not (tmp_path / "calibration.json").exists()


def test_downloads_missing_required_artifact_when_url_is_configured(tmp_path, monkeypatch):
    _clear_model_env(monkeypatch)
    for filename in REQUIRED_ARTIFACTS[1:]:
        (tmp_path / filename).write_bytes(b"present")
    monkeypatch.setenv("MODEL_PTH_URL", "https://example.com/handflow_asl.pth")

    downloaded = {}

    def fake_urlretrieve(url, path):
        downloaded["url"] = url
        downloaded["path"] = path
        path.write_bytes(b"downloaded weights")

    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    download_if_missing(tmp_path)  # must not raise

    assert downloaded["url"] == "https://example.com/handflow_asl.pth"
    assert (tmp_path / "handflow_asl.pth").read_bytes() == b"downloaded weights"


def test_never_overwrites_an_existing_file_even_if_a_url_is_configured(tmp_path, monkeypatch):
    _clear_model_env(monkeypatch)
    for filename in ARTIFACTS:
        (tmp_path / filename).write_bytes(b"local artifact, do not touch")
    monkeypatch.setenv("MODEL_PTH_URL", "https://example.com/handflow_asl.pth")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("must not download when a local file already exists")

    monkeypatch.setattr("urllib.request.urlretrieve", fail_if_called)

    download_if_missing(tmp_path)

    assert (tmp_path / "handflow_asl.pth").read_bytes() == b"local artifact, do not touch"


def test_a_failed_download_of_a_required_artifact_exits_nonzero_not_a_raw_traceback(
    tmp_path, monkeypatch
):
    _clear_model_env(monkeypatch)
    for filename in REQUIRED_ARTIFACTS[1:]:
        (tmp_path / filename).write_bytes(b"present")
    monkeypatch.setenv("MODEL_PTH_URL", "https://example.com/handflow_asl.pth")

    def fake_urlretrieve(url, path):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    with pytest.raises(SystemExit) as excinfo:
        download_if_missing(tmp_path)

    assert excinfo.value.code == 1
    # A partial/failed download must not leave a file behind that looks
    # "present" (and gets silently skipped) on the next run.
    assert not (tmp_path / "handflow_asl.pth").exists()


def test_a_failed_download_of_the_optional_artifact_does_not_exit(tmp_path, monkeypatch):
    _clear_model_env(monkeypatch)
    for filename in REQUIRED_ARTIFACTS:
        (tmp_path / filename).write_bytes(b"present")
    monkeypatch.setenv("MODEL_CALIBRATION_URL", "https://example.com/calibration.json")

    def fake_urlretrieve(url, path):
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    download_if_missing(tmp_path)  # must not raise SystemExit

    assert not (tmp_path / "calibration.json").exists()
