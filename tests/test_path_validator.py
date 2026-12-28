"""Tests for data_integrity.path_validator."""

import json
import sys

import pytest

from data_integrity import validator
from data_integrity.path_validator import validate_paths
from data_integrity.reporter import Severity


def _found(data, base_dir):
    return [(i.severity, i.location) for i in validate_paths(data, base_dir)]


@pytest.fixture
def photo(tmp_path):
    (tmp_path / "photo.jpg").touch()
    return "photo.jpg"


def test_single_path(photo, tmp_path):
    data = {"samples": [{"image": photo}, {"image": "missing.jpg"}]}

    assert _found(data, tmp_path) == [(Severity.ERROR, "samples[1].image")]


@pytest.mark.parametrize("field", ["media", "image", "audio_path"])
def test_missing_files_in_a_list_are_errors(field, photo, tmp_path):
    data = {"samples": [{field: [photo, "missing-1.jpg", "missing-2.mp4"]}]}

    assert _found(data, tmp_path) == [
        (Severity.ERROR, f"samples[0].{field}[1]"),
        (Severity.ERROR, f"samples[0].{field}[2]"),
    ]


def test_list_of_existing_files_has_no_issues(photo, tmp_path):
    assert _found({"media": [photo, photo]}, tmp_path) == []


def test_urls_and_empty_paths_in_a_list_are_treated_like_single_ones(tmp_path):
    data = {"media": ["https://example.org/a.jpg", ""]}

    assert _found(data, tmp_path) == [
        (Severity.INFO, "media[0]"),
        (Severity.WARNING, "media[1]"),
    ]


def test_list_mixing_paths_and_objects_reports_each_file_once(tmp_path):
    data = {"media": ["missing-1.jpg", {"file_path": "missing-2.jpg"}]}

    assert _found(data, tmp_path) == [
        (Severity.ERROR, "media[0]"),
        (Severity.ERROR, "media[1].file_path"),
    ]


def test_list_items_that_are_not_text_are_ignored(tmp_path):
    assert _found({"audio": [0.1, 0.2, None, True]}, tmp_path) == []


def test_text_lists_in_other_fields_are_not_paths(tmp_path):
    assert _found({"tags": ["beach", "family"]}, tmp_path) == []


def test_command_fails_when_a_listed_file_is_missing(tmp_path, monkeypatch, capsys):
    data_file = tmp_path / "data.json"
    data_file.write_text(json.dumps({"media": ["missing.jpg"]}), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["validator", "--input", str(data_file), "--base-dir", str(tmp_path)]
    )

    assert validator.main() == 1
    assert "Media file not found: missing.jpg" in capsys.readouterr().out
