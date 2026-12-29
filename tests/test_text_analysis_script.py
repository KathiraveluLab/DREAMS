"""dreams_integration/analysis/text_analysis.py scores the whole transcript."""

import json
import runpy
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "dreams_integration" / "analysis" / "text_analysis.py"


def _run(monkeypatch, tmp_path, transcript):
    """Run the script with a model that is sad only when it reads the word "lost"."""
    seen = []

    def classify(text, **options):
        # The real model fails on text over 512 tokens, unless it is told to cut it
        if len(text.split()) > 510 and not options.get("truncation"):
            raise RuntimeError("index out of bounds")
        seen.append(text)
        sadness = 0.9 if "lost" in text else 0.1
        scores = [{"label": "sadness", "score": sadness}, {"label": "joy", "score": 1 - sadness}]
        return [sorted(scores, key=lambda s: s["score"], reverse=True)]

    transformers = types.ModuleType("transformers")
    transformers.pipeline = lambda *args, **kwargs: classify
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    source, output = tmp_path / "transcript.txt", tmp_path / "out" / "text_scores.json"
    source.write_text(transcript, encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--transcript", str(source), "--output", str(output)]
    )
    runpy.run_path(str(SCRIPT), run_name="__main__")
    scores = json.loads(output.read_text(encoding="utf-8"))["transcript.txt"]
    return seen, scores


def test_long_transcript_is_scored_to_the_end(monkeypatch, tmp_path):
    seen, scores = _run(monkeypatch, tmp_path, "happy " * 600 + "lost " * 200)

    assert " ".join(seen).split() == ["happy"] * 600 + ["lost"] * 200
    # 600 words at 0.1 and 200 words at 0.9
    assert [s["label"] for s in scores] == ["joy", "sadness"]
    assert scores[1]["score"] == pytest.approx(0.3)
    assert sum(s["score"] for s in scores) == pytest.approx(1)


def test_short_transcript_is_scored_in_one_go(monkeypatch, tmp_path):
    seen, scores = _run(monkeypatch, tmp_path, "We lost the game.\nIt rained.")

    assert seen == ["We lost the game.\nIt rained."]
    assert scores == [{"label": "sadness", "score": 0.9}, {"label": "joy", "score": pytest.approx(0.1)}]


def test_empty_transcript_still_has_scores(monkeypatch, tmp_path):
    seen, scores = _run(monkeypatch, tmp_path, "")

    assert seen == [""]
    assert len(scores) == 2
