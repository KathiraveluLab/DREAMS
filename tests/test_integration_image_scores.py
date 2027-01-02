"""The dreams_integration results page shows image scores on the right scale."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parent.parent / "dreams_integration" / "app" / "templates" / "index.html"


def _normalize(scores):
    """Run the page's own normalizeImageScores function."""
    function = re.search(
        r"^    function normalizeImageScores\(.*?^    }$", PAGE.read_text(encoding="utf-8"), re.S | re.M
    ).group()
    script = f"{function}\nconsole.log(JSON.stringify(normalizeImageScores({json.dumps(scores)})));"
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
@pytest.mark.parametrize("scores", [
    # DeepFace's percentages add up to 100, and some are usually below 1
    {"happy": 95.0, "neutral": 4.1, "fear": 0.9, "disgust": 0.0},
    {"happy": 0.95, "neutral": 0.041, "fear": 0.009, "disgust": 0.0},
])
def test_all_scores_of_an_image_use_the_same_scale(scores):
    assert _normalize(scores) == pytest.approx(
        {"joy": 0.95, "neutral": 0.041, "fear": 0.009, "disgust": 0.0}
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_image_emotions_get_the_names_the_text_model_uses():
    deepface = {
        "angry": 10.0, "disgust": 2.0, "fear": 3.0, "happy": 50.0,
        "sad": 20.0, "surprise": 5.0, "neutral": 10.0,
    }
    assert _normalize(deepface) == pytest.approx({
        "anger": 0.1, "disgust": 0.02, "fear": 0.03, "joy": 0.5,
        "sadness": 0.2, "surprise": 0.05, "neutral": 0.1,
    })


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
def test_image_emotion_names_can_be_capitalized():
    assert _normalize({"Happy": 60.0, "Fear": 40.0}) == pytest.approx({"joy": 0.6, "fear": 0.4})
