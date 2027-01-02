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
        {"happy": 0.95, "neutral": 0.041, "fear": 0.009, "disgust": 0.0}
    )
