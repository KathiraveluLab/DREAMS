"""The emotion model script runs in its own process, so its errors must reach stderr."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "ml" / "keras_inference.py"


def test_failed_inference_reports_the_reason_on_stderr(tmp_path):
    not_an_image = tmp_path / "photo.jpg"
    not_an_image.write_text("not an image")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(not_an_image)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert json.loads(result.stdout) == {"error": "Inference failed"}
    assert "Traceback" in result.stderr
