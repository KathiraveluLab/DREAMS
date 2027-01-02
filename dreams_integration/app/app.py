import cmd
import os
import json
import glob
import subprocess
import sys
from flask import Flask, render_template, request, redirect, url_for, flash, Response

from gridfs.errors import NoFile
from db import users_col, samples_col, results_col, fs

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "dev"


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
ANALYSIS_SCRIPTS_DIR = os.path.join(BASE_DIR, "analysis")



def list_persons():
    return sorted(u["person_id"] for u in users_col.find())

def list_samples(person):
    return sorted(
        s["sample_id"]
        for s in samples_col.find({"person_id": person})
    )

def get_sample(person, sample):
    return samples_col.find_one(
        {"person_id": person, "sample_id": sample}
    )

def read_text(text):
    return text or ""

def read_scores(person, sample, key):
    r = results_col.find_one(
        {"person_id": person, "sample_id": sample}
    )
    return r.get(key, {}) if r else {}


@app.route("/media/image/<person>/<sample>")
def serve_image(person, sample):
    s = get_sample(person, sample)
    if not s or "image_id" not in s:
        return "", 404

    file = fs.get(s["image_id"])
    return Response(file.read(), mimetype="image/png")



@app.route("/", methods=["GET", "POST"])
def index():
    persons = list_persons()
    if not persons:
        return "No persons found in MongoDB.", 200
    

    person = request.values.get("person", persons[0])
    samples = list_samples(person)
    if not samples:
        return f"No samples found for {person}.", 200

    sample = request.values.get("sample", samples[0])
    s = get_sample(person, sample)

    context = {
        "persons": persons,
        "samples": samples,
        "selected_person": person,
        "selected_sample": sample,
        "img_url": url_for("serve_image", person=person, sample=sample)
                   if s and "image_id" in s else None,
        "transcript_text": read_text(s.get("transcript") if s else ""),
        "description_text": read_text(s.get("description") if s else ""),
        "text_scores": read_scores(person, sample, "text_scores"),
        "image_scores": read_scores(person, sample, "image_scores"),
    }

    return render_template("index.html", **context)



IMAGE_PATTERNS = ["*.png", "*.jpg", "*.jpeg", "*.gif", "*.bmp", "*.webp"]
TRANSCRIPT_PATTERNS = ["transcript*.txt", "clip-*.txt"]
DESCRIPTION_PATTERNS = ["description*.txt"]


def find_first_file(directory, patterns):
    for pattern in patterns:
        matches = glob.glob(os.path.join(directory, pattern))
        if matches:
            return matches[0]
    return None


def write_missing_files(sample_doc, sample_dir):
    """Write the parts of a stored sample that have no file in sample_dir yet.

    The analysis scripts read files, but a sample can be in the database without its
    files being on this machine. Files that are already there are left alone.
    """
    for field, patterns in (
        ("transcript", TRANSCRIPT_PATTERNS),
        ("description", DESCRIPTION_PATTERNS),
    ):
        text = sample_doc.get(field) or ""
        if text.strip() and not find_first_file(sample_dir, patterns):
            with open(os.path.join(sample_dir, f"{field}.txt"), "w", encoding="utf-8") as f:
                f.write(text)

    image_id = sample_doc.get("image_id")
    if image_id and not find_first_file(sample_dir, IMAGE_PATTERNS):
        try:
            stored = fs.get(image_id)
        except NoFile:
            app.logger.warning("Image %s is missing from GridFS", image_id)
            return
        ext = os.path.splitext(stored.filename or "")[1].lower()
        if f"*{ext}" not in IMAGE_PATTERNS:
            ext = ".png"
        with open(os.path.join(sample_dir, f"image{ext}"), "wb") as f:
            f.write(stored.read())


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Analysis scripts located in ./analysis/ with the selected person/sample.
    text_analysis.py:
        python analysis/text_analysis.py --transcript <path> --description <path> --output <json>
        (As text_scores.json)
    image_analysis.py:
        python analysis/image_analysis.py --image <path> --output <json>
    
    Analysis scripts REQUIRE filesystem paths.
    We keep data/ as a staging area, and write stored samples there when needed.
    """
    person = request.form["person"]
    sample = request.form["sample"]

    # person and sample become folder names below, so only accept known ones
    sample_doc = get_sample(person, sample)
    if sample_doc is None:
        flash("Sample not found.", "error")
        return redirect(url_for("index"))

    sample_dir = os.path.join(DATA_DIR, person, sample)
    person_dir = os.path.join(DATA_DIR, person)
    os.makedirs(sample_dir, exist_ok=True)

    
    write_missing_files(sample_doc, sample_dir)
    img_path = find_first_file(sample_dir, IMAGE_PATTERNS)
    transcript_path = find_first_file(sample_dir, TRANSCRIPT_PATTERNS)
    description_path = find_first_file(sample_dir, DESCRIPTION_PATTERNS)

    failed = False

    out_dir = os.path.join(sample_dir, "analysis")
    os.makedirs(out_dir, exist_ok=True)

    # Text analysis
    text_out = os.path.join(out_dir, "text_scores.json")
    if not os.path.exists(text_out) and (transcript_path or description_path):
        cmd = [
            sys.executable,
            os.path.join(ANALYSIS_SCRIPTS_DIR, "text_analysis.py"),
            "--output", text_out
        ]
        if transcript_path:
            cmd += ["--transcript", transcript_path]
        if description_path:
            cmd += ["--description", description_path]

        try:
            subprocess.run(cmd, check=True)

    
            legacy_candidate = os.path.join(
                person_dir, "analysis-p01", sample, "text_scores.json"
            )
            if not os.path.exists(text_out) and os.path.exists(legacy_candidate):
                os.makedirs(os.path.dirname(text_out), exist_ok=True)
                os.replace(legacy_candidate, text_out)

        except subprocess.CalledProcessError:
            app.logger.exception("Text analysis failed for person=%s sample=%s", person, sample)
            flash("Text analysis failed.", "error")
            failed = True



    # Image analysis
    img_out = os.path.join(out_dir, "image_scores.json")
    if img_path and not os.path.exists(img_out):
        cmd_img = [
        sys.executable,
        os.path.join(ANALYSIS_SCRIPTS_DIR, "image_analysis.py"),
        "--image", img_path,
        "--output", img_out
        ]

        try:
            subprocess.run(cmd_img, check=True)

        # Fallback if script ignored --output (legacy behavior)
            legacy_candidate_img = os.path.join(
            person_dir, "analysis-p01", sample, "image_scores.json"
            )
            if not os.path.exists(img_out) and os.path.exists(legacy_candidate_img):
                os.makedirs(os.path.dirname(img_out), exist_ok=True)
                os.replace(legacy_candidate_img, img_out)

        except subprocess.CalledProcessError:
            app.logger.exception("Image analysis failed for person=%s sample=%s", person, sample)
            flash("Image analysis failed.", "error")
            failed = True

    results = {}
    if os.path.exists(text_out):
        with open(text_out) as f:
            results["text_scores"] = json.load(f)

    if os.path.exists(img_out):
        with open(img_out) as f:
            results["image_scores"] = json.load(f)

    if results:
        results_col.update_one(
            {"person_id": person, "sample_id": sample},
            {"$set": results},
            upsert=True
        )

    if not failed:
        if results:
            flash("Analysis complete.", "success")
        else:
            flash("Nothing to analyze: this sample has no text or image.", "error")
    return redirect(url_for("index", person=person, sample=sample))



if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
    app.run(debug=debug_mode)
