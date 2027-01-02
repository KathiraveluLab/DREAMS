import os
import json
from gridfs.errors import NoFile
from app.db import users_col, samples_col, results_col, fs



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")




IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
AUDIO_EXTS = {".mp3", ".wav"}



def store_file_gridfs(path, stored_id=None):
    """Store a file and return its id. Return stored_id if that is already the same file."""
    filename = os.path.basename(path)
    with open(path, "rb") as f:
        if stored_id is not None:
            try:
                stored = fs.get(stored_id)
                if (
                    stored.filename == filename
                    and stored.length == os.path.getsize(path)
                    and stored.read() == f.read()
                ):
                    return stored_id
            except NoFile:
                pass
            f.seek(0)
        return fs.put(f, filename=filename)

def read_text_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()



def migrate():
    if not os.path.isdir(DATA_DIR):
        print("❌ data/ directory not found")
        return

    for person in os.listdir(DATA_DIR):
        person_dir = os.path.join(DATA_DIR, person)
        if not os.path.isdir(person_dir):
            continue

        print(f"\n👤 Migrating person: {person}")

        users_col.update_one(
            {"person_id": person},
            {"$set": {"person_id": person}},
            upsert=True
        )

        for sample in os.listdir(person_dir):
            if not sample.startswith("sample"):
                continue

            sample_dir = os.path.join(person_dir, sample)
            if not os.path.isdir(sample_dir):
                continue

            print(f"  📦 Sample: {sample}")

            image_path = None
            audio_path = None
            transcript = None
            transcript_fallback = None
            description = ""

           
            for file in os.listdir(sample_dir):
                path = os.path.join(sample_dir, file)
                name, ext = os.path.splitext(file)
                ext = ext.lower()

                if ext in IMAGE_EXTS:
                    image_path = path

                elif ext in AUDIO_EXTS:
                    audio_path = path

                elif ext == ".txt":
                    if name.startswith("transcript"):
                        transcript = read_text_file(path)
                        print("    📄 Transcript loaded (transcript*)")

                    elif name.startswith("clip") and transcript_fallback is None:
                        transcript_fallback = read_text_file(path)

                    elif name.startswith("description"):
                        description = read_text_file(path)
                        print("    📝 Description loaded")

           
            if transcript is None and transcript_fallback is not None:
                transcript = transcript_fallback
                print("    📄 Transcript loaded (clip* fallback)")

            old = samples_col.find_one({"person_id": person, "sample_id": sample}) or {}
            image_id = None
            audio_id = None
            if image_path:
                image_id = store_file_gridfs(image_path, old.get("image_id"))
                print(f"    🖼 Image stored: {os.path.basename(image_path)}")
            if audio_path:
                audio_id = store_file_gridfs(audio_path, old.get("audio_id"))
                print(f"    🔊 Audio stored: {os.path.basename(audio_path)}")

            samples_col.update_one(
                {"person_id": person, "sample_id": sample},
                {
                    "$set": {
                        "person_id": person,
                        "sample_id": sample,
                        "image_id": image_id,
                        "audio_id": audio_id,
                        "transcript": transcript or "",
                        "description": description
                    }
                },
                upsert=True
            )

            # The sample points to the new files now, so the ones they replaced can go
            for old_id, new_id in ((old.get("image_id"), image_id), (old.get("audio_id"), audio_id)):
                if old_id is not None and new_id is not None and old_id != new_id:
                    fs.delete(old_id)

           
            analysis_dirs = [
                os.path.join(person_dir, "analysis-p01", sample),
                os.path.join(person_dir, f"analysis-{person}", sample)
            ]

            for a_dir in analysis_dirs:
                if not os.path.isdir(a_dir):
                    continue

                print(f"    Migrating analysis from {a_dir}")

                text_scores = {}
                image_scores = {}

                text_path = os.path.join(a_dir, "text_scores.json")
                image_path = os.path.join(a_dir, "image_scores.json")

                if os.path.isfile(text_path):
                    with open(text_path) as f:
                        text_scores = json.load(f)

                if os.path.isfile(image_path):
                    with open(image_path) as f:
                        image_scores = json.load(f)

                if text_scores or image_scores:
                    results_col.update_one(
                        {"person_id": person, "sample_id": sample},
                        {"$set": {
                            "text_scores": text_scores,
                            "image_scores": image_scores
                        }},
                        upsert=True
                    )

    print("\n✅ Migration completed successfully.")

    



if __name__ == "__main__":
    migrate()
