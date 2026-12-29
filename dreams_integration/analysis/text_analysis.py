from transformers import pipeline
import json
import os
import argparse

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Run text emotion analysis")
parser.add_argument("--transcript", type=str, help="Path to transcript file", required=False)
parser.add_argument("--description", type=str, help="Path to description file", required=False)
parser.add_argument("--output", type=str, help="Directory to save output JSON", required=True)
args = parser.parse_args()

# Load emotion analysis model
classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

# The model reads 512 tokens at most, which is about 380 English words
MAX_TOKENS = 512
WORDS_PER_PART = 300


def score_text(text):
    """Score the whole text. A long one is scored in parts, averaged by their length."""
    words = text.split()
    if len(words) <= WORDS_PER_PART:
        return classifier(text, truncation=True, max_length=MAX_TOKENS)[0]

    totals = {}
    for start in range(0, len(words), WORDS_PER_PART):
        part = words[start:start + WORDS_PER_PART]
        for item in classifier(" ".join(part), truncation=True, max_length=MAX_TOKENS)[0]:
            share = item["score"] * len(part) / len(words)
            totals[item["label"]] = totals.get(item["label"], 0) + share
    scores = [{"label": label, "score": score} for label, score in totals.items()]
    return sorted(scores, key=lambda item: item["score"], reverse=True)


# Files to analyse (only those that exist)
files_to_analyze = []
if args.transcript and os.path.exists(args.transcript):
    files_to_analyze.append(args.transcript)
if args.description and os.path.exists(args.description):
    files_to_analyze.append(args.description)

output = {}

for file_path in files_to_analyze:
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    output[os.path.basename(file_path)] = score_text(text)  # keep filename as key

# Ensure output dir exists
os.makedirs(os.path.dirname(args.output), exist_ok=True)

# Save result
with open(args.output, 'w', encoding='utf-8') as f:
    json.dump(output, f, indent=2)

print(f"Text analysis done. Results saved to {args.output}")