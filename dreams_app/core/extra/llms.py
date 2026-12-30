import os
import json
import logging
from google import genai
from google.genai import types
from dotenv import load_dotenv
import re


load_dotenv()
logger = logging.getLogger(__name__)


def _extract_json_text(full_response: str) -> str:
    """Extract the JSON object text from a Gemini response."""
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', full_response, re.DOTALL)
    if match:
        return match.group(1).strip()

    stripped = full_response.strip()
    if stripped.startswith('{') and stripped.endswith('}'):
        return stripped

    start = stripped.find('{')
    end = stripped.rfind('}')
    if start != -1 and end > start:
        return stripped[start:end + 1]

    return stripped


def _validate_thematic_data(data):
    """Validate and normalize parsed Gemini thematic JSON before storing."""
    if not isinstance(data, dict):
        raise ValueError("Thematic analysis response must be a JSON object")

    validated = {}
    for key in ("positive", "negative"):
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Thematic analysis response missing '{key}' list")
        entries = []
        for item in data[key]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid theme entry in '{key}' list")
            theme = item.get("theme")
            meaning = item.get("meaning")
            if (
                not isinstance(theme, str)
                or not theme.strip()
                or not isinstance(meaning, str)
                or not meaning.strip()
            ):
                raise ValueError(
                    f"Each entry in '{key}' must have non-empty string 'theme' and 'meaning'"
                )
            entries.append({"theme": theme.strip(), "meaning": meaning.strip()})
        validated[key] = entries

    return validated


def generate(user_id, positive_keywords, negative_keywords, thematic_analysis_collection):
    if not positive_keywords and not negative_keywords:
        return {"positive": [], "negative": []}

    client = genai.Client(
        api_key=os.environ.get("GEMINI_API_KEY"),
    )

    input_prompt = f"""
You are a qualitative sociologist analyzing data from a recovery project in Alaska, USA. I have two clusters of keywords based on when a participant felt positive or negative emotions.

Positive Keywords: {positive_keywords}
Negative Keywords: {negative_keywords}

Your task:
- For each cluster, identify 2-3 overarching themes. For each theme, explain how the participant is likely experiencing it emotionally or personally.
- Keep the explanation warm and empathetic, as if you're describing their story gently to a support team.
- Return the output as **valid JSON** in this format:

{{
  "positive": [
    {{
      "theme": "Theme name",
      "meaning": "One sentence explanation"
    }},
    ...
  ],
  "negative": [
    {{
      "theme": "Theme name",
      "meaning": "One sentence explanation"
    }}
  ]
}}
"""

    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=input_prompt)],
        )
    ]

    generate_content_config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=-1),
        tools=[types.Tool(googleSearch=types.GoogleSearch())],
    )

    full_response = ""
    for chunk in client.models.generate_content_stream(
        model="gemini-2.5-flash",
        contents=contents,
        config=generate_content_config,
    ):
        full_response += chunk.text or ""

    cleaned_response = _extract_json_text(full_response)

    try:
        raw_data = json.loads(cleaned_response)
        data = _validate_thematic_data(raw_data)

        thematic_analysis_collection.update_one(
            {"user_id": str(user_id)},
            {"$set": {"data": data}},
            upsert=True
        )

        return data

    except json.JSONDecodeError:
        logger.exception("Invalid JSON returned by Gemini")
        raise ValueError("Invalid JSON from Gemini")
    except ValueError:
        logger.exception("Invalid thematic analysis structure returned by Gemini")
        raise
    except Exception:
        logger.exception("Unexpected error during thematic generation")
        raise RuntimeError("Unexpected error during thematic generation")
