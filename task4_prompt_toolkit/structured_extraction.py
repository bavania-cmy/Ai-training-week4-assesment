import json
import os
import time
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

load_dotenv()

MODEL_ID = "gemini-3.5-flash-lite"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class ResumeSchema(BaseModel):
    name: str
    skills: List[str]
    years_experience: float

def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env")
    return genai.Client(api_key=api_key)

def run_resume_extraction(client):
    print("\n" + "=" * 75)
    print("PART 4A: STRUCTURED EXTRACTION (PLAIN vs. JSON MODE + PYDANTIC)")
    print("=" * 75)

    with open(os.path.join(BASE_DIR, "data", "resumes.json"), "r", encoding="utf-8") as f:
        resumes = json.load(f)

    plain_invalid = 0
    json_mode_invalid = 0

    for res in resumes:
        # 1. Without JSON Mode (Plain text prompt)
        plain_prompt = f"Extract name, skills, and years_experience from this resume:\n{res['text']}"
        resp_plain = client.models.generate_content(
            model=MODEL_ID,
            contents=plain_prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        time.sleep(4)
        try:
            ResumeSchema.model_validate_json(resp_plain.text.strip())
        except (ValidationError, ValueError):
            plain_invalid += 1

        # 2. With JSON Mode + Pydantic Schema
        resp_json = client.models.generate_content(
            model=MODEL_ID,
            contents=f"Extract candidate details:\n{res['text']}",
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ResumeSchema,
            ),
        )
        time.sleep(4)
        try:
            validated = ResumeSchema.model_validate_json(resp_json.text.strip())
            print(f"  [Resume {res['id']} Validated] {validated.model_dump()}")
        except (ValidationError, ValueError):
            json_mode_invalid += 1

    print(f"\nResult -> Plain: {plain_invalid}/5 invalid JSON | JSON mode: {json_mode_invalid}/5 invalid")

def run_bad_prompt_rewrites(client):
    print("\n" + "=" * 75)
    print("PART 4B: REWRITING 3 DELIBERATELY BAD PROMPTS")
    print("=" * 75)

    comparisons = [
        {
            "issue": "1. Vague & Unbounded Request",
            "bad": "Tell me about databases.",
            "good": "Compare PostgreSQL and MongoDB in 3 bullet points focusing on schema flexibility, ACID compliance, and ideal use cases.",
        },
        {
            "issue": "2. Missing Output Format & Delimiters",
            "bad": "Summarize this and get keywords: Python 3.12 improves error messages and adds faster comprehension inlining.",
            "good": "Analyze the text inside <text> tags and return ONLY JSON with keys 'summary' (1 sentence) and 'keywords' (list of 3 strings).\n<text>Python 3.12 improves error messages and adds faster comprehension inlining.</text>",
        },
        {
            "issue": "3. Hallucination-Prone Prompt (No Abstention Rule)",
            "bad": "What did CEO Jane Doe announce at the Global Cloud Expo 2026?",
            "good": "Based strictly on verified facts, what did CEO Jane Doe announce at Global Cloud Expo 2026? If unverified, reply 'INSUFFICIENT INFORMATION'.",
        },
    ]

    for item in comparisons:
        print(f"\n{item['issue']}")
        bad_out = client.models.generate_content(model=MODEL_ID, contents=item["bad"]).text.strip()
        time.sleep(4)
        good_out = client.models.generate_content(model=MODEL_ID, contents=item["good"]).text.strip()
        time.sleep(4)
        print(f"  BAD PROMPT  : {item['bad']}")
        print(f"  BAD OUTPUT  : {bad_out[:140]}...")
        print(f"  GOOD PROMPT : {item['good']}")
        print(f"  GOOD OUTPUT : {good_out}")

if __name__ == "__main__":
    client = get_client()
    run_resume_extraction(client)
    run_bad_prompt_rewrites(client)