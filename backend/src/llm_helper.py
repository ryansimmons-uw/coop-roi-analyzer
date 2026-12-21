import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GEMINI_MODEL = "gemini-3.5-flash-lite"
OPENAI_MODEL = "gpt-4o-mini"


def generate_structured(prompt: str, schema, temperature: float = 0.0, prefer_openai: bool = False):
    """
    Call Gemini and/or OpenAI and return a validated Pydantic `schema` instance.
    Automatically falls back to the secondary provider on 503/rate-limit failures.
    """
    providers = ("openai", "gemini") if prefer_openai else ("gemini", "openai")
    last_err = None

    for provider in providers:
        if provider == "gemini" and os.getenv("GEMINI_API_KEY"):
            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
            for attempt in range(1, 3):
                try:
                    res = client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema,
                            temperature=temperature,
                        ),
                    )
                    return schema.model_validate_json(res.text)
                except Exception as e:
                    last_err = e
                    print(f"[Warning] Gemini failed (attempt {attempt}/3): {e}")
                    if attempt < 3:
                        time.sleep(1.5)

        elif provider == "openai" and os.getenv("OPENAI_API_KEY"):
            try:
                oa = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
                completion = oa.beta.chat.completions.parse(
                    model=OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    response_format=schema,
                    temperature=temperature,
                )
                return completion.choices[0].message.parsed
            except Exception as e:
                last_err = e
                print(f"[Warning] OpenAI failed: {e}")

    raise last_err or RuntimeError("No LLM API keys configured (GEMINI_API_KEY / OPENAI_API_KEY).")