import os
import json
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

try:
    from src.database import get_connection
except ImportError:
    from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "gemini-3.5-flash-lite"


def get_existing_skills(cursor) -> dict[str, int]:
    """Fetch all current skills from Supabase to help the LLM normalize names."""
    cursor.execute("SELECT id, slug FROM skills")
    return {row["slug"]: row["id"] for row in cursor.fetchall()}


def get_existing_positions(cursor) -> dict[str, int]:
    """Fetch all current positions from Supabase."""
    cursor.execute("SELECT id, slug FROM positions")
    return {row["slug"]: row["id"] for row in cursor.fetchall()}


def ingest_postings_batch(raw_postings: list[dict]):
    """
    Process raw postings in batches of 10 using Gemini with raw JSON parsing.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    conn = get_connection()

    try:
        with conn.cursor() as cur:
            existing_skills = get_existing_skills(cur)
            existing_positions = get_existing_positions(cur)

            known_skills_str = ", ".join(existing_skills.keys()) if existing_skills else "none yet"

            batch_size = 10
            for i in range(0, len(raw_postings), batch_size):
                batch = raw_postings[i:i + batch_size]
                print(f"Processing batch {i//batch_size + 1} ({len(batch)} postings)...")

                batch_payload = json.dumps([
                    {"id": p["id"], "title": p["title"], "text": p["text"]}
                    for p in batch
                ], indent=2)

                prompt = f"""
You are a data engineering pipeline. Process this batch of job internship postings. Return a valid JSON object matching the exact structure requested below.

KNOWN SKILL SLUGS: [{known_skills_str}]

Return a JSON object with a single key "postings" containing an array of objects. Each object must have:
- "original_id": string (matching input posting id)
- "position_slug": string (e.g. 'tech_pm', 'swe', 'data_analyst')
- "position_display_name": string (e.g. 'Product Manager (Tech)')
- "extracted_skills": array of objects, where each object has:
    - "slug": string (lowercase alphanumeric/underscores, e.g. 'python')
    - "name": string (e.g. 'Python')
    - "category": string ('tool' or 'practice')
    - "effort_hours": integer (e.g. 5 to 30)

RAW POSTINGS BATCH:
{batch_payload}
"""

                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )

                # Parse raw JSON response directly
                parsed = json.loads(response.text)
                raw_lookup = {p["id"]: p for p in batch}

                for item in parsed.get("postings", []):
                    raw = raw_lookup.get(item["original_id"])
                    if not raw:
                        continue

                    # 1. Upsert Position
                    pos_slug = item["position_slug"].lower().strip()
                    if pos_slug not in existing_positions:
                        cur.execute(
                            "INSERT INTO positions (slug, display_name) VALUES (%s, %s) RETURNING id",
                            (pos_slug, item["position_display_name"])
                        )
                        existing_positions[pos_slug] = cur.fetchone()["id"]
                    pos_id = existing_positions[pos_slug]

                    # 2. Insert Posting
                    cur.execute(
                        "INSERT INTO postings (position_id, company, title, text) VALUES (%s, %s, %s, %s) RETURNING id",
                        (pos_id, raw.get("company", "Unknown"), raw["title"], raw["text"])
                    )
                    posting_id = cur.fetchone()["id"]

                    # 3. Upsert Skills & Bridge Link
                    for skill in item.get("extracted_skills", []):
                        skill_slug = skill["slug"].lower().strip()
                        if skill_slug not in existing_skills:
                            cur.execute(
                                "INSERT INTO skills (slug, display_name, category, effort_hours) VALUES (%s, %s, %s, %s) RETURNING id",
                                (skill_slug, skill.get("name", skill_slug), skill.get("category", "tool"), skill.get("effort_hours", 10))
                            )
                            existing_skills[skill_slug] = cur.fetchone()["id"]
                        
                        skill_id = existing_skills[skill_slug]

                        cur.execute(
                            "INSERT INTO posting_skills (posting_id, skill_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                            (posting_id, skill_id)
                        )

            conn.commit()
            print("Ingestion batch successfully completed and committed to Supabase!")

    finally:
        conn.close()


if __name__ == "__main__":
    postings_file = BASE_DIR / "data" / "postings.json"
    if postings_file.exists():
        with open(postings_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {len(data)} postings from postings.json. Starting dynamic ingestion...")
        ingest_postings_batch(data)
    else:
        print("postings.json not found.")