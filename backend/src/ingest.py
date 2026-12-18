import os
import json
import time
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
    """Fetch all current skill slugs and IDs from Supabase."""
    cursor.execute("SELECT id, slug FROM skills")
    return {row["slug"]: row["id"] for row in cursor.fetchall()}


def get_existing_positions(cursor) -> dict[str, int]:
    """Fetch all current position slugs and IDs from Supabase."""
    cursor.execute("SELECT id, slug FROM positions")
    return {row["slug"]: row["id"] for row in cursor.fetchall()}


def snap_effort_bucket(raw_hours: int) -> int:
    """Snap noisy LLM hour guesses into 3 clean tiers: 6h, 15h, or 25h."""
    return min((6, 15, 25), key=lambda b: abs(b - int(raw_hours)))


def ingest_postings_batch(raw_postings: list[dict]):
    """
    Process raw postings in batches of 10 using Gemini, refreshing known
    positions and skills before every batch so names never fragment.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    conn = get_connection()

    try:
        with conn.cursor() as cur:
            existing_skills = get_existing_skills(cur)
            existing_positions = get_existing_positions(cur)

            batch_size = 10
            for i in range(0, len(raw_postings), batch_size):
                batch = raw_postings[i:i + batch_size]

                # Refresh known lists BEFORE every batch so later batches match Batch 1!
                known_positions_str = ", ".join(sorted(existing_positions.keys())) or "none yet"
                known_skills_str = ", ".join(sorted(existing_skills.keys())) or "none yet"

                print(f"Processing batch {i // batch_size + 1} ({len(batch)} postings)...")

                batch_payload = json.dumps([
                    {"id": p["id"], "title": p["title"], "text": p["text"]}
                    for p in batch
                ], indent=2)

                prompt = f"""
You are a data engineering pipeline. Process this batch of internship job postings and return valid JSON.

ALREADY KNOWN POSITION SLUGS (reuse these if the posting fits): [{known_positions_str}]
ALREADY KNOWN SKILL SLUGS (reuse these whenever a skill matches): [{known_skills_str}]

Return a JSON object with a single key "postings" containing an array of objects. Each object must have:
- "original_id": string (exact input posting id)
- "position_slug": broad career category slug in snake_case.
- "position_display_name": clean, broad career title without company, team, year, or 'Intern' modifiers.
- "extracted_skills": array of concrete, learnable tools AND concrete, demonstrable domain practices/methodologies explicitly requested in the posting.
    - Exclude vague personality traits and universal soft skills (e.g., communication, teamwork, leadership, fast-paced).
    - Reuse a slug from ALREADY KNOWN SKILL SLUGS whenever the underlying concept is the same, rather than creating a synonym.
    - "slug": concise lowercase snake_case representing the broad, standard skill concept.
    - "name": clean human-readable skill name.
    - "category": 'tool' (software, language, framework, equipment) or 'practice' (concrete methodology, analytical workflow, or technical discipline).
    - "effort_hours": integer chosen strictly from 6 (weekend-sized), 15 (1-2 week project), or 25 (deep multi-week build).

RAW POSTINGS BATCH:
{batch_payload}
"""

                max_retries = 3
                parsed = None
                for attempt in range(1, max_retries + 1):
                    try:
                        response = client.models.generate_content(
                            model=MODEL_NAME,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.1,
                            ),
                        )
                        parsed = json.loads(response.text)
                        break
                    except Exception as e:
                        if attempt == max_retries:
                            raise e
                        print(f"[Warning] Batch failed (attempt {attempt}/{max_retries}): {e}. Retrying...")
                        time.sleep(attempt * 1.5)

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
                            (pos_slug, item["position_display_name"].strip()),
                        )
                        existing_positions[pos_slug] = cur.fetchone()["id"]
                    pos_id = existing_positions[pos_slug]

                    # 2. Insert Posting
                    cur.execute(
                        "INSERT INTO postings (position_id, company, title, text) VALUES (%s, %s, %s, %s) RETURNING id",
                        (pos_id, raw.get("company", "Unknown"), raw["title"], raw["text"]),
                    )
                    posting_id = cur.fetchone()["id"]

                    # 3. Upsert Skills & Bridge Link
                    for skill in item.get("extracted_skills", []):
                        skill_slug = skill["slug"].lower().strip()
                        if skill_slug not in existing_skills:
                            effort = snap_effort_bucket(skill.get("effort_hours", 15))
                            cur.execute(
                                "INSERT INTO skills (slug, display_name, category, effort_hours) VALUES (%s, %s, %s, %s) RETURNING id",
                                (skill_slug, skill.get("name", skill_slug), skill.get("category", "tool"), effort),
                            )
                            existing_skills[skill_slug] = cur.fetchone()["id"]

                        skill_id = existing_skills[skill_slug]
                        cur.execute(
                            "INSERT INTO posting_skills (posting_id, skill_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                            (posting_id, skill_id),
                        )

            conn.commit()
            print("Ingestion completed and committed to Supabase!")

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