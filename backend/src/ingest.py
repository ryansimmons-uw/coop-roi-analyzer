import hashlib
import json
import os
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


def make_posting_hash(company: str, title: str, text: str) -> str:
    """Create a normalized SHA-256 fingerprint for a job posting."""
    normalized = " ".join(f"{company} {title} {text}".lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def get_existing_skills(cursor) -> dict[str, int]:
    """Fetch all current skill slugs and IDs from Supabase."""
    cursor.execute("SELECT id, slug FROM skills")
    return {row["slug"]: row["id"] for row in cursor.fetchall()}


def get_existing_positions(cursor) -> dict[str, int]:
    """Fetch all current position slugs and IDs from Supabase."""
    cursor.execute("SELECT id, slug FROM positions")
    return {row["slug"]: row["id"] for row in cursor.fetchall()}


def load_and_backfill_posting_hashes(cursor) -> set[str]:
    """
    Return all existing posting hashes from Supabase.
    Automatically backfills hashes for any older rows that don't have one yet.
    """
    cursor.execute("SELECT id, company, title, text, posting_hash FROM postings")
    hashes = set()

    for row in cursor.fetchall():
        h = row["posting_hash"]
        if not h:
            h = make_posting_hash(row["company"], row["title"], row["text"])
            cursor.execute(
                "UPDATE postings SET posting_hash = %s WHERE id = %s",
                (h, row["id"]),
            )
        hashes.add(h)

    return hashes


def snap_effort_bucket(raw_hours: int) -> int:
    """Snap noisy LLM hour guesses into 3 clean tiers: 6h, 15h, or 25h."""
    return min((6, 15, 25), key=lambda b: abs(b - int(raw_hours)))


def ingest_postings_batch(raw_postings: list[dict]):
    """
    Deduplicate postings against Supabase and within the input file,
    then ingest only brand-new postings in batches of 10.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    conn = get_connection()

    try:
        with conn.cursor() as cur:
            existing_hashes = load_and_backfill_posting_hashes(cur)
            conn.commit()  # Save any backfilled hashes right away

            # Filter down to ONLY unseen postings before touching Gemini
            new_postings = []
            skipped = 0
            for idx, p in enumerate(raw_postings):
                company = p.get("company", "Unknown")
                h = make_posting_hash(company, p["title"], p["text"])

                if h in existing_hashes:
                    skipped += 1
                    continue

                existing_hashes.add(h)  # Also prevents duplicates within the same file
                p_copy = dict(p)
                p_copy["_hash"] = h
                p_copy["_temp_id"] = str(p.get("id", f"row_{idx}"))
                new_postings.append(p_copy)

            print(f"Skipped {skipped} duplicate postings. Ingesting {len(new_postings)} new postings...")
            if not new_postings:
                print("Nothing new to ingest.")
                return

            existing_skills = get_existing_skills(cur)
            existing_positions = get_existing_positions(cur)

            batch_size = 10
            for i in range(0, len(new_postings), batch_size):
                batch = new_postings[i:i + batch_size]

                known_positions_str = ", ".join(sorted(existing_positions.keys())) or "none yet"
                known_skills_str = ", ".join(sorted(existing_skills.keys())) or "none yet"

                print(f"Processing batch {i // batch_size + 1} ({len(batch)} new postings)...")

                batch_payload = json.dumps([
                    {"id": p["_temp_id"], "title": p["title"], "text": p["text"]}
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

                max_retries = 5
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
                        wait_s = attempt * 3
                        print(f"[Warning] Batch failed (attempt {attempt}/{max_retries}): {e}. Retrying in {wait_s}s...")
                        time.sleep(wait_s)

                raw_lookup = {p["_temp_id"]: p for p in batch}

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

                    # 2. Insert Posting with unique hash
                    cur.execute(
                        """
                        INSERT INTO postings (position_id, company, title, text, posting_hash)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (posting_hash) DO NOTHING
                        RETURNING id
                        """,
                        (pos_id, raw.get("company", "Unknown"), raw["title"], raw["text"], raw["_hash"]),
                    )
                    row_res = cur.fetchone()
                    if not row_res:
                        continue
                    posting_id = row_res["id"]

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
        print(f"Loaded {len(data)} postings from postings.json.")
        ingest_postings_batch(data)
    else:
        print("postings.json not found.")