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
ALLOWED_EFFORT_TIERS = (3, 12, 35, 75, 150)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
POSITIONS_PATH = DATA_DIR / "allowed_positions.json"


def load_allowed_positions() -> dict[str, str]:
    """Load strict position rules dynamically from allowed_positions.json."""
    if not POSITIONS_PATH.exists():
        raise FileNotFoundError(f"allowed_positions.json not found at {POSITIONS_PATH}")
    with open(POSITIONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {pos["slug"]: pos["display_name"] for pos in data}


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


def ingest_postings_batch(raw_postings: list[dict]):
    """
    Deduplicate postings against Supabase and within the input file,
    then ingest only brand-new postings in batches of 10.
    """
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    conn = get_connection()

    with open(POSITIONS_PATH, "r", encoding="utf-8") as f:
        pos_list = json.load(f)
    allowed_positions = {p["slug"]: p["display_name"] for p in pos_list}
    allowed_bullets = "\n".join(
        f'- "{p["slug"]}" ({p["display_name"]}): {p["description"]}'
        for p in pos_list
    )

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

            batch_size = 1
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
You are a strict job classification pipeline for a TECH AND PRODUCT co-op career advisor. 
Analyze this batch of internship job postings.

TARGET ROLES (Allocate by reading the posting's ACTUAL responsibilities and skills, NOT exact title wording):
{allowed_bullets}

CLASSIFICATION RULES:
- Match a posting to one of the TARGET ROLES above if its core day-to-day responsibilities genuinely fit that role's description, even if the job title uses unusual phrasing (e.g., "Operations Technical Data Analyst" fits "data_analyst"; "Inbound Innovation Intern" doing PRDs fits "tech_pm").
- Do NOT force-fit unrelated jobs. If a job's core work is outside all TARGET ROLES above (e.g., civil/geotechnical, mechanical, facilities, sales, HR, general marketing), set "position_slug" to "out_of_scope".

STRICT REJECTION RULE:
If a job posting is mechanical engineering, civil, chemical, electrical hardware, IT support, marketing, HR, finance, sales, or ANY role outside the 4 tech/product categories above, you MUST set "position_slug" to "out_of_scope" and "position_display_name" to "Out of Scope". Do NOT force-fit jobs into the allowed list.

If a posting belongs to an OUT-OF-SCOPE domain (e.g., Civil Engineering, Geotechnical, Structural, Mechanical, Chemical, Finance, Accounting, Legal, HR, Marketing, Sales, Supply Chain, Nursing), set its `position_slug` to "out_of_scope". The ingestion engine will automatically drop it.

ALREADY KNOWN POSITION SLUGS: [{known_positions_str}]
ALREADY KNOWN SKILL SLUGS: [{known_skills_str}]

Return a JSON object with a single key "postings" containing an array of objects. Each object must have:
- "original_id": string (exact input posting id)
- "position_slug": broad career category slug in snake_case.
- "position_display_name": clean, standard industry title. NEVER invent hyper-specific titles like 'Operations Technical Data Analyst' or copy team/company words.
- "extracted_skills": array of concrete, learnable tools AND concrete, demonstrable domain practices/methodologies explicitly requested in the posting.
    - Exclude vague personality traits and universal soft skills (e.g., communication, teamwork, leadership, fast-paced).
    - DEDUPLICATION RULE:
        - REUSE a slug from ALREADY KNOWN SKILL SLUGS only if it is a direct synonym for the exact same tool (e.g. "Postgres" -> reuse "sql" or "postgresql"; "JS" -> reuse "javascript").
        - DO NOT collapse distinct major tools, platforms, or languages into broad buckets. If a posting asks for a distinct technical tool (e.g., Figma, Linux, Docker, AWS, Tableau, Postman) that is NOT in the known list, YOU MUST CREATE A NEW SKILL SLUG FOR IT.
    - "slug": concise lowercase snake_case representing the broad, standard skill concept.
    - "name": clean human-readable skill name.
    - "category": 'tool' (software, language, framework, equipment) or 'practice' (concrete methodology, analytical workflow, or technical discipline).
    - "effort_hours": integer estimating hours for a 1st-year engineering/CS student to become "Co-op Resume-Ready" (able to build a small project and handle basic interview questions—NOT full mastery). Choose STRICTLY from these 5 anchored tiers:
        - 3 (Afternoon): Examples: Git basics, Postman, Markdown, Jira, Trello, simple CLI tools
        - 12 (Weekend): Examples: SQL basics, Pandas, Tailwind CSS, Excel PivotTables/VBA, basic unit testing
        - 35 (2-3 Weeks): Examples: React fundamentals, Docker basics, PowerBI/Tableau, REST APIs, Node/Express basics
        - 75 (Half-Term): Examples: Python from scratch, TypeScript + full-stack app, AWS/cloud fundamentals, CI/CD pipelines
        - 150 (Full-Term+): Examples: C++ systems programming, Kubernetes in production, PyTorch/Deep Learning, distributed systems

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
                    if pos_slug not in allowed_positions:
                        continue

                    if pos_slug not in existing_positions:
                        cur.execute(
                            "INSERT INTO positions (slug, display_name) VALUES (%s, %s) RETURNING id",
                            (pos_slug, allowed_positions[pos_slug]),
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
                            try:
                                raw_effort = int(skill.get("effort_hours") or 35)
                            except (TypeError, ValueError):
                                raw_effort = 35
                            effort = min(ALLOWED_EFFORT_TIERS, key=lambda t: abs(t - raw_effort))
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
                time.sleep(0.5)  # Prevents API rate limit spikes when running batch_size = 1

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