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

DATA_DIR = BASE_DIR / "data"
POSITIONS_PATH = DATA_DIR / "allowed_positions.json"
SKIPPED_HASHES_PATH = DATA_DIR / "skipped_hashes.json"


def load_allowed_positions() -> dict[str, str]:
    """Load strict position rules dynamically from allowed_positions.json."""
    if not POSITIONS_PATH.exists():
        raise FileNotFoundError(f"allowed_positions.json not found at {POSITIONS_PATH}")
    with open(POSITIONS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {pos["slug"]: pos["display_name"] for pos in data}


def load_skipped_hashes() -> set[str]:
    if SKIPPED_HASHES_PATH.exists():
        with open(SKIPPED_HASHES_PATH, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def save_skipped_hashes(hashes: set[str]):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SKIPPED_HASHES_PATH, "w", encoding="utf-8") as f:
        json.dump(sorted(hashes), f)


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
    Deduplicate postings against Supabase, previously out-of-scope hashes,
    and within the input file, then ingest only brand-new postings.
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

            skipped_hashes = load_skipped_hashes()
            seen_hashes = existing_hashes | skipped_hashes

            # Filter down to ONLY unseen postings before touching Gemini
            new_postings = []
            skipped = 0
            for idx, p in enumerate(raw_postings):
                company = p.get("company", "Unknown")
                h = make_posting_hash(company, p["title"], p["text"])

                if h in seen_hashes:
                    skipped += 1
                    continue

                seen_hashes.add(h)  # Also prevents duplicates within the same file
                p_copy = dict(p)
                p_copy["_hash"] = h
                p_copy["_temp_id"] = str(p.get("id", f"row_{idx}"))
                new_postings.append(p_copy)

            print(f"Skipped {skipped} already-processed postings. Ingesting {len(new_postings)} new postings...")
            if not new_postings:
                print("Nothing new to ingest.")
                return

            existing_skills = get_existing_skills(cur)
            existing_positions = get_existing_positions(cur)

            batch_size = 3
            failed_batches = 0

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
You are a strict job classification pipeline for a University of Waterloo Engineering, Math, and Computer Science co-op career advisor.
Analyze this batch of internship/co-op job postings.

TARGET ROLES (Allocate by reading the posting's ACTUAL responsibilities and skills, NOT just exact title wording):
{allowed_bullets}

CLASSIFICATION RULES:
- Match a posting to the single best-fitting slug from TARGET ROLES above if its core day-to-day responsibilities genuinely fit that role's description, even if the job title uses unusual phrasing (e.g., "Operations Technical Data Analyst" fits "data_analyst"; "Inbound Innovation Intern" doing PRDs fits "tech_pm").
- Do NOT force-fit unrelated jobs. If a job's core work is outside ALL TARGET ROLES above (e.g., HR, recruiting, general marketing, sales rep/BDR, legal, nursing/medical, facilities, public relations, hospitality/retail), set "position_slug" to "out_of_scope" and "position_display_name" to "Out of Scope". The ingestion engine will automatically drop it.

ALREADY KNOWN POSITION SLUGS: [{known_positions_str}]
ALREADY KNOWN SKILL SLUGS: [{known_skills_str}]

Return a JSON object with a single key "postings" containing an array of objects. Each object must have:
- "original_id": string (exact input posting id)
- "position_slug": exact slug from TARGET ROLES above, or "out_of_scope".
- "position_display_name": clean, standard industry title matching the chosen slug. NEVER invent hyper-specific titles or copy team/company words.
- "extracted_skills": array of concrete, learnable tools AND concrete, demonstrable domain practices/methodologies explicitly requested in the posting.
    - Exclude vague personality traits and universal soft skills (e.g., communication, teamwork, leadership, fast-paced).
    - EXCLUSIONS & CLEANUP:
        - NEVER extract ATS or job board portal names (e.g., exclude "greenhouse", "lever", "workday", "smartrecruiters", "ashby").
        - Do NOT extract basic introductory lab/office tools (e.g., exclude "multimeter", "power_supply", "soldering_iron", "breadboard", "canva"). Keep specialized engineering and simulation tools (e.g., Oscilloscope, Altium Designer, ANSYS).
        - Group consumer AI chatbots (e.g., Claude, ChatGPT, Gemini) under "generative_ai" unless the post explicitly asks to code against their API (e.g., "openai_api").
    - DEDUPLICATION & CANONICAL NAMING:
        - REUSE a slug from ALREADY KNOWN SKILL SLUGS only if it is a direct synonym for the exact same tool (e.g., "Postgres" -> reuse "postgresql"; "JS" -> reuse "javascript").
        - Use standard industry acronyms: use "cpp" (not "c_plus_plus"), "gd_t" (not "geometric_dimensioning_and_tolerancing"), "fea" (not "finite_element_analysis"), "cfd" (not "computational_fluid_dynamics"), "3d_printing" (not "three_d_printing"). Map "github" to "git".
        - DO NOT collapse distinct major tools, platforms, or languages into broad buckets. If a posting asks for a distinct technical tool (e.g., Figma, Linux, Docker, AWS, Tableau, Postman, SolidWorks, SAP) that is NOT in the known list, YOU MUST CREATE A NEW SKILL SLUG FOR IT.
    - "slug": concise lowercase snake_case representing the broad, standard skill concept.
    - "name": clean human-readable skill name.
    - "category": classify into EXACTLY one of the following based on the skill's role in ANY discipline (software, data, finance, operations, business, or engineering/hardware):
        - "tool": A specific, named product, language, software application, platform, framework, or specialized physical/industrial system.
        - "practice": A concrete technical, quantitative, analytical, or design method that produces a verifiable deliverable or is directly tested in interviews (non-exhaustive examples: unit testing, A/B testing, financial modeling, demand forecasting, GD&T).
        - "process": A general workplace convention, team cadence, coordination workflow, or on-the-job routine typically assumed or picked up quickly at work rather than proven via a standalone build (non-exhaustive examples: Agile/Scrum, requirements gathering, root cause analysis, design reviews).
    - "effort_hours": integer estimating hours for a 1st/2nd-year engineering or math student to become "Co-op Resume-Ready" (able to build a small project/case and handle basic interview questions—NOT full mastery). Choose STRICTLY from these 5 anchored tiers:
        - 3 (Afternoon): Examples: Git basics, Postman, Markdown, Jira, Agile/Scrum ceremonies, Trello, simple CLI tools
        - 12 (Weekend): Examples: SQL basics, Pandas, Tailwind CSS, CI/CD pipelines (GitHub Actions), basic unit testing, Excel PivotTables/VBA, AutoCAD basics
        - 35 (2-3 Weeks): Examples: React fundamentals, Docker basics, PowerBI/Tableau, REST APIs, SolidWorks basics, financial modeling
        - 75 (Half-Term): Examples: Python from scratch, TypeScript + full-stack app, AWS/cloud fundamentals, production database design, SAP/ERP workflows
        - 150 (Full-Term+): Examples: C++ systems programming, Kubernetes in production, PyTorch/Deep Learning, distributed systems, FPGA/ASIC design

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
                            print(f"[Error] Batch {i // batch_size + 1} failed after {max_retries} attempts: {e}. Skipping batch and continuing...")
                            failed_batches += 1
                            parsed = None
                            break
                        wait_s = min(60, (2 ** attempt) * 2)
                        print(f"[Warning] Batch failed (attempt {attempt}/{max_retries}): {e}. Retrying in {wait_s}s...")
                        time.sleep(wait_s)

                if parsed is None:
                    continue

                raw_lookup = {p["_temp_id"]: p for p in batch}
                inserted_count = 0
                out_of_scope_count = 0
                skipped_dirty = False

                for item in parsed.get("postings", []):
                    raw = raw_lookup.get(item.get("original_id"))
                    if not raw:
                        continue

                    # 1. Upsert Position
                    pos_slug = item.get("position_slug", "").lower().strip()
                    if pos_slug not in allowed_positions:
                        skipped_hashes.add(raw["_hash"])
                        skipped_dirty = True
                        out_of_scope_count += 1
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
                    inserted_count += 1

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
                if skipped_dirty:
                    save_skipped_hashes(skipped_hashes)
                print(f"Committed batch! Inserted: {inserted_count}, Out-of-scope cached: {out_of_scope_count}")
                time.sleep(0.5)

            if failed_batches:
                print(f"\nFinished with {failed_batches} skipped batch(es) due to API errors. Re-run ingest.py later to retry only those.")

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