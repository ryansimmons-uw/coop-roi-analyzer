import os
import re
import time
from pathlib import Path
import pdfplumber
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "gemini-3.5-flash-lite"


class ResumeAnalysis(BaseModel):
    """Strict output blueprint that Gemini must follow when analyzing a resume."""
    matched_skill_ids: list[str]
    inferred_interests: list[str]


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Read all pages of a PDF file on disk and return the combined text."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Resume PDF not found at: {pdf_path}")

    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError(
            "Could not extract text from PDF (it may be an image-only scan)."
        )
    return full_text


def _exact_match_skills(resume_text: str, taxonomy: list[dict]) -> list[str]:
    """Deterministic safety net so literal skill names on the resume are never dropped."""
    lowered = resume_text.lower()
    found = []
    for skill in taxonomy:
        sid = skill.get("slug") or skill.get("id")
        if not sid:
            continue
        candidates = [skill.get("display_name", ""), *(skill.get("aliases") or [])]
        for term in candidates:
            term_clean = term.strip().lower()
            if len(term_clean) < 3:
                continue
            pattern = rf"(?<![a-z0-9+#]){re.escape(term_clean)}(?![a-z0-9+#])"
            if re.search(pattern, lowered):
                found.append(sid)
                break
    return found


def analyze_resume_with_llm(resume_text: str, taxonomy: list[dict]) -> dict:
    """
    Send resume text + dynamic skill catalog from Supabase to Gemini.
    Retries up to 3 times on temporary API spikes.
    """
    sorted_taxonomy = sorted(
        taxonomy,
        key=lambda s: s.get("slug") or s.get("id") or "",
    )

    skill_lines = []
    valid_ids = set()

    for skill in sorted_taxonomy:
        sid = skill.get("slug") or skill.get("id")
        if not sid:
            continue
        valid_ids.add(sid)
        aliases = skill.get("aliases") or []
        if aliases:
            skill_lines.append(f"- {sid}: {skill['display_name']} (aliases: {', '.join(aliases)})")
        else:
            skill_lines.append(f"- {sid}: {skill['display_name']}")

    skills_catalog = "\n".join(skill_lines)

    prompt = f"""
You are analyzing a university student's resume to match their existing skills against a fixed skill catalog.

VALID SKILL CATALOG:
{skills_catalog}

RULES:
1. Return ONLY exact skill IDs from the catalog above in `matched_skill_ids`.
2. 2. Match a skill ONLY when the resume explicitly names it, uses a direct synonym/dialect/abbreviation of that exact skill (e.g., "TS" -> typescript, "PostgreSQL"/"MySQL" -> sql), or names a code framework that strictly requires writing that language (e.g., "React" -> javascript).
3. Do NOT infer lower-level infrastructure or query skills from managed BaaS/hosting platforms or high-level wrappers (e.g., using a BaaS/auth/hosting platform does NOT prove raw SQL, Linux, or DevOps knowledge unless explicitly stated). Be strictly consistent and conservative.
4. Be strictly consistent and conservative: do NOT stretch vague concepts or guess unmentioned tools. Only include a skill if there is clear, concrete evidence in the resume text.
5. In `inferred_interests`, return 2 to 4 short domain/interest keywords inferred from their projects, clubs, or background (e.g., "fintech", "gaming", "sports", "analytics").

RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"
"""

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    max_retries = 3
    parsed = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ResumeAnalysis,
                    temperature=0.0,
                ),
            )
            parsed = ResumeAnalysis.model_validate_json(response.text)
            break
        except Exception as e:
            if attempt == max_retries:
                raise e
            print(f"[Warning] Resume parse failed (attempt {attempt}/{max_retries}): {e}. Retrying...")
            time.sleep(attempt * 1.5)

    exact_matches = _exact_match_skills(resume_text, sorted_taxonomy)
    clean_skills = [sid for sid in [*exact_matches, *parsed.matched_skill_ids] if sid in valid_ids]
    unique_skills = list(dict.fromkeys(clean_skills))

    return {
        "matched_skill_ids": unique_skills,
        "inferred_interests": parsed.inferred_interests,
    }