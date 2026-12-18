import os
from pathlib import Path
import pdfplumber
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

# Allow importing roi_engine whether this file is run directly or imported by FastAPI later
try:
    from src.roi_engine import BASE_DIR, DATA_DIR, load_data, rank_skills_for_role
except ImportError:
    from roi_engine import BASE_DIR, DATA_DIR, load_data, rank_skills_for_role

# Load GEMINI_API_KEY from backend/.env
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "gemini-3.5-flash-lite"


class ResumeAnalysis(BaseModel):
    """Strict output blueprint that Gemini must follow when analyzing a resume."""
    matched_skill_ids: list[str]
    inferred_interests: list[str]


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Read all pages of a PDF file and return the combined text."""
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


def analyze_resume_with_llm(resume_text: str, taxonomy: list[dict]) -> dict:
    """
    Send resume text + our valid skill catalog to Gemini.
    Returns validated matched_skill_ids and inferred_interests.
    """
    # Build a clean readable list of valid skills for the prompt
    skill_lines = []
    for skill in taxonomy:
        aliases_str = ", ".join(skill["aliases"])
        skill_lines.append(
            f"- {skill['id']}: {skill['display_name']} (aliases: {aliases_str})"
        )
    skills_catalog = "\n".join(skill_lines)

    prompt = f"""
You are analyzing a university student's resume to match their existing skills against a fixed skill catalog.

VALID SKILL CATALOG:
{skills_catalog}

RULES:
1. Return ONLY skill IDs from the catalog above in `matched_skill_ids`.
2. Match a skill ONLY if the resume shows real evidence of using or learning it (via coursework, projects, jobs, clubs, or skills list). Account for typos, synonyms, and implied tools (e.g. "built a Flask API" implies both `python` and `rest_apis`).
3. Do NOT guess skills that aren't supported by the resume.
4. In `inferred_interests`, return 2 to 4 short domain/interest keywords inferred from their projects, clubs, or background (e.g., "fintech", "sports", "healthcare", "automation", "student life").

RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"
"""

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ResumeAnalysis,
            temperature=0.1,  # Low randomness for consistent skill matching
        ),
    )

    # Parse Gemini's JSON text into our Pydantic blueprint
    parsed = ResumeAnalysis.model_validate_json(response.text)

    # Guardrail: filter out any hallucinated skill ID not actually in taxonomy
    valid_ids = {skill["id"] for skill in taxonomy}
    clean_skills = [sid for sid in parsed.matched_skill_ids if sid in valid_ids]

    # Remove duplicates while keeping order
    unique_skills = list(dict.fromkeys(clean_skills))

    return {
        "matched_skill_ids": unique_skills,
        "inferred_interests": parsed.inferred_interests,
    }


def find_skill_gaps(
    target_role: str,
    matched_skill_ids: list[str],
    postings: list[dict],
    taxonomy: list[dict],
) -> list[dict]:
    """
    Get the ROI-ranked skills for `target_role` and remove any skills the
    student already has.
    """
    ranked_skills = rank_skills_for_role(target_role, postings, taxonomy)
    already_known = set(matched_skill_ids)

    missing_skills = [
        skill for skill in ranked_skills if skill["id"] not in already_known
    ]
    return missing_skills


if __name__ == "__main__":
    test_pdf = DATA_DIR / "test_resume.pdf"
    postings, taxonomy = load_data()

    print(f"Reading {test_pdf.name}...")
    resume_text = extract_text_from_pdf(test_pdf)

    print("Analyzing resume with Gemini...")
    analysis = analyze_resume_with_llm(resume_text, taxonomy)

    print("\n=== MATCHED SKILLS ON RESUME ===")
    print(analysis["matched_skill_ids"])

    print("\n=== INFERRED INTERESTS ===")
    print(analysis["inferred_interests"])

    for role in ["tech_pm", "swe"]:
        gaps = find_skill_gaps(role, analysis["matched_skill_ids"], postings, taxonomy)
        print(f"\n=== TOP 3 MISSING HIGH-ROI SKILLS FOR {role.upper()} ===")
        for i, item in enumerate(gaps[:3], start=1):
            print(
                f"{i}. {item['display_name']} "
                f"(Appears in {item['appearance_pct']}% of postings | "
                f"~{item['effort_hours']}h | ROI: {item['roi_score']})"
            )