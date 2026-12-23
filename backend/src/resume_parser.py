import re
from pathlib import Path
import pdfplumber
from pydantic import BaseModel

try:
    from src.llm_helper import generate_structured
except ImportError:
    from llm_helper import generate_structured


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
    Falls back to OpenAI on temporary API spikes.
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

2. DEDUCTIVE SKILL MATCHING (Universal Entailment Rule):
   A catalog skill is considered MATCHED if the resume provides concrete evidence under any of these criteria:
   a. EXPLICIT MENTION: The resume directly names the tool, technology, or an established synonym/acronym.
   b. PREREQUISITE DEPENDENCY: The candidate uses a framework, language, or system that strictly necessitates another catalog skill (e.g., using a framework implies its underlying language; programming in a language implies its core enforced paradigm).
   c. OPERATIONAL IMPLEMENTATION (Action + Tool = Competence): 
      The candidate explicitly describes implementing, building, or executing the practical workflow of a catalog skill using industry tools or technical metrics, even if they describe the technical action rather than writing the textbook label.
      
      THE ENTAILMENT TEST: Ask yourself: "Does the technical action and tooling described on the resume logically require and prove practical, working competence in this catalog skill?" If yes, match it.

3. CONSERVATIVE BOUNDARIES (What NOT to match):
   - High-Level Wrappers: Using a managed/hosted platform does NOT prove lower-level manual execution (e.g., using Firebase/Supabase does NOT match raw Linux sysadmin or raw PostgreSQL; using Shopify does NOT match web development).
   - Strict One-Way Deduction (Specific -> General Only): Never infer a specific dialect, tool, library, or vendor from a broader parent skill (e.g., PostgreSQL implies SQL, but SQL does NOT imply PostgreSQL; Python does NOT imply pandas or django; CAD does NOT imply SolidWorks).
   - Vague Bullet Points: Do NOT guess tools from vague fluff without named tools or concrete actions (e.g., "analyzed data to improve metrics" does NOT match Python or SQL unless named).
   - Unstated Software: Never guess unmentioned third-party software (e.g., "worked in a team" does NOT match Jira unless sprint/scrum/kanban tools or ceremonies are actually mentioned).

4. INFERRED INTERESTS:
   In `inferred_interests`, return 2 to 4 short domain/interest keywords inferred from their projects, clubs, or background (e.g., "fintech", "gaming", "sports", "analytics", "capital markets", "supply chain", "healthcare", "manufacturing").

RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"
"""

    parsed = generate_structured(prompt, ResumeAnalysis, temperature=0.0)

    exact_matches = _exact_match_skills(resume_text, sorted_taxonomy)
    clean_skills = [sid for sid in [*exact_matches, *parsed.matched_skill_ids] if sid in valid_ids]
    unique_skills = list(dict.fromkeys(clean_skills))

    return {
        "matched_skill_ids": unique_skills,
        "inferred_interests": parsed.inferred_interests,
    }