import os
import time
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "gemini-3.5-flash-lite"


class ProjectIdea(BaseModel):
    """Structured plan for one custom portfolio project."""
    skill_id: str
    title: str
    pitch: str
    deliverables: list[str]
    resume_bullet: str


class ProjectBatch(BaseModel):
    """Wrapper schema so Gemini returns all requested projects in one API call."""
    projects: list[ProjectIdea]


def _format_role_label(target_role: str) -> str:
    labels = {
        "tech_pm": "Product Manager",
        "swe": "Software Engineer",
    }
    return labels.get(target_role, target_role.replace("_", " ").title())


def build_youtube_search_url(skill_name: str, target_role: str) -> str:
    """Create a deterministic YouTube search URL (never hallucinates broken links)."""
    role_label = _format_role_label(target_role)
    query = f"{skill_name} {role_label} beginner project tutorial"
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def generate_projects_for_skills(
    skills: list[dict],
    target_role: str,
    inferred_interests: list[str],
    matched_skill_ids: list[str],
) -> list[dict]:
    """
    Generate custom, interest-tailored portfolio projects for a list of missing skills
    in a single Gemini call (with 3x retry), then attach YouTube search links.
    """
    if not skills:
        return []

    role_label = _format_role_label(target_role)

    skills_block = "\n".join(
        f"- skill_id: {s['id']} | name: {s['display_name']} | "
        f"type: {s['category']} | target_hours: ~{s['effort_hours']}h"
        for s in skills
    )

    interests_str = ", ".join(inferred_interests) if inferred_interests else "technology, productivity"
    known_str = ", ".join(matched_skill_ids) if matched_skill_ids else "none listed"

    prompt = f"""
You are advising a 1st/2nd-year university engineering student applying for {role_label} co-op jobs.
Generate ONE custom, realistic, high-signal portfolio project for each missing skill below.

STUDENT CONTEXT:
- Inferred interests/themes: {interests_str}
- Skills they ALREADY know (leverage these!): {known_str}

MISSING SKILLS TO BUILD PROJECTS FOR:
{skills_block}

RULES:
1. Return exactly one ProjectIdea per skill_id above, copying `skill_id` verbatim.
2. Tie each project directly to one of the student's actual inferred interests ({interests_str})—do NOT invent unrelated domains. Spread multiple projects across different interests.
3. Keep the scope realistic for `target_hours` (~5-25 hours).
4. NO fake/simulated team theater: Never tell a solo student to invent fake teammates, fake "team velocity", or simulated user feedback.
   - Keep the project centered on the TARGET missing skill (do NOT require learning an unrelated extra tool unless it is already in {known_str}).
   - For Agile/Scrum: have them run a REAL 1-week personal build sprint using GitHub Projects/Linear on a small app (leveraging {known_str}) or triage real open-source GitHub issues.
   - For Research/Roadmapping: have them pull real user complaints from public App Store reviews, Reddit, or Steam reviews instead of simulating feedback.
5. `deliverables`: provide exactly 3 concrete, publicly linkable artifacts proving the work is done.
6. `resume_bullet`: provide 1 strong, honest resume bullet. NEVER use fake "[X%] projected ROI" or made-up percentages on solo hypothetical projects—use real scope, data, or validation facts (e.g., "Synthesized 25+ user reviews", "Built 3 API endpoints").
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
                    response_schema=ProjectBatch,
                    temperature=0.6,
                ),
            )
            parsed = ProjectBatch.model_validate_json(response.text)
            break
        except Exception as e:
            if attempt == max_retries:
                raise e
            print(f"[Warning] Project gen failed (attempt {attempt}/{max_retries}): {e}. Retrying...")
            time.sleep(attempt * 1.5)

    projects_by_id = {p.skill_id: p for p in parsed.projects}

    results = []
    for skill in skills:
        sid = skill["id"]
        proj = projects_by_id.get(sid)
        results.append({
            "skill": skill,
            "project": proj.model_dump() if proj else None,
            "youtube_url": build_youtube_search_url(skill["display_name"], target_role),
        })

    return results