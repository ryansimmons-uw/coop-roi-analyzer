import os
from pathlib import Path
from urllib.parse import quote_plus
from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

from src.database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "gemini-3.5-flash-lite"

# Allow importing our other modules whether run directly or via FastAPI
try:
    from src.roi_engine import BASE_DIR, DATA_DIR, load_data
    from src.resume_parser import (
        extract_text_from_pdf,
        analyze_resume_with_llm,
        find_skill_gaps,
    )
except ImportError:
    from .roi_engine import BASE_DIR, DATA_DIR, load_data
    from .resume_parser import (
        extract_text_from_pdf,
        analyze_resume_with_llm,
        find_skill_gaps,
    )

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


def build_youtube_search_url(skill_name: str, target_role: str) -> str:
    """
    Create a deterministic YouTube search URL (never hallucinates broken links).
    """
    role_label = "Product Manager" if target_role == "tech_pm" else "Software Engineer"
    query = f"{skill_name} {role_label} beginner project tutorial"
    # quote_plus encodes spaces as '+' and special symbols like '&' safely for URLs
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def generate_projects_for_skills(
    skills: list[dict],
    target_role: str,
    inferred_interests: list[str],
    matched_skill_ids: list[str],
) -> list[dict]:
    """
    Generate custom, interest-tailored portfolio projects for a list of missing skills
    in a single Gemini call, then attach YouTube search links.
    """
    if not skills:
        return []

    role_label = (
        "Software / Tech Product Manager"
        if target_role == "tech_pm"
        else "Software Engineer"
    )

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
2. You MUST tie each project directly to one of the student's actual inferred interests ({interests_str})—do NOT invent unrelated domains like EdTech unless it is in their interests. Spread multiple projects across different interests.
3. Keep the scope realistic for `target_hours` (~5-25 hours).
4. NO fake/simulated team theater: Never tell a solo student to invent fake teammates, fake "team velocity", or simulated user feedback.
   - Keep the project centered on the TARGET missing skill (do NOT require learning a second unrelated tool unless it is already in {known_str}; for PRDs, simple user-flow diagrams or rough Excalidraw/paper sketches are fine).
   - For Agile/Scrum: have them run a REAL 1-week personal build sprint using GitHub Projects/Linear on a small app (using skills they already know like {known_str}) or triage real open-source GitHub issues.
   - For Research/Roadmapping: have them pull real user complaints from public App Store reviews, Reddit, or Steam reviews instead of simulating feedback.
6. `resume_bullet`: provide 1 strong, honest resume bullet. NEVER use fake "[X%] projected ROI" or made-up percentages on solo hypothetical projects—use real scope, data, or validation facts (e.g., "Synthesized 25+ user reviews", "Tested Figma prototype with 5 peers", "Built 3 API endpoints").
"""

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ProjectBatch,
            temperature=0.6,  # Moderate creativity for interesting project ideas
        ),
    )

    parsed = ProjectBatch.model_validate_json(response.text)

    # Map generated projects by skill_id so order and metadata stay aligned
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


if __name__ == "__main__":
    test_pdf = DATA_DIR / "test_resume.pdf"
    postings, taxonomy = load_data()

    print("1. Parsing resume...")
    resume_text = extract_text_from_pdf(test_pdf)
    analysis = analyze_resume_with_llm(resume_text, taxonomy)

    # Test end-to-end for Tech PM (change to "swe" to test SWE!)
    target_role = "tech_pm"
    gaps = find_skill_gaps(
        target_role, analysis["matched_skill_ids"], postings, taxonomy
    )
    top_3 = gaps[:3]

    print(f"2. Generating custom projects for {target_role.upper()} Top 3...")
    recommendations = generate_projects_for_skills(
        skills=top_3,
        target_role=target_role,
        inferred_interests=analysis["inferred_interests"],
        matched_skill_ids=analysis["matched_skill_ids"],
    )

    for i, rec in enumerate(recommendations, start=1):
        s = rec["skill"]
        p = rec["project"]
        print(f"\n==================== #{i}: {s['display_name']} ====================")
        print(f"Market Proof: Appears in {s['appearance_pct']}% of postings | Est: ~{s['effort_hours']}h | ROI: {s['roi_score']}")
        if p:
            print(f"Project Title: {p['title']}")
            print(f"Pitch: {p['pitch']}")
            print("Deliverables:")
            for d in p["deliverables"]:
                print(f"  - {d}")
            print(f"Resume Bullet: {p['resume_bullet']}")
        print(f"Tutorials: {rec['youtube_url']}")