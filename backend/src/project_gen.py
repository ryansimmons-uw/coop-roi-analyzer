import json
from pathlib import Path
from urllib.parse import quote_plus
from pydantic import BaseModel

try:
    from src.llm_helper import generate_structured
except ImportError:
    from src.llm_helper import generate_structured

BASE_DIR = Path(__file__).resolve().parent.parent
POSITIONS_PATH = BASE_DIR / "data" / "allowed_positions.json"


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


class UnifiedProjectIdea(BaseModel):
    """Structured plan for ONE unified portfolio project combining selected skills."""
    title: str
    pitch: str
    deliverables: list[str]
    resume_bullet: str


def _format_role_label(target_role: str) -> str:
    if POSITIONS_PATH.exists():
        with open(POSITIONS_PATH, "r", encoding="utf-8") as f:
            labels = {p["slug"]: p["display_name"] for p in json.load(f)}
        if target_role in labels:
            return labels[target_role]
    return target_role.replace("_", " ").title()


def build_youtube_search_url(skill_name: str, target_role: str) -> str:
    """Create a deterministic YouTube search URL (never hallucinates broken links)."""
    role_label = _format_role_label(target_role)
    query = f"{skill_name} {role_label} beginner project tutorial"
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def generate_unified_project(
    skills: list[dict],
    target_role: str,
    inferred_interests: list[str],
    matched_skill_ids: list[str],
) -> dict | None:
    """
    Generate ONE unified, interest-tailored portfolio project combining all selected
    missing skills, strictly scoped to the sum of their effort_hours.
    """
    if not skills:
        return None

    role_label = _format_role_label(target_role)
    total_hours = sum(int(s.get("effort_hours") or 12) for s in skills)

    skills_block = "\n".join(
        f"- {s['display_name']} ({s['category']}, ~{s['effort_hours']}h)"
        for s in skills
    )

    interests_str = ", ".join(inferred_interests) if inferred_interests else "technology, productivity"
    known_str = ", ".join(matched_skill_ids) if matched_skill_ids else "none listed"

    if total_hours <= 5:
        scope_guidance = (
            f"STRICTLY ~{total_hours} hours total. Design a focused workflow exercise on an existing or starter repo "
            "(e.g., branching, PR reviews, resolving merge conflicts, or small script/query drill)—do NOT suggest building a full multi-day app."
        )
    elif total_hours <= 20:
        scope_guidance = f"STRICTLY ~{total_hours} hours total (a focused weekend build)."
    else:
        scope_guidance = f"STRICTLY ~{total_hours} hours total (a realistic multi-week build)."

    prompt = f"""
You are advising a 1st/2nd-year university Math, CS, or Engineering student applying for {role_label} co-op jobs.
Generate ONE cohesive, realistic, high-signal portfolio project that naturally combines ALL of the selected missing skills below.

STUDENT CONTEXT:
- Inferred interests/themes: {interests_str}
- Skills they ALREADY know (leverage these!): {known_str}

SELECTED MISSING SKILLS TO COMBINE:
{skills_block}

TIME BUDGET & SCOPE:
- {scope_guidance}

RULES:
1. Combine every skill listed under SELECTED MISSING SKILLS TO COMBINE into ONE unified project—do NOT suggest unrelated side tools unless already in {known_str}.
2. Tie the project directly to one of the student's actual inferred interests ({interests_str}).
3. NO fake/simulated team theater: Never tell a solo student to invent fake teammates, fake "team velocity", or simulated user feedback.
   - For software/PM skills (e.g., Agile/Scrum): have them run a real solo build sprint using GitHub Projects/Linear on a small app (leveraging {known_str}) or triage real open-source GitHub issues.
   - For analytical/engineering roles: have them build a real case study, model, or design using public datasets or industry standards.
   - For Research/Roadmapping: pull real user complaints from public App Store reviews, Reddit, or Steam reviews.
4. `deliverables`: provide exactly 3 concrete, publicly linkable artifacts proving the work is done.
5. `resume_bullet`: provide 1 strong, honest resume bullet demonstrating all combined skills. NEVER invent fake percentages—use real scope, data, or validation facts.
"""

    parsed = generate_structured(prompt, UnifiedProjectIdea, temperature=0.6)

    return parsed.model_dump()


def generate_projects_for_skills(
    skills: list[dict],
    target_role: str,
    inferred_interests: list[str],
    matched_skill_ids: list[str],
) -> list[dict]:
    """
    Generate custom, interest-tailored portfolio projects for a list of missing skills
    in a single LLM call (with fallback), then attach YouTube search links.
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
You are advising a 1st/2nd-year university Math, CS, or Engineering student applying for {role_label} co-op jobs.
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
   - For software/PM skills (e.g., Agile/Scrum): have them run a REAL 1-week personal build sprint using GitHub Projects/Linear on a small app (leveraging {known_str}) or triage real open-source GitHub issues.
   - For analytical/engineering roles: have them build a real case study, model, or design using public datasets or industry standards.
   - For Research/Roadmapping: have them pull real user complaints from public App Store reviews, Reddit, or Steam reviews instead of simulating feedback.
5. `deliverables`: provide exactly 3 concrete, publicly linkable artifacts proving the work is done.
6. `resume_bullet`: provide 1 strong, honest resume bullet. NEVER use fake "[X%] projected ROI" or made-up percentages on solo hypothetical projects—use real scope, data, or validation facts (e.g., "Synthesized 25+ user reviews", "Built 3 API endpoints").
"""

    parsed = generate_structured(prompt, ProjectBatch, temperature=0.6)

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