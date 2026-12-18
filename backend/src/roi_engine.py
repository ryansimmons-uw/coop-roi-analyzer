import json
import math
import re
from pathlib import Path

# Resolve paths relative to this file so the script works from any terminal directory
# __file__ = backend/src/roi_engine.py -> .parent = backend/src -> .parent = backend/
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def load_data() -> tuple[list[dict], list[dict]]:
    """Load curated job postings and the skill taxonomy from JSON files."""
    with open(DATA_DIR / "postings.json", "r", encoding="utf-8") as f:
        postings = json.load(f)
    with open(DATA_DIR / "skills_taxonomy.json", "r", encoding="utf-8") as f:
        taxonomy = json.load(f)
    return postings, taxonomy


def compile_skill_patterns(taxonomy: list[dict]) -> dict[str, list[re.Pattern]]:
    """
    Convert every skill's aliases into compiled, whole-term regex patterns.
    Returns: {"sql": [Pattern('sql'), Pattern('postgresql'), ...], ...}
    """
    patterns: dict[str, list[re.Pattern]] = {}

    for skill in taxonomy:
        skill_patterns = []
        for alias in skill["aliases"]:
            # re.escape handles symbols like '+' in 'c++' or '/' in 'a/b testing'
            escaped = re.escape(alias)
            # (?<!\w) and (?!\w) ensure we don't match substrings (e.g. 'java' inside 'javascript')
            # while still working on non-letter symbols like 'c++' where \b would fail
            regex = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
            skill_patterns.append(regex)

        patterns[skill["id"]] = skill_patterns

    return patterns


def extract_skills_from_text(
    text: str, patterns: dict[str, list[re.Pattern]]
) -> set[str]:
    """
    Scan a single block of text (job posting or resume) and return a set of
    canonical skill IDs found at least once.
    """
    found: set[str] = set()

    for skill_id, skill_patterns in patterns.items():
        # Count the skill once per posting even if multiple aliases appear
        if any(pattern.search(text) for pattern in skill_patterns):
            found.add(skill_id)

    return found


def compute_appearance_rates(
    postings: list[dict], patterns: dict[str, list[re.Pattern]]
) -> dict[str, dict[str, float]]:
    """
    For every role in postings.json, compute what fraction (0.0 - 1.0) of
    that role's postings mention each skill.
    """
    roles = {p["role"] for p in postings}
    rates: dict[str, dict[str, float]] = {}

    for role in roles:
        role_postings = [p for p in postings if p["role"] == role]
        total = len(role_postings)
        counts = {skill_id: 0 for skill_id in patterns}

        for posting in role_postings:
            # Include title + body text so skills in job titles aren't missed
            full_text = f"{posting.get('title', '')} {posting.get('text', '')}"
            matched_skills = extract_skills_from_text(full_text, patterns)
            for skill_id in matched_skills:
                counts[skill_id] += 1

        rates[role] = {
            skill_id: (count / total if total > 0 else 0.0)
            for skill_id, count in counts.items()
        }

    return rates


def rank_skills_for_role(
    target_role: str,
    postings: list[dict],
    taxonomy: list[dict],
    min_appearance: float = 0.10,
) -> list[dict]:
    """
    Rank all skills for `target_role` by ROI score:
        ROI = appearance_rate / log2(effort_hours + 1)
    """
    patterns = compile_skill_patterns(taxonomy)
    rates = compute_appearance_rates(postings, patterns)

    if target_role not in rates:
        raise ValueError(f"Role '{target_role}' not found in postings.json")

    ranked: list[dict] = []

    for skill in taxonomy:
        sid = skill["id"]
        app_target = rates[target_role].get(sid, 0.0)

        # Skip rare noise skills that show up in < 10% of postings for this role
        if app_target < min_appearance:
            continue

        effort = skill["effort_hours"]
        # log2 dampens effort so time matters without locking out high-demand core skills
        roi_score = app_target / math.log2(effort + 1)

        ranked.append({
            "id": sid,
            "display_name": skill["display_name"],
            "category": skill["category"],
            "effort_hours": effort,
            "appearance_pct": round(app_target * 100, 1),
            "roi_score": round(roi_score, 4),
        })

    # Sort highest ROI first
    ranked.sort(key=lambda item: item["roi_score"], reverse=True)
    return ranked


if __name__ == "__main__":
    postings, taxonomy = load_data()
    available_roles = sorted({p["role"] for p in postings})

    for role in available_roles:
        print(f"\n=== TOP 10 ROI SKILLS: {role.upper()} ===")
        results = rank_skills_for_role(role, postings, taxonomy)

        for i, item in enumerate(results[:10], start=1):
            print(
                f"{i:2}. {item['display_name']:<35} | "
                f"App: {item['appearance_pct']:>5}% | "
                f"Effort: {item['effort_hours']:>2}h | "
                f"ROI: {item['roi_score']}"
            )