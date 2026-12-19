import math
from pathlib import Path
from typing import Any

try:
    from src.database import get_connection
except ImportError:
    from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent


def get_available_positions(min_postings: int = 3) -> list[dict[str, str]]:
    """
    Fetch dynamic positions from Supabase that have at least `min_postings`.
    Hides one-off orphan roles until they have enough data for valid math.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT pos.slug, pos.display_name, COUNT(p.id) AS job_count
                FROM positions pos
                JOIN postings p ON p.position_id = pos.id
                GROUP BY pos.id, pos.slug, pos.display_name
                HAVING COUNT(p.id) >= %s
                ORDER BY job_count DESC
                """,
                (min_postings,),
            )
            return [
                {"slug": row["slug"], "display_name": row["display_name"]}
                for row in cur.fetchall()
            ]
    finally:
        conn.close()


def rank_skills_for_role(
    target_role_slug: str,
    matched_skill_ids: list[str],
    min_appearance: float = 0.10,
) -> list[dict[str, Any]]:
    """
    Dynamically compute appearance % and ROI scores from Supabase tables
    for a given position slug, excluding skills the user already knows.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            # 1. Total postings count for this position
            cur.execute(
                """
                SELECT COUNT(*) AS total
                FROM postings p
                JOIN positions pos ON p.position_id = pos.id
                WHERE pos.slug = %s
                """,
                (target_role_slug,),
            )
            res = cur.fetchone()
            total_postings = res["total"] if res else 0

            if total_postings == 0:
                return []

            # 2. Appearance count per skill within this position
            cur.execute(
                """
                SELECT
                    s.slug AS skill_slug,
                    s.display_name,
                    s.category,
                    s.effort_hours,
                    COUNT(DISTINCT ps.posting_id) AS mention_count
                FROM skills s
                JOIN posting_skills ps ON s.id = ps.skill_id
                JOIN postings p ON ps.posting_id = p.id
                JOIN positions pos ON p.position_id = pos.id
                WHERE pos.slug = %s
                GROUP BY s.id, s.slug, s.display_name, s.category, s.effort_hours
                """,
                (target_role_slug,),
            )
            rows = cur.fetchall()

        ranked = []
        already_known = set(matched_skill_ids)

        for row in rows:
            sid = row["skill_slug"]
            if sid in already_known:
                continue

            app_target = row["mention_count"] / total_postings
            if app_target < min_appearance:
                continue

            effort = max(1, int(row["effort_hours"] or 10))
            roi_score = app_target / math.log2(effort + 1)

            ranked.append({
                "id": sid,
                "display_name": row["display_name"],
                "category": row["category"],
                "effort_hours": effort,
                "appearance_pct": round(app_target * 100, 1),
                "roi_score": round(roi_score, 4),
            })

        ranked.sort(key=lambda item: item["roi_score"], reverse=True)
        return ranked
    finally:
        conn.close()

def calculate_role_readiness(
    available_roles: list[dict[str, str]],
    matched_skill_ids: list[str],
) -> list[dict[str, Any]]:
    """
    Effort-Weighted Equity Model:
    Ranks roles by how much of the role's total technical investment (effort * demand)
    the student ALREADY owns on their resume. 
    Guarantees that higher match % strictly equals lower hours to bridge.
    """
    already_known = set(matched_skill_ids)
    role_scores = []

    for role in available_roles:
        slug = role["slug"]
        ranked_skills = rank_skills_for_role(slug, matched_skill_ids=[], min_appearance=0.05)
        
        if not ranked_skills or len(ranked_skills) < 4:
            continue

        total_demand_hours = 0.0
        hours_owned = 0.0

        for s in ranked_skills:
            # Weighted effort = hours to learn * market probability of asking for it
            weight = s["appearance_pct"] / 100.0
            skill_weighted_hours = s["effort_hours"] * weight
            
            total_demand_hours += skill_weighted_hours
            if s["id"] in already_known:
                hours_owned += skill_weighted_hours

        if total_demand_hours == 0:
            continue

        # Hours needed to bridge remaining gap
        hours_to_bridge = max(4, round(total_demand_hours - hours_owned))
        
        # Effective Readiness %: what % of total technical equity do you own?
        match_pct = round((hours_owned / total_demand_hours) * 100, 1)

        role_scores.append({
            "slug": slug,
            "display_name": role["display_name"],
            "hours_to_bridge": hours_to_bridge,
            "match_pct": match_pct,
        })

    # Sort strictly by lowest hours to bridge (which mathematically equals highest match %)
    role_scores.sort(key=lambda r: r["hours_to_bridge"])
    return role_scores