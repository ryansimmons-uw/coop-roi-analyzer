import math
from pathlib import Path
from typing import Any

try:
    from src.database import get_connection
except ImportError:
    from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent


def get_available_positions() -> list[dict[str, str]]:
    """Fetch all dynamic positions currently stored in Supabase."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT slug, display_name FROM positions ORDER BY display_name")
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