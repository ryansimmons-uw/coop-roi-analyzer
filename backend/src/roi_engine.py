import math
from pathlib import Path
from typing import Any

try:
    from src.database import get_connection
except ImportError:
    from database import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent

MIN_COMPETITIVE_PCT = 60.0
TARGET_COMPETITIVE_PCT = 65.0


def get_available_positions(min_postings: int = 5) -> list[dict[str, str]]:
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
    Dynamically compute appearance %, ROI scores (appearance / log2(effort + 1)),
    and weighted fit deltas (+Δ% fit) from Supabase tables.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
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

        enriched = []
        primary_count = 0
        for row in rows:
            app_target = row["mention_count"] / total_postings
            effort = max(1, int(row["effort_hours"] or 10))
            skill_weight = app_target * math.log2(effort + 1)
            if app_target >= 0.10:
                primary_count += 1
            enriched.append((row, app_target, effort, skill_weight))

        denom_cutoff = 0.10 if primary_count >= 4 else 0.05
        total_role_weight = sum(
            skill_weight
            for _, app_target, _, skill_weight in enriched
            if app_target >= denom_cutoff
        )

        ranked = []
        already_known = set(matched_skill_ids)

        for row, app_target, effort, skill_weight in enriched:
            sid = row["skill_slug"]
            if sid in already_known:
                continue

            if app_target < min_appearance:
                continue

            roi_score = app_target / math.log2(effort + 1)
            fit_delta_pct = round((skill_weight / total_role_weight) * 100, 1) if total_role_weight > 0 else 0.0

            ranked.append({
                "id": sid,
                "display_name": row["display_name"],
                "category": row["category"],
                "effort_hours": effort,
                "appearance_pct": round(app_target * 100, 1),
                "roi_score": round(roi_score, 4),
                "fit_delta_pct": fit_delta_pct,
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
    Practical Competitive Readiness Model:
    1. Computes Demand x Depth Weighted Fit %: sum(appearance * log2(effort + 1)).
    2. Calculates minimum WHOLE-skill hours needed to enter the 60%-65% competitive band
       (using Top-5 >=10% appearance first sorted by fit_delta / effort, then overflow;
       skips skills once >=60% if the next skill would overshoot 65%).
    3. Ranks roles by lowest hours to reach 60%-65% competitive fit.
    """
    if not available_roles:
        return []

    role_slugs = [role["slug"] for role in available_roles]
    skills_by_role: dict[str, list[dict[str, Any]]] = {slug: [] for slug in role_slugs}

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH role_totals AS (
                    SELECT pos.id AS position_id, pos.slug AS role_slug, COUNT(*) AS total_postings
                    FROM postings p
                    JOIN positions pos ON p.position_id = pos.id
                    WHERE pos.slug = ANY(%s)
                    GROUP BY pos.id, pos.slug
                )
                SELECT
                    rt.role_slug,
                    rt.total_postings,
                    s.slug AS skill_slug,
                    s.effort_hours,
                    COUNT(DISTINCT ps.posting_id) AS mention_count
                FROM role_totals rt
                JOIN postings p ON p.position_id = rt.position_id
                JOIN posting_skills ps ON ps.posting_id = p.id
                JOIN skills s ON s.id = ps.skill_id
                GROUP BY
                    rt.role_slug,
                    rt.total_postings,
                    s.id,
                    s.slug,
                    s.effort_hours
                """,
                (role_slugs,),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    for row in rows:
        total_postings = row["total_postings"]
        if not total_postings:
            continue
        app_target = row["mention_count"] / total_postings
        if app_target < 0.05:
            continue
        effort = max(1, int(row["effort_hours"] or 10))
        roi_score = round(app_target / math.log2(effort + 1), 4)
        skills_by_role[row["role_slug"]].append({
            "id": row["skill_slug"],
            "effort_hours": effort,
            "app_target": app_target,
            "appearance_pct": round(app_target * 100, 1),
            "roi_score": roi_score,
        })

    already_known = set(matched_skill_ids)
    role_scores = []

    for role in available_roles:
        slug = role["slug"]
        all_role_skills = skills_by_role.get(slug, [])
        all_role_skills.sort(key=lambda item: item["roi_score"], reverse=True)

        primary_skills = [s for s in all_role_skills if s["app_target"] >= 0.10]
        ranked_skills = primary_skills if len(primary_skills) >= 4 else all_role_skills

        if not ranked_skills or len(ranked_skills) < 4:
            continue

        total_weight = 0.0
        weight_owned = 0.0
        missing_primary = []   # >= 10% appearance (already sorted by roi_score desc)
        missing_fallback = []  # 5% - 9.9% appearance

        for s in ranked_skills:
            weight = (s["appearance_pct"] / 100.0) * math.log2(s["effort_hours"] + 1)
            total_weight += weight
            if s["id"] in already_known:
                weight_owned += weight
            else:
                if s["appearance_pct"] >= 10.0:
                    missing_primary.append((s["effort_hours"], weight))
                else:
                    missing_fallback.append((s["effort_hours"], weight))

        if total_weight == 0:
            continue

        raw_pct = (weight_owned / total_weight) * 100.0
        match_pct = round(raw_pct, 1)

        hours_to_competitive = 0
        if raw_pct < MIN_COMPETITIVE_PCT:
            top_5_pool = missing_primary[:5] if len(missing_primary) >= 5 else (missing_primary + missing_fallback)[:5]
            overflow_pool = missing_primary[5:] + missing_fallback if len(missing_primary) >= 5 else (missing_primary + missing_fallback)[5:]

            def sort_by_eff(pool):
                items = []
                for effort_h, w in pool:
                    delta_pct = (w / total_weight) * 100.0
                    if delta_pct > 0:
                        items.append((delta_pct / effort_h, effort_h, delta_pct))
                items.sort(key=lambda item: item[0], reverse=True)
                return items

            running_pct = raw_pct
            for pool in (sort_by_eff(top_5_pool), sort_by_eff(overflow_pool)):
                for _, effort_h, delta_pct in pool:
                    if running_pct >= TARGET_COMPETITIVE_PCT:
                        break
                    if running_pct >= MIN_COMPETITIVE_PCT and (running_pct + delta_pct) > TARGET_COMPETITIVE_PCT:
                        continue
                    hours_to_competitive += effort_h
                    running_pct += delta_pct
                if running_pct >= MIN_COMPETITIVE_PCT:
                    break

        role_scores.append({
            "slug": slug,
            "display_name": role["display_name"],
            "match_pct": match_pct,
            "hours_to_competitive": hours_to_competitive,
        })

    role_scores.sort(key=lambda r: (-r["match_pct"], r["hours_to_competitive"]))
    return role_scores