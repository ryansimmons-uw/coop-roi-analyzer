import io
import math
from pathlib import Path
import pdfplumber
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.database import init_db, log_run, save_feedback, log_event, get_connection, register_visitor, get_user_count
from src.project_gen import generate_unified_project, build_youtube_search_url
from src.resume_parser import analyze_resume_with_llm
from src.roi_engine import (
    get_available_positions,
    rank_skills_for_role,
    calculate_role_readiness,
    MIN_COMPETITIVE_PCT,
    TARGET_COMPETITIVE_PCT,
)

BASE_DIR = Path(__file__).resolve().parent.parent

init_db()

app = FastAPI(title="Co-op Skill ROI Analyzer API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RoleGapsRequest(BaseModel):
    target_roles: list[str]
    matched_skill_ids: list[str]
    inferred_interests: list[str]
    readiness_radar: list[dict] | None = None
    defer_project: bool = False


class UnifiedProjectRequest(BaseModel):
    skills: list[dict]
    target_role: str
    inferred_interests: list[str]
    matched_skill_ids: list[str]
    run_id: int | None = None
    role_slug: str | None = None
    projected_fit_pct: float | None = None
    auto_triggered: bool = False


class DismissSkillRequest(BaseModel):
    run_id: int | None = None
    role_slug: str | None = None
    selected_roles: list[str] = []
    matched_skill_ids: list[str] = []
    dismissed_skill_id: str
    rank: int | None = None


class EventRequest(BaseModel):
    event_name: str
    run_id: int | None = None
    role_slug: str | None = None
    skill_id: str | None = None
    metadata: dict | None = None


class FeedbackRequest(BaseModel):
    run_id: int | None = None
    rating: int
    comment: str | None = None


class VisitRequest(BaseModel):
    visitor_id: str


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    pages_text = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError("Could not extract text from this PDF (image-only scan?).")
    return full_text


def compute_combined_gaps(
    target_role_slugs: list[str],
    matched_skill_ids: list[str],
    min_appearance: float = 0.10,
) -> list[dict]:
    """
    If 1 role is passed, returns exact single-role ROI gaps.
    If multiple roles are passed, averages Appearance % and Fit Delta % equally across all
    checked roles so overlapping high-ROI skills rise to the top.
    """
    if len(target_role_slugs) == 1:
        return rank_skills_for_role(
            target_role_slug=target_role_slugs[0],
            matched_skill_ids=matched_skill_ids,
            min_appearance=min_appearance,
        )

    skill_totals: dict[str, dict] = {}
    num_roles = len(target_role_slugs)

    for slug in target_role_slugs:
        role_skills = rank_skills_for_role(
            target_role_slug=slug,
            matched_skill_ids=matched_skill_ids,
            min_appearance=0.0,
        )
        for s in role_skills:
            sid = s["id"]
            if sid not in skill_totals:
                skill_totals[sid] = {
                    "id": sid,
                    "display_name": s["display_name"],
                    "category": s["category"],
                    "effort_hours": s["effort_hours"],
                    "app_sum": 0.0,
                    "delta_sum": 0.0,
                }
            skill_totals[sid]["app_sum"] += s["appearance_pct"]
            skill_totals[sid]["delta_sum"] += s["fit_delta_pct"]

    combined = []
    for sid, info in skill_totals.items():
        avg_app_pct = info["app_sum"] / num_roles
        if (avg_app_pct / 100.0) < min_appearance:
            continue

        effort = info["effort_hours"]
        roi_score = (avg_app_pct / 100.0) / math.log2(effort + 1)

        combined.append({
            "id": sid,
            "display_name": info["display_name"],
            "category": info["category"],
            "effort_hours": effort,
            "appearance_pct": round(avg_app_pct, 1),
            "roi_score": round(roi_score, 4),
            "fit_delta_pct": round(info["delta_sum"] / num_roles, 1),
        })

    combined.sort(key=lambda item: item["roi_score"], reverse=True)
    return combined


def _compute_current_fit_pct(selected_roles: list[str], readiness_radar: list[dict]) -> float:
    fit_map = {r["slug"]: r["match_pct"] for r in readiness_radar}
    vals = [fit_map[s] for s in selected_roles if s in fit_map]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 1)


def _attach_youtube_urls(skills: list[dict], role_label: str) -> list[dict]:
    return [
        {**s, "youtube_url": build_youtube_search_url(s["display_name"], role_label)}
        for s in skills
    ]


def _select_skills_to_target(
    skills: list[dict],
    current_fit_pct: float,
    target_pct: float = TARGET_COMPETITIVE_PCT,
    min_pct: float = MIN_COMPETITIVE_PCT,
    max_skills: int = 3,
) -> list[dict]:
    """
    Pick up to `max_skills` from the displayed skills representing the fastest path
    to the 60%-65% competitive band (ordered by fit_delta_pct / effort_hours),
    skipping skills once >= 60% if the next skill would overshoot 65%.
    """
    if not skills:
        return []

    by_efficiency = sorted(
        skills,
        key=lambda s: (s.get("fit_delta_pct", 0.0) / max(1, int(s.get("effort_hours") or 1))),
        reverse=True,
    )

    if current_fit_pct >= min_pct:
        return by_efficiency[:2]

    chosen_ids = set()
    running_fit = current_fit_pct
    for s in by_efficiency:
        if len(chosen_ids) >= max_skills or running_fit >= target_pct:
            break
        delta = s.get("fit_delta_pct", 0.0)
        if running_fit >= min_pct and (running_fit + delta) > target_pct:
            continue
        chosen_ids.add(s["id"])
        running_fit += delta

    return [s for s in skills if s["id"] in chosen_ids]


def _get_gaps_and_backups(
    selected_roles: list[str],
    matched_skill_ids: list[str],
    role_label: str,
) -> tuple[list[dict], list[dict]]:
    """Keep Top 5 at >=10% appearance when available, and fill backups down to >=5%."""
    primary_gaps = compute_combined_gaps(selected_roles, matched_skill_ids, min_appearance=0.10)
    all_gaps = compute_combined_gaps(selected_roles, matched_skill_ids, min_appearance=0.05)

    top_5_raw = primary_gaps[:5] if len(primary_gaps) >= 5 else all_gaps[:5]
    top_5_ids = {s["id"] for s in top_5_raw}

    backup_raw = [s for s in primary_gaps[5:] if s["id"] not in top_5_ids]
    if len(backup_raw) < 5:
        seen = top_5_ids | {s["id"] for s in backup_raw}
        backup_raw.extend([s for s in all_gaps if s["id"] not in seen])

    return (
        _attach_youtube_urls(top_5_raw, role_label),
        _attach_youtube_urls(backup_raw[:10], role_label),
    )


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/api/positions")
def get_positions():
    """Dynamically fetch all available job positions from Supabase."""
    try:
        positions = get_available_positions()
        return {"positions": positions}
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/analyze")
def analyze_resume(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target_roles: str | None = Form(None),  # Comma-separated slugs; auto-picks best fit if empty
    defer_project: bool = Form(False),
):
    """Analyzes resume, ranks roles by fastest path to 60-65%, returns top 5 gaps + 1 unified project."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    try:
        pdf_bytes = file.file.read()
        resume_text = extract_text_from_bytes(pdf_bytes)
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"PDF read error: {str(err)}")

    try:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT slug, display_name, category, effort_hours FROM skills")
                taxonomy = [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

        if not taxonomy:
            raise HTTPException(status_code=400, detail="No skills found in database.")

        slug_to_name = {row["slug"]: row["display_name"] for row in taxonomy}

        analysis = analyze_resume_with_llm(resume_text, taxonomy)

        available_positions = get_available_positions(min_postings=5)
        readiness_radar = calculate_role_readiness(available_positions, analysis["matched_skill_ids"])

        if not readiness_radar:
            raise HTTPException(status_code=400, detail="No positions meet the minimum posting threshold.")

        if target_roles and target_roles.strip():
            selected_roles = [r.strip() for r in target_roles.split(",") if r.strip()]
        else:
            selected_roles = [readiness_radar[0]["slug"]]

        pos_names = {p["slug"]: p["display_name"] for p in available_positions}
        role_label = " + ".join(pos_names.get(s, s) for s in selected_roles)
        current_fit_pct = _compute_current_fit_pct(selected_roles, readiness_radar)

        top_5, backup_skills = _get_gaps_and_backups(selected_roles, analysis["matched_skill_ids"], role_label)
        default_project_skills = _select_skills_to_target(top_5, current_fit_pct)

        unified_project = None if defer_project else generate_unified_project(
            skills=default_project_skills,
            target_role=role_label,
            inferred_interests=analysis["inferred_interests"],
            matched_skill_ids=analysis["matched_skill_ids"],
        )
    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"AI analysis error: {str(err)}")

    run_id = log_run(
        target_role=",".join(selected_roles),
        matched_count=len(analysis["matched_skill_ids"]),
        top_3_skill_ids=[s["id"] for s in default_project_skills],
    )
    background_tasks.add_task(
        log_event,
        event_name="resume_analyzed",
        run_id=run_id,
        role_slug=",".join(selected_roles),
        metadata={
            "matched_count": len(analysis["matched_skill_ids"]),
            "current_fit_pct": current_fit_pct,
            "auto_picked_role": not bool(target_roles and target_roles.strip()),
        },
    )

    matched_skills = [
        {"id": sid, "display_name": slug_to_name.get(sid, sid)}
        for sid in analysis["matched_skill_ids"]
    ]

    return {
        "run_id": run_id,
        "selected_roles": selected_roles,
        "selected_role_label": role_label,
        "current_fit_pct": current_fit_pct,
        "readiness_radar": readiness_radar,
        "matched_skill_ids": analysis["matched_skill_ids"],
        "matched_skills": matched_skills,
        "inferred_interests": analysis["inferred_interests"],
        "skills": top_5,
        "backup_skills": backup_skills,
        "unified_project": unified_project,
        "project_skill_ids": [s["id"] for s in default_project_skills],
    }


@app.post("/api/role-gaps")
def get_role_gaps(payload: RoleGapsRequest):
    """Load single or combined role gaps & unified project without re-parsing the PDF."""
    try:
        available_positions = get_available_positions(min_postings=5)
        pos_names = {p["slug"]: p["display_name"] for p in available_positions}
        role_label = " + ".join(pos_names.get(s, s) for s in payload.target_roles)

        radar = payload.readiness_radar or calculate_role_readiness(available_positions, payload.matched_skill_ids)
        current_fit_pct = _compute_current_fit_pct(payload.target_roles, radar)

        top_5, backup_skills = _get_gaps_and_backups(payload.target_roles, payload.matched_skill_ids, role_label)
        default_project_skills = _select_skills_to_target(top_5, current_fit_pct)

        unified_project = None if payload.defer_project else generate_unified_project(
            skills=default_project_skills,
            target_role=role_label,
            inferred_interests=payload.inferred_interests,
            matched_skill_ids=payload.matched_skill_ids,
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Role switch error: {str(err)}")

    run_id = log_run(
        target_role=",".join(payload.target_roles),
        matched_count=len(payload.matched_skill_ids),
        top_3_skill_ids=[s["id"] for s in default_project_skills],
    )

    return {
        "run_id": run_id,
        "selected_roles": payload.target_roles,
        "selected_role_label": role_label,
        "current_fit_pct": current_fit_pct,
        "skills": top_5,
        "backup_skills": backup_skills,
        "unified_project": unified_project,
        "project_skill_ids": [s["id"] for s in default_project_skills],
    }


@app.post("/api/unified-project")
def regenerate_unified_project(payload: UnifiedProjectRequest, background_tasks: BackgroundTasks):
    """Regenerate the 1 unified project for user-checked skills."""
    if not payload.skills:
        raise HTTPException(status_code=400, detail="Select at least one skill.")

    try:
        project = generate_unified_project(
            skills=payload.skills,
            target_role=payload.target_role,
            inferred_interests=payload.inferred_interests,
            matched_skill_ids=payload.matched_skill_ids,
        )
        total_hours = sum(int(s.get("effort_hours") or 0) for s in payload.skills)
        if not payload.auto_triggered:
            background_tasks.add_task(
                log_event,
                event_name="project_regenerated",
                run_id=payload.run_id,
                role_slug=payload.role_slug,
                metadata={
                    "selected_skill_ids": [s["id"] for s in payload.skills],
                    "total_hours": total_hours,
                    "projected_fit_pct": payload.projected_fit_pct,
                },
            )
        return {
            "unified_project": project,
            "project_skill_ids": [s["id"] for s in payload.skills],
        }
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"AI generation error: {str(err)}")


@app.post("/api/dismiss-skill")
def dismiss_skill(payload: DismissSkillRequest, background_tasks: BackgroundTasks):
    """Log 'I already know this', add skill to matched list, and recompute role readiness."""
    background_tasks.add_task(
        save_feedback,
        run_id=payload.run_id,
        dismissed_skill_id=payload.dismissed_skill_id,
    )
    background_tasks.add_task(
        log_event,
        event_name="skill_dismissed",
        run_id=payload.run_id,
        role_slug=payload.role_slug,
        skill_id=payload.dismissed_skill_id,
        metadata={"rank": payload.rank},
    )

    available_positions = get_available_positions(min_postings=5)
    readiness_radar = calculate_role_readiness(available_positions, payload.matched_skill_ids)
    current_fit_pct = _compute_current_fit_pct(payload.selected_roles, readiness_radar)

    return {
        "status": "ok",
        "readiness_radar": readiness_radar,
        "current_fit_pct": current_fit_pct,
    }


@app.post("/api/event")
def track_kpi_event(payload: EventRequest, background_tasks: BackgroundTasks):
    """Record client-side KPI button/interaction events."""
    background_tasks.add_task(
        log_event,
        event_name=payload.event_name,
        run_id=payload.run_id,
        role_slug=payload.role_slug,
        skill_id=payload.skill_id,
        metadata=payload.metadata,
    )
    return {"status": "ok"}


@app.post("/api/visit")
def track_visit(payload: VisitRequest, background_tasks: BackgroundTasks):
    """Register a unique anonymous visitor."""
    vid = payload.visitor_id.strip()
    if not vid:
        raise HTTPException(status_code=400, detail="visitor_id is required.")
    background_tasks.add_task(register_visitor, vid[:128])
    return {"status": "ok"}


@app.get("/api/user-count")
def user_count():
    """Return total number of unique registered visitors."""
    return {"unique_users": get_user_count()}


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest, background_tasks: BackgroundTasks):
    if payload.rating not in (1, -1):
        raise HTTPException(status_code=400, detail="rating must be 1 or -1.")

    save_feedback(
        run_id=payload.run_id,
        rating=payload.rating,
        comment=payload.comment,
    )
    background_tasks.add_task(
        log_event,
        event_name="feedback_submitted",
        run_id=payload.run_id,
        metadata={"rating": payload.rating},
    )
    return {"status": "saved"}


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "static" / "index.html")