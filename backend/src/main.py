import io
import math
from pathlib import Path
import pdfplumber
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.database import init_db, log_run, save_feedback, get_connection
from src.project_gen import generate_projects_for_skills
from src.resume_parser import analyze_resume_with_llm
from src.roi_engine import get_available_positions, rank_skills_for_role, calculate_role_readiness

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


class SingleProjectRequest(BaseModel):
    skill: dict
    target_role: str
    inferred_interests: list[str]
    matched_skill_ids: list[str]
    dismissed_skill_id: str | None = None
    run_id: int | None = None


class FeedbackRequest(BaseModel):
    run_id: int | None = None
    rating: int
    comment: str | None = None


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
    If multiple roles are passed, averages Appearance % equally across all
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
                }
            skill_totals[sid]["app_sum"] += s["appearance_pct"]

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
        })

    combined.sort(key=lambda item: item["roi_score"], reverse=True)
    return combined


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
    file: UploadFile = File(...),
    target_roles: str | None = Form(None),  # Comma-separated slugs; auto-picks best fit if empty
):
    """v2.1 Endpoint: Analyzes resume, ranks roles by readiness, returns single or combined gaps."""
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

        # 1. AI Resume Parsing
        analysis = analyze_resume_with_llm(resume_text, taxonomy)

        # 2. Calculate Role Readiness across ALL available roles
        available_positions = get_available_positions(min_postings=5)
        readiness_radar = calculate_role_readiness(available_positions, analysis["matched_skill_ids"])

        if not readiness_radar:
            raise HTTPException(status_code=400, detail="No positions meet the minimum posting threshold.")

        # Parse comma-separated checked roles, or default to #1 best fit
        if target_roles and target_roles.strip():
            selected_roles = [r.strip() for r in target_roles.split(",") if r.strip()]
        else:
            selected_roles = [readiness_radar[0]["slug"]]

        pos_names = {p["slug"]: p["display_name"] for p in available_positions}
        role_label = " + ".join(pos_names.get(s, s) for s in selected_roles)

        # 3. Single or Combined ROI Gaps
        gaps = compute_combined_gaps(selected_roles, analysis["matched_skill_ids"])
        top_3 = gaps[:3]
        backup_skills = gaps[3:6]

        # 4. AI Project Generation
        recommendations = generate_projects_for_skills(
            skills=top_3,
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
        top_3_skill_ids=[s["id"] for s in top_3],
    )

    matched_skills = [
        {"id": sid, "display_name": slug_to_name.get(sid, sid)}
        for sid in analysis["matched_skill_ids"]
    ]

    return {
        "run_id": run_id,
        "selected_roles": selected_roles,
        "selected_role_label": role_label,
        "readiness_radar": readiness_radar,
        "matched_skill_ids": analysis["matched_skill_ids"],
        "matched_skills": matched_skills,
        "inferred_interests": analysis["inferred_interests"],
        "recommendations": recommendations,
        "backup_skills": backup_skills,
    }


@app.post("/api/role-gaps")
def get_role_gaps(payload: RoleGapsRequest):
    """Load single or combined role gaps & projects without re-parsing the PDF."""
    try:
        available_positions = get_available_positions(min_postings=5)
        pos_names = {p["slug"]: p["display_name"] for p in available_positions}
        role_label = " + ".join(pos_names.get(s, s) for s in payload.target_roles)

        gaps = compute_combined_gaps(payload.target_roles, payload.matched_skill_ids)
        top_3 = gaps[:3]
        backup_skills = gaps[3:6]

        recommendations = generate_projects_for_skills(
            skills=top_3,
            target_role=role_label,
            inferred_interests=payload.inferred_interests,
            matched_skill_ids=payload.matched_skill_ids,
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Role switch error: {str(err)}")

    run_id = log_run(
        target_role=",".join(payload.target_roles),
        matched_count=len(payload.matched_skill_ids),
        top_3_skill_ids=[s["id"] for s in top_3],
    )

    return {
        "run_id": run_id,
        "selected_roles": payload.target_roles,
        "selected_role_label": role_label,
        "recommendations": recommendations,
        "backup_skills": backup_skills,
    }


@app.post("/api/generate-project")
def generate_backup_project(payload: SingleProjectRequest):
    if payload.dismissed_skill_id:
        save_feedback(
            run_id=payload.run_id,
            dismissed_skill_id=payload.dismissed_skill_id,
        )

    try:
        generated = generate_projects_for_skills(
            skills=[payload.skill],
            target_role=payload.target_role,
            inferred_interests=payload.inferred_interests,
            matched_skill_ids=payload.matched_skill_ids,
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"AI generation error: {str(err)}")

    return generated[0]


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest):
    if payload.rating not in (1, -1):
        raise HTTPException(status_code=400, detail="rating must be 1 or -1.")

    save_feedback(
        run_id=payload.run_id,
        rating=payload.rating,
        comment=payload.comment,
    )
    return {"status": "saved"}


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "static" / "index.html")