import io
import pdfplumber
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.database import init_db, log_run, save_feedback, get_connection
from src.project_gen import generate_projects_for_skills
from src.resume_parser import analyze_resume_with_llm
from src.roi_engine import get_available_positions, rank_skills_for_role, BASE_DIR

# Initialize SQLite fallback tables if local
init_db()

app = FastAPI(title="Co-op Skill ROI Analyzer API", version="2.0.0")

# Allow local and production web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SingleProjectRequest(BaseModel):
    skill: dict
    target_role: str
    inferred_interests: list[str]
    matched_skill_ids: list[str]
    dismissed_skill_id: str | None = None
    run_id: int | None = None


class FeedbackRequest(BaseModel):
    run_id: int | None = None
    rating: int  # 1 for thumbs up, -1 for thumbs down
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


@app.get("/health")
def health_check():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/api/positions")
def get_positions():
    """NEW v2 Endpoint: Dynamically fetch all available job positions from Supabase."""
    try:
        positions = get_available_positions()
        return {"positions": positions}
    except Exception as err:
        raise HTTPException(status_code=500, detail=str(err))


@app.post("/api/analyze")
def analyze_resume(
    file: UploadFile = File(...),
    target_role: str = Form(...),
):
    """v2 Endpoint: Analyzes resume against live Supabase postings and skills."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    try:
        pdf_bytes = file.file.read()
        resume_text = extract_text_from_bytes(pdf_bytes)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to read PDF file.")

    try:
        # Fetch dynamic skill taxonomy directly from Supabase for the LLM matcher
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT slug, display_name, category, effort_hours FROM skills")
                taxonomy = [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

        # 1. AI Resume Parsing
        analysis = analyze_resume_with_llm(resume_text, taxonomy)
        
        # 2. Dynamic ROI Engine Query on Supabase
        gaps = rank_skills_for_role(
            target_role_slug=target_role,
            matched_skill_ids=analysis["matched_skill_ids"],
        )

        top_3 = gaps[:3]
        backup_skills = gaps[3:6]

        # 3. AI Project Generation
        recommendations = generate_projects_for_skills(
            skills=top_3,
            target_role=target_role,
            inferred_interests=analysis["inferred_interests"],
            matched_skill_ids=analysis["matched_skill_ids"],
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"AI analysis error: {str(err)}")

    # 4. Telemetry Logging
    run_id = log_run(
        target_role=target_role,
        matched_count=len(analysis["matched_skill_ids"]),
        top_3_skill_ids=[s["id"] for s in top_3],
    )

    return {
        "run_id": run_id,
        "target_role": target_role,
        "matched_skill_ids": analysis["matched_skill_ids"],
        "inferred_interests": analysis["inferred_interests"],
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


# Mount static assets and serve index.html at root
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

@app.get("/")
def serve_home():
    return FileResponse(BASE_DIR / "static" / "index.html")