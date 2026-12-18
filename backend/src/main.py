import io
import pdfplumber
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.database import init_db, log_run, save_feedback
from src.project_gen import generate_projects_for_skills
from src.resume_parser import analyze_resume_with_llm, find_skill_gaps
from src.roi_engine import load_data, BASE_DIR

# Initialize SQLite tables and load static data once when the server boots
init_db()
POSTINGS, TAXONOMY = load_data()
VALID_ROLES = {"tech_pm", "swe"}

app = FastAPI(title="Co-op Skill ROI Analyzer API", version="1.0.0")

# Allow local web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SingleProjectRequest(BaseModel):
    """Input JSON shape when generating a project for a backup skill (#4+)."""
    skill: dict
    target_role: str
    inferred_interests: list[str]
    matched_skill_ids: list[str]
    dismissed_skill_id: str | None = None
    run_id: int | None = None


class FeedbackRequest(BaseModel):
    """Input JSON shape for Thumbs Up / Thumbs Down feedback."""
    run_id: int | None = None
    rating: int  # 1 for thumbs up, -1 for thumbs down
    comment: str | None = None


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    """Read PDF text directly from uploaded bytes in memory (no temp files saved)."""
    pages_text = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        raise ValueError(
            "Could not extract text from this PDF (it may be an image-only scan)."
        )
    return full_text


@app.get("/health")
def health_check():
    """Simple check to confirm the API server is running."""
    return {"status": "ok", "postings_loaded": len(POSTINGS), "skills_loaded": len(TAXONOMY)}


@app.post("/api/analyze")
def analyze_resume(
    file: UploadFile = File(...),
    target_role: str = Form(...),
):
    """
    Main endpoint: accepts a PDF resume + target_role, returns Top 3 missing
    high-ROI skills with custom project plans, plus backup skills (#4-#6).
    """
    if target_role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="Invalid target_role. Use 'tech_pm' or 'swe'.")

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
        analysis = analyze_resume_with_llm(resume_text, TAXONOMY)
        gaps = find_skill_gaps(
            target_role, analysis["matched_skill_ids"], POSTINGS, TAXONOMY
        )

        top_3 = gaps[:3]
        backup_skills = gaps[3:6]  # Held in reserve for "I already know this"

        recommendations = generate_projects_for_skills(
            skills=top_3,
            target_role=target_role,
            inferred_interests=analysis["inferred_interests"],
            matched_skill_ids=analysis["matched_skill_ids"],
        )
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"AI analysis error: {str(err)}")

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
    """
    Powers the 'I already know this' button: logs the dismissed skill and
    generates a project plan for the replacement backup skill.
    """
    if payload.target_role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail="Invalid target_role.")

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
    """Save Thumbs Up / Thumbs Down feedback from the results page."""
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