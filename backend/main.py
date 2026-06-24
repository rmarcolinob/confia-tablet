from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from typing import Optional
import shutil
import uuid
import json
from datetime import datetime

from confia_bridge import run_existing_confia_for_tablet_submission
from transcription_bridge import transcribe_tablet_submission
from confia_experimental_bridge import (
    run_existing_confia_experimental_for_tablet_submission,
)


app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

SUBMISSIONS_FILE = Path("submissions.json")

if not SUBMISSIONS_FILE.exists():
    SUBMISSIONS_FILE.write_text("[]", encoding="utf-8")


# Para teste local, tablet e Mac na mesma rede.
# Depois podemos restringir os domínios.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


def read_submissions():
    with open(SUBMISSIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def write_submissions(submissions):
    with open(SUBMISSIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(submissions, f, ensure_ascii=False, indent=2)


@app.get("/")
def home():
    return {"message": "Backend do ConfIA Tablet funcionando."}


@app.post("/api/submissions")
async def create_submission(
    student_code: str = Form(...),
    problem_id: str = Form(...),
    file_a: Optional[UploadFile] = File(None),
    file_b: Optional[UploadFile] = File(None),
    file_c: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
):
    submission_id = str(uuid.uuid4())

    image_urls = {}
    image_paths = {}

    def save_uploaded_file(uploaded_file: Optional[UploadFile], item_label: str):
        if uploaded_file is None:
            return None, None

        filename = f"{submission_id}_{item_label}.png"
        file_path = UPLOAD_DIR / filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(uploaded_file.file, buffer)

        return f"/uploads/{filename}", str(file_path)

    # Novo formato: uma imagem por item
    image_url_a, image_path_a = save_uploaded_file(file_a, "a")
    image_url_b, image_path_b = save_uploaded_file(file_b, "b")
    image_url_c, image_path_c = save_uploaded_file(file_c, "c")

    if image_url_a:
        image_urls["a"] = image_url_a
        image_paths["a"] = image_path_a

    if image_url_b:
        image_urls["b"] = image_url_b
        image_paths["b"] = image_path_b

    if image_url_c:
        image_urls["c"] = image_url_c
        image_paths["c"] = image_path_c

    # Compatibilidade com o formato antigo: imagem única
    old_image_url = None
    old_image_path = None

    if file is not None and not image_urls:
        filename = f"{submission_id}.png"
        file_path = UPLOAD_DIR / filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        old_image_url = f"/uploads/{filename}"
        old_image_path = str(file_path)

    submission = {
        "id": submission_id,
        "student_code": student_code,
        "problem_id": problem_id,

        # Novo formato
        "image_urls": image_urls,
        "image_paths": image_paths,

        # Compatibilidade com submissões antigas
        "image_url": old_image_url or image_urls.get("a"),
        "image_path": old_image_path or image_paths.get("a"),

        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "submitted",

        "solution_by_item": {
            "a": "",
            "b": "",
            "c": "",
        },

        # Transcrição
        "transcription": None,
        "transcription_status": "not_run",
        "transcription_ran_at": None,
        "transcription_error": None,

        # Resultado do ConfIA Auditor
        "confia_status": "not_run",
        "confia_score": None,
        "verified_claims": [],
        "missing_steps": [],
        "confia_feedback": None,
        "claims_extracted": [],
        "auditor_status": None,
        "confia_ran_at": None,
        "_lean_used": False,
        "_raw_confia_output": None,

        # Resultado do ConfIA Experimental
        "experimental_status": "not_run",
        "experimental_result": None,
        "experimental_ran_at": None,
        "experimental_error": None,

        # Revisão humana
        "teacher_score": None,
        "teacher_comment": None,
        "reviewed_at": None,
    }

    submissions = read_submissions()
    submissions.append(submission)
    write_submissions(submissions)

    return {
        "ok": True,
        "submission": submission,
        "message": "Solução recebida com sucesso.",
    }


@app.get("/api/submissions")
def list_submissions():
    submissions = read_submissions()
    submissions = list(reversed(submissions))
    return submissions


@app.get("/api/submissions/{submission_id}")
def get_submission(submission_id: str):
    submissions = read_submissions()

    for submission in submissions:
        if submission["id"] == submission_id:
            return submission

    return {"error": "Submissão não encontrada."}


@app.post("/api/submissions/{submission_id}/solution-text")
async def save_solution_text(
    submission_id: str,
    item_a: str = Form(""),
    item_b: str = Form(""),
    item_c: str = Form(""),
):
    submissions = read_submissions()

    for submission in submissions:
        if submission["id"] == submission_id:
            submission["solution_by_item"] = {
                "a": item_a,
                "b": item_b,
                "c": item_c,
            }

            submission["transcription"] = (
                f"Item a:\n{item_a}\n\n"
                f"Item b:\n{item_b}\n\n"
                f"Item c:\n{item_c}"
            )

            submission["transcription_status"] = "manual"
            submission["transcription_ran_at"] = datetime.now().isoformat(
                timespec="seconds"
            )
            submission["transcription_error"] = None

            write_submissions(submissions)

            return {
                "ok": True,
                "submission": submission,
                "message": "Transcrição salva com sucesso.",
            }

    return {
        "ok": False,
        "error": "Submissão não encontrada.",
    }


@app.post("/api/submissions/{submission_id}/auto-transcribe")
async def auto_transcribe_submission(submission_id: str):
    submissions = read_submissions()

    for submission in submissions:
        if submission["id"] == submission_id:
            image_paths = submission.get("image_paths", {})

            image_path = submission.get("image_path")

            if not image_path:
                image_url = submission.get("image_url", "")
                image_path = image_url.lstrip("/") if image_url else None

            try:
                solution_by_item = transcribe_tablet_submission(
                    problem_id=submission["problem_id"],
                    image_paths=image_paths,
                    image_path=image_path,
                )

                submission["solution_by_item"] = solution_by_item

                submission["transcription"] = (
                    f"Item a:\n{solution_by_item.get('a', '')}\n\n"
                    f"Item b:\n{solution_by_item.get('b', '')}\n\n"
                    f"Item c:\n{solution_by_item.get('c', '')}"
                )

                submission["transcription_status"] = "completed"
                submission["transcription_ran_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )
                submission["transcription_error"] = None

                write_submissions(submissions)

                return {
                    "ok": True,
                    "submission": submission,
                    "message": "Transcrição automática concluída.",
                }

            except Exception as e:
                submission["transcription_status"] = "error"
                submission["transcription_error"] = str(e)

                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": str(e),
                    "submission": submission,
                }

    return {
        "ok": False,
        "error": "Submissão não encontrada.",
    }


@app.post("/api/submissions/{submission_id}/run-confia")
async def run_confia(submission_id: str):
    submissions = read_submissions()

    for submission in submissions:
        if submission["id"] == submission_id:
            solution_by_item = submission.get("solution_by_item", {})

            if not solution_by_item:
                submission["confia_status"] = "error"
                submission["confia_feedback"] = (
                    "A submissão ainda não possui transcrição textual por item. "
                    "O auditor atual recebe texto nos itens a, b, c."
                )
                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": "TRANSCRIPTION_REQUIRED",
                    "submission": submission,
                }

            if not any(str(value).strip() for value in solution_by_item.values()):
                submission["confia_status"] = "error"
                submission["confia_feedback"] = (
                    "A transcrição está vazia. Preencha pelo menos um dos itens "
                    "antes de executar o ConfIA."
                )
                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": "EMPTY_TRANSCRIPTION",
                    "submission": submission,
                }

            try:
                result = run_existing_confia_for_tablet_submission(
                    problem_id=submission["problem_id"],
                    solution_by_item=solution_by_item,
                )

                submission["confia_status"] = result.get("confia_status")
                submission["confia_score"] = result.get("confia_score")
                submission["verified_claims"] = result.get("verified_claims", [])
                submission["missing_steps"] = result.get("missing_steps", [])
                submission["confia_feedback"] = result.get("confia_feedback")
                submission["claims_extracted"] = result.get("claims_extracted", {})
                submission["auditor_status"] = result.get("auditor_status")
                submission["_lean_used"] = result.get("_lean_used", False)
                submission["_raw_confia_output"] = result.get("_raw_confia_output")

                submission["confia_ran_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )

                write_submissions(submissions)

                return {
                    "ok": True,
                    "submission": submission,
                    "message": "ConfIA executado com o auditor existente.",
                }

            except Exception as e:
                submission["confia_status"] = "error"
                submission["confia_feedback"] = (
                    "Erro ao executar o auditor ConfIA existente. "
                    f"Detalhe técnico: {str(e)}"
                )
                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": str(e),
                    "submission": submission,
                }

    return {
        "ok": False,
        "error": "Submissão não encontrada.",
    }


@app.post("/api/submissions/{submission_id}/run-experimental")
async def run_experimental(submission_id: str):
    submissions = read_submissions()

    for submission in submissions:
        if submission["id"] == submission_id:
            solution_by_item = submission.get("solution_by_item", {})

            if not solution_by_item:
                submission["experimental_status"] = "error"
                submission["experimental_error"] = (
                    "A submissão ainda não possui transcrição textual por item."
                )
                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": "TRANSCRIPTION_REQUIRED",
                    "submission": submission,
                }

            if not any(str(value).strip() for value in solution_by_item.values()):
                submission["experimental_status"] = "error"
                submission["experimental_error"] = (
                    "A transcrição está vazia. Preencha pelo menos um dos itens "
                    "antes de executar o ConfIA Experimental."
                )
                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": "EMPTY_TRANSCRIPTION",
                    "submission": submission,
                }

            try:
                result = run_existing_confia_experimental_for_tablet_submission(
                    submission=submission,
                    timeout_seconds=60,
                )

                submission["experimental_result"] = result
                submission["experimental_status"] = result.get("status", "completed")
                submission["experimental_error"] = result.get("message") if result.get("status") in [
                    "error",
                    "invalid_json",
                    "unsupported_problem",
                    "empty_solution",
                ] else None
                submission["experimental_ran_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )

                write_submissions(submissions)

                return {
                    "ok": result.get("status") == "ok",
                    "submission": submission,
                    "result": result,
                    "message": "ConfIA Experimental executado.",
                }

            except Exception as e:
                submission["experimental_status"] = "error"
                submission["experimental_error"] = str(e)
                submission["experimental_result"] = {
                    "engine": "confia-experimental",
                    "has_score": False,
                    "status": "error",
                    "message": str(e),
                }
                submission["experimental_ran_at"] = datetime.now().isoformat(
                    timespec="seconds"
                )

                write_submissions(submissions)

                return {
                    "ok": False,
                    "error": str(e),
                    "submission": submission,
                }

    return {
        "ok": False,
        "error": "Submissão não encontrada.",
    }


@app.post("/api/submissions/{submission_id}/review")
async def review_submission(
    submission_id: str,
    teacher_score: str = Form(...),
    teacher_comment: str = Form(""),
):
    submissions = read_submissions()

    for submission in submissions:
        if submission["id"] == submission_id:
            submission["teacher_score"] = teacher_score
            submission["teacher_comment"] = teacher_comment
            submission["status"] = "reviewed"
            submission["reviewed_at"] = datetime.now().isoformat(timespec="seconds")

            write_submissions(submissions)

            return {
                "ok": True,
                "submission": submission,
                "message": "Revisão salva com sucesso.",
            }

    return {
        "ok": False,
        "error": "Submissão não encontrada.",
    }