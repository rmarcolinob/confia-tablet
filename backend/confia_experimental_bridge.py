from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_EXPERIMENTAL_ROOT = "/Users/LinMarcolino/Documents/confia-experimental-git"


def _get_experimental_root() -> Path:
    return Path(
        os.environ.get("CONFIA_EXPERIMENTAL_ROOT", DEFAULT_EXPERIMENTAL_ROOT)
    ).resolve()


def _get_experimental_python(experimental_root: Path) -> str:
    candidate = experimental_root / ".venv" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def _join_solution_by_item(solution_by_item: Dict[str, Any]) -> str:
    parts = []

    for item in ["a", "b", "c"]:
        value = str(solution_by_item.get(item, "")).strip()
        if value:
            parts.append(f"Item {item}:\n{value}")

    return "\n\n".join(parts).strip()


def _map_tablet_problem_to_experimental_question(problem_id: str) -> Optional[str]:
    mapping = {
        "ITA2025Q1": "ITA2025F1_MAT_Q01",
        "ITA2025Q3": "ITA2025F1_MAT_Q03",
        "ITA2025Q12": "ITA2025F1_MAT_Q12",

        "ITA2025F1_MAT_Q01": "ITA2025F1_MAT_Q01",
        "ITA2025F1_MAT_Q03": "ITA2025F1_MAT_Q03",
        "ITA2025F1_MAT_Q12": "ITA2025F1_MAT_Q12",
    }

    return mapping.get(problem_id)


def normalize_experimental_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    diagnosis = raw.get("diagnosis", {})
    explanation = raw.get("pedagogical_explanation", {})
    formalization = raw.get("formalization", {})
    extracted_claims = raw.get("extracted_claims", [])

    return {
        "engine": "confia-experimental",
        "has_score": False,
        "question_id": raw.get("question_id"),
        "problem_id": raw.get("problem_id"),
        "mode": raw.get("mode"),
        "student_answer": raw.get("student_answer"),
        "expected_answer": raw.get("expected_answer"),
        "expected_answer_text": raw.get("expected_answer_text"),
        "diagnosis": diagnosis,
        "pedagogical_explanation": explanation,
        "extracted_claims": extracted_claims,
        "formalization": formalization,
        "raw": raw,
    }


def run_existing_confia_experimental_for_tablet_submission(
    submission: Dict[str, Any],
    timeout_seconds: int = 60,
) -> Dict[str, Any]:
    experimental_root = _get_experimental_root()
    python_bin = _get_experimental_python(experimental_root)

    problem_id = submission.get("problem_id", "")
    question_id = _map_tablet_problem_to_experimental_question(problem_id)

    if question_id is None:
        return {
            "engine": "confia-experimental",
            "has_score": False,
            "status": "unsupported_problem",
            "problem_id": problem_id,
            "message": (
                "Este problema ainda não está mapeado para o ConfIA Experimental. "
                "Use ITA2025Q1, ITA2025Q3 ou ITA2025Q12."
            ),
            "available_problem_ids": [
                "ITA2025Q1",
                "ITA2025Q3",
                "ITA2025Q12",
                "ITA2025F1_MAT_Q01",
                "ITA2025F1_MAT_Q03",
                "ITA2025F1_MAT_Q12",
            ],
        }

    solution_by_item = submission.get("solution_by_item") or {}
    student_solution = _join_solution_by_item(solution_by_item)

    if not student_solution:
        return {
            "engine": "confia-experimental",
            "has_score": False,
            "status": "empty_solution",
            "message": "A solução transcrita está vazia.",
        }

    # Por enquanto, no tablet o aluno escreve a solução. A resposta objetiva pode
    # ser inferida pelo experimental quando possível, ou ficar vazia.
    student_answer = str(submission.get("student_answer", "")).strip()

    payload = {
        "question_id": question_id,
        "student_answer": student_answer,
        "student_solution": student_solution,
        "timeout_seconds": timeout_seconds,
    }

    code = r'''
import json
import sys

sys.path.insert(0, ".")

from app.problem_profiles.ITA2025Fase1Math.runner import run_ita_2025_math_question

payload = json.loads(sys.stdin.read())

result = run_ita_2025_math_question(
    question_id=payload["question_id"],
    student_answer=payload.get("student_answer", ""),
    student_solution=payload.get("student_solution", ""),
    timeout_seconds=payload.get("timeout_seconds", 60),
)

print(json.dumps(result, ensure_ascii=False))
'''

    process = subprocess.run(
        [python_bin, "-c", code],
        input=json.dumps(payload, ensure_ascii=False),
        cwd=str(experimental_root),
        capture_output=True,
        text=True,
        timeout=timeout_seconds + 20,
    )

    if process.returncode != 0:
        return {
            "engine": "confia-experimental",
            "has_score": False,
            "status": "error",
            "message": "Falha ao executar o ConfIA Experimental.",
            "stdout": process.stdout,
            "stderr": process.stderr,
            "cmd_python": python_bin,
            "experimental_root": str(experimental_root),
        }

    try:
        raw = json.loads(process.stdout)
    except Exception as e:
        return {
            "engine": "confia-experimental",
            "has_score": False,
            "status": "invalid_json",
            "message": f"O ConfIA Experimental não retornou JSON válido: {e}",
            "stdout": process.stdout,
            "stderr": process.stderr,
        }

    normalized = normalize_experimental_result(raw)
    normalized["status"] = "ok"
    return normalized