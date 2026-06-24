import json
import os
import subprocess
from typing import Any, Dict, Optional
from dotenv import load_dotenv

load_dotenv()


CLAIM_LABELS = {
    # OB25Q4 — item a
    "Q4A_states_10": "Reconhece que há 10 sequências no item a",
    "Q4A_lists_7_9": "Lista corretamente as sequências com 7, 8 ou 9 acertos",
    "Q4A_full_list": "Apresenta a lista completa das sequências relevantes no item a",

    # OB25Q4 — item b
    "Q4B_states_32": "Reconhece que há 32 boletins possíveis no item b",
    "Q4B_pigeonhole": "Usa corretamente o princípio das gavetas no item b",

    # OB25Q4 — item c
    "Q4C_duplicate_argument": "Conclui corretamente que há repetição no item c",
}


def label_claim(claim_name: str) -> str:
    return CLAIM_LABELS.get(claim_name, claim_name)


def get_auditor_root() -> str:
    auditor_root = os.getenv("CONFIA_AUDITOR_ROOT")

    if not auditor_root:
        raise RuntimeError(
            "CONFIA_AUDITOR_ROOT não definido no arquivo backend/.env."
        )

    if not os.path.isdir(auditor_root):
        raise RuntimeError(
            f"CONFIA_AUDITOR_ROOT aponta para uma pasta inexistente: {auditor_root}"
        )

    return auditor_root


def get_auditor_python(auditor_root: str) -> str:
    python_path = os.path.join(auditor_root, ".venv", "bin", "python")

    if not os.path.exists(python_path):
        raise RuntimeError(
            "Não encontrei o Python do ambiente virtual do auditor em: "
            f"{python_path}. Verifique se o ambiente .venv existe em obm_auditor."
        )

    return python_path


def normalize_confia_output(data: Dict[str, Any]) -> Dict[str, Any]:
    grading = data.get("grading", {})
    claims = data.get("claims", {})

    score_total = grading.get("score_total")
    max_score = 20

    confia_score = None if score_total is None else f"{score_total}/{max_score}"

    verified_claims = []
    missing_steps = []

    for claim_name, status in claims.items():
        claim_label = label_claim(claim_name)

        if status == "VERIFIED":
            verified_claims.append(claim_label)
        elif status in ["REFUTED", "MISSING", "UNKNOWN", "NOT_VERIFIED"]:
            missing_steps.append(claim_label)

    final_verdict = data.get("final_verdict") or data.get("verdict") or "UNKNOWN"

    feedback = build_feedback(
        final_verdict=final_verdict,
        score=confia_score,
        verified_claims=verified_claims,
        missing_steps=missing_steps,
        lean_used=data.get("_lean_used", False),
    )

    return {
        "confia_status": "completed",
        "confia_score": confia_score,
        "verified_claims": verified_claims,
        "missing_steps": missing_steps,
        "confia_feedback": feedback,
        "claims_extracted": data,
        "auditor_status": final_verdict,
        "_lean_used": data.get("_lean_used", False),
        "_raw_confia_output": data,
    }


def build_feedback(
    final_verdict: str,
    score: Optional[str],
    verified_claims: list,
    missing_steps: list,
    lean_used: bool,
) -> str:
    lean_text = (
        " O Lean foi usado na auditoria."
        if lean_used
        else " O Lean não aparece marcado como usado no resultado."
    )

    if final_verdict == "VERIFIED":
        return (
            "A solução foi verificada pelo ConfIA. "
            f"A nota sugerida é {score}."
            + lean_text
        )

    if verified_claims and missing_steps:
        return (
            "A solução apresenta elementos corretos, mas ainda há claims "
            "não verificados ou refutados pelo ConfIA. "
            f"Claims verificados: {len(verified_claims)}. "
            f"Claims ausentes/refutados: {len(missing_steps)}. "
            f"Nota sugerida: {score}."
            + lean_text
        )

    if not verified_claims:
        return (
            "O ConfIA não conseguiu verificar os claims principais da solução. "
            "A solução deve ser revisada manualmente pelo professor."
            + lean_text
        )

    return (
        "O ConfIA executou a auditoria, mas o resultado requer revisão humana."
        + lean_text
    )


def run_existing_confia_for_tablet_submission(
    problem_id: str,
    solution_by_item: Dict[str, str],
) -> Dict[str, Any]:
    auditor_root = get_auditor_root()
    auditor_python = get_auditor_python(auditor_root)

    payload = {
        "problem_id": problem_id,
        "solution_by_item": solution_by_item,
    }

    script = r"""
import json
import sys

sys.path.insert(0, "app")

from confia_runner import run_confia

payload = json.load(sys.stdin)

data = run_confia(
    payload["solution_by_item"],
    problem_id=payload["problem_id"]
)

print(json.dumps(data, ensure_ascii=False))
"""

    completed = subprocess.run(
        [auditor_python, "-c", script],
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        cwd=auditor_root,
        timeout=180,
    )

    if completed.returncode != 0:
        raise RuntimeError(
            "Erro ao executar o auditor ConfIA existente.\n\n"
            f"STDOUT:\n{completed.stdout}\n\n"
            f"STDERR:\n{completed.stderr}"
        )

    stdout = completed.stdout.strip()

    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(
            "O auditor executou, mas não retornou JSON válido.\n\n"
            f"Saída recebida:\n{completed.stdout}\n\n"
            f"Erro JSON: {str(e)}"
        )

    return normalize_confia_output(data)