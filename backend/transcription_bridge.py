import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from dotenv import load_dotenv
from google.cloud import vision
from PIL import Image

load_dotenv()


def ensure_google_credentials() -> None:
    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

    if not credentials_path:
        raise RuntimeError(
            "GOOGLE_APPLICATION_CREDENTIALS não definido no backend/.env."
        )

    if not Path(credentials_path).exists():
        raise RuntimeError(
            f"Arquivo de credenciais do Google não encontrado: {credentials_path}"
        )


def clean_ocr_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text

def normalize_short_ocr_text(text: str) -> str:
    """
    Corrige erros comuns de OCR em respostas muito curtas.
    Só aplica quando o texto tem poucos caracteres, para evitar mexer em soluções longas.
    """
    raw = text.strip()

    if len(raw) > 4:
        return raw

    compact = raw.replace(" ", "").replace("\n", "").strip()

    corrections = {
        "O": "0",
        "o": "0",
        "OT": "10",
        "Ot": "10",
        "ot": "10",
        "OI": "01",
        "Ol": "01",
        "l0": "10",
        "I0": "10",
        "|0": "10",
    }

    return corrections.get(compact, raw)

def preprocess_image_for_ocr(image_path: str) -> str:
    """
    Prepara a imagem do canvas para OCR:
    - converte fundo transparente em branco;
    - recorta a região onde há tinta;
    - adiciona margem;
    - amplia;
    - aumenta contraste;
    - salva uma imagem temporária processada.

    Retorna o caminho da imagem processada.
    """

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Imagem não encontrada: {image_path}")

    # Abre com PIL para lidar bem com PNG/RGBA.
    pil_image = Image.open(path).convert("RGBA")

    # Fundo branco.
    white_background = Image.new("RGBA", pil_image.size, (255, 255, 255, 255))
    composed = Image.alpha_composite(white_background, pil_image).convert("RGB")

    image = np.array(composed)

    # RGB -> BGR para OpenCV.
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Tons de cinza.
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Máscara de pixels escuros: detecta tinta preta/cinza.
    mask = gray < 245

    coords = np.argwhere(mask)

    # Se praticamente não há tinta, retorna imagem processada branca pequena.
    if coords.size == 0:
        temp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        blank = np.full((200, 600), 255, dtype=np.uint8)
        cv2.imwrite(temp.name, blank)
        return temp.name

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # Margem ao redor da escrita.
    margin = 40
    h, w = gray.shape

    y_min = max(0, y_min - margin)
    y_max = min(h, y_max + margin)
    x_min = max(0, x_min - margin)
    x_max = min(w, x_max + margin)

    cropped = gray[y_min:y_max, x_min:x_max]

    # Ampliação mais forte para números pequenos.
    scale = 8
    enlarged = cv2.resize(
        cropped,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )

    # Threshold para destacar tinta.
    _, thresholded = cv2.threshold(
        enlarged,
        220,
        255,
        cv2.THRESH_BINARY,
    )

    # Engrossa a escrita para o OCR não ignorar traços finos.
    # Como a escrita é preta sobre fundo branco, invertemos, dilatamos e voltamos.
    inverted = 255 - thresholded
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(inverted, kernel, iterations=1)
    thresholded = 255 - dilated

    # Adiciona borda branca ao redor.
    thresholded = cv2.copyMakeBorder(
        thresholded,
        60,
        60,
        60,
        60,
        cv2.BORDER_CONSTANT,
        value=255,
    )

    temp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(temp.name, thresholded)

    return temp.name


def google_vision_ocr_image(image_path: str) -> str:
    """
    Usa Google Cloud Vision para OCR literal de uma imagem.
    Antes, faz pré-processamento para recortar e ampliar a escrita.
    """
    ensure_google_credentials()

    processed_path = preprocess_image_for_ocr(image_path)

    client = vision.ImageAnnotatorClient()

    content = Path(processed_path).read_bytes()
    image = vision.Image(content=content)

    response = client.document_text_detection(image=image)

    if response.error.message:
        raise RuntimeError(f"Erro do Google Vision: {response.error.message}")

    text = response.full_text_annotation.text or ""
    text = clean_ocr_text(text)
    text = normalize_short_ocr_text(text)

    return text


def transcribe_solution_images(
    image_paths: Dict[str, str],
    problem_id: str,
) -> Dict[str, str]:
    result = {
        "a": "",
        "b": "",
        "c": "",
    }

    for item_label in ["a", "b", "c"]:
        image_path = image_paths.get(item_label)

        if not image_path:
            result[item_label] = ""
            continue

        result[item_label] = google_vision_ocr_image(image_path)

    return result


def transcribe_solution_image(
    image_path: str,
    problem_id: str,
) -> Dict[str, str]:
    """
    Compatibilidade com formato antigo, quando havia uma única imagem.
    O Google Vision não separa por item; neste caso colocamos o texto todo em a.
    """

    text = google_vision_ocr_image(image_path)

    return {
        "a": text,
        "b": "",
        "c": "",
    }


def transcribe_tablet_submission(
    problem_id: str,
    image_paths: Optional[Dict[str, str]] = None,
    image_path: Optional[str] = None,
) -> Dict[str, str]:
    if image_paths:
        non_empty_paths = {
            key: value
            for key, value in image_paths.items()
            if value
        }

        if non_empty_paths:
            return transcribe_solution_images(
                image_paths=non_empty_paths,
                problem_id=problem_id,
            )

    if image_path:
        return transcribe_solution_image(
            image_path=image_path,
            problem_id=problem_id,
        )

    raise RuntimeError("Nenhuma imagem encontrada para transcrição automática.")

