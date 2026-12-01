"""Generación del DNI (2.0, 3.0 o 4.0) a partir del anverso.

Cada generación tiene su maqueta, con las etiquetas en otro sitio y verificaciones
propias (el 2.0 imprime el NIF una sola vez, por ejemplo). Este módulo solo clasifica
e informa: no cambia la extracción ni el veredicto.
"""
from __future__ import annotations

import re
from datetime import date

import cv2
import numpy as np
from rapidfuzz import fuzz

from src.normalization.text_cleaner import normalize_text

CANVAS_W, CANVAS_H = 1000, 630  # proporción de la tarjeta ID-1

# Tercio inferior de la bandera UE (x0, y0, x1, y1 relativos). No se usa la bandera
# entera porque el 3.0 lleva "ESPAÑA" rotulado en azul en esa misma esquina.
EU_FLAG_ROI = (0.060, 0.100, 0.100, 0.160)

# Fracción de azul UE en la zona para votar 4.0. En 129 anversos: el peor 4.0 da 0,55 y
# el 3.0, 0,20. Ojo: el lado del 3.0 se apoya en un solo ejemplar.
EU_FLAG_MIN_RATIO = 0.40

# Azul UE en HSV de OpenCV (H de 0 a 179). El tope de V deja fuera los azules claros
# del fondo de seguridad.
BLUE_H = (100, 130)
BLUE_S_MIN = 120
BLUE_V = (40, 200)

# Coincidencia difusa token-ancla. En 129 anversos: el acierto más bajo da 88 (TDENTITY)
# y el ruido más alto 71 (IDENTIDAD frente a IDENTITY, que separa el 3.0 del 4.0).
TOKEN_MATCH_THRESHOLD = 80

# Caracteres que un token puede quedarse corto respecto al ancla. Sin esto, "ESP" daba
# 75 contra "IDESP" y cualquier anverso parecía un 2.0.
MAX_TOKEN_SHORTFALL = 1

# Con menos letras la distancia de edición no separa acierto de ruido (CARO frente a
# CAR en "CARD"), así que esas anclas tienen que salir exactas.
MIN_LEN_FOR_FUZZY = 5

# Solo etiquetas de la maqueta, nada del contenido del ejemplar (ni CARMEN ni ESPECIMEN).
ANCHORS_40 = ("REINO", "EMISION", "IDENTITY", "CARD")
ANCHORS_20 = ("IDESP", "PRIMER", "SEGUNDO", "HASTA")

# El 3.0 no tiene etiquetas propias que aguanten la coincidencia difusa (SOPORT se
# confunde con SOPORTE), así que se reconoce por descarte y estas solo confirman lectura.
ANCHORS_30_WEAK = ("SOPORT", "APELLIDOS", "VALIDEZ")

MIN_ANCHORS = 2  # dos anclas toleran un fallo del OCR

V40_START = date(2021, 8, 2)
V30_START = date(2015, 1, 1)
V20_START = date(2006, 3, 16)


def locate_card(image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Recorta la tarjeta sobre el fondo blanco y la lleva al lienzo normalizado.

    No corrige perspectiva: con una foto en ángulo haría falta una homografía, y no hay
    datos para validarla.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = ((gray < 235) | (hsv[:, :, 1] > 40)).astype(np.uint8) * 255  # lo que no es blanco
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    else:
        x, y, bw, bh = 0, 0, w, h
    if bw < 2 or bh < 2:
        x, y, bw, bh = 0, 0, w, h

    crop = image[y:y + bh, x:x + bw]
    normalized = cv2.resize(crop, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_AREA)
    meta = {
        "coverage": round((bw * bh) / float(w * h), 4),
        "crop_aspect": round(bw / float(bh), 4),
    }
    return normalized, meta


def eu_flag_blue_ratio(normalized: np.ndarray) -> float:
    """Fracción de píxeles azul UE dentro de la zona de la bandera."""
    x0, y0, x1, y1 = EU_FLAG_ROI
    roi = normalized[int(y0 * CANVAS_H):int(y1 * CANVAS_H),
                     int(x0 * CANVAS_W):int(x1 * CANVAS_W)]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue = ((h >= BLUE_H[0]) & (h <= BLUE_H[1]) & (s >= BLUE_S_MIN)
            & (v >= BLUE_V[0]) & (v <= BLUE_V[1]))
    return float(blue.mean())


def version_from_issue_date(issue_date: str | None) -> str | None:
    """Generación que corresponde a una fecha de emisión ISO, o None si no se puede leer."""
    if not issue_date:
        return None
    try:
        parsed = date.fromisoformat(str(issue_date)[:10])
    except (ValueError, TypeError):
        return None
    if parsed >= V40_START:
        return "4.0"
    if parsed >= V30_START:
        return "3.0"
    if parsed >= V20_START:
        return "2.0"
    return "pre-2.0"


def detect_version(
    front_image_path: str | None,
    front_words: list[dict] | None = None,
    issue_date: str | None = None,
) -> dict:
    """Generación del DNI con su confianza, las señales usadas y el método.

    Manda el texto y la bandera confirma, porque las etiquetas no dependen del color ni del
    recorte. La fecha de emisión nunca decide: solo confirma o deja una incoherencia anotada.
    """
    evidence: dict = {
        "visual": _visual_evidence(front_image_path),
        "text": _text_evidence(front_words),
    }
    version, method, confidence = _combine_votes(evidence)

    date_vote = version_from_issue_date(issue_date)
    evidence["date"] = _date_evidence(issue_date, date_vote, version)
    if date_vote and date_vote == version:
        method = f"{method}+date"
        confidence = min(1.0, confidence + 0.02)

    return {
        "version": version,
        "confidence": round(confidence, 3),
        "evidence": evidence,
        "method": method,
    }


def _visual_evidence(front_image_path: str | None) -> dict:
    """Voto de la bandera UE."""
    if not front_image_path:
        return {"error": "sin imagen", "vote": None}
    image = cv2.imread(front_image_path)
    if image is None:
        return {"error": "imagen ilegible", "vote": None}

    normalized, meta = locate_card(image)
    ratio = eu_flag_blue_ratio(normalized)
    return {
        "eu_flag_blue_ratio": round(ratio, 4),
        "threshold": EU_FLAG_MIN_RATIO,
        "roi": list(EU_FLAG_ROI),
        **meta,
        # La bandera solo separa el 4.0 del resto: ni el 3.0 ni el 2.0 la llevan.
        "vote": "4.0" if ratio >= EU_FLAG_MIN_RATIO else "no-4.0",
    }


def _text_evidence(front_words: list[dict] | None) -> dict:
    """Voto de las etiquetas del texto."""
    tokens = _tokenize(front_words)
    hits_40 = _hits(tokens, ANCHORS_40)
    hits_20 = _hits(tokens, ANCHORS_20)
    hits_30 = _hits(tokens, ANCHORS_30_WEAK)
    return {
        "anchors_4.0": hits_40,
        "anchors_2.0": hits_20,
        "anchors_3.0_debiles": hits_30,
        "min_anchors": MIN_ANCHORS,
        "n_tokens": len(tokens),
        "vote": _text_vote(hits_40, hits_20, hits_30),
    }


def _text_vote(hits_40: list[str], hits_20: list[str], hits_30: list[str]) -> str | None:
    """Generación según las anclas encontradas."""
    if len(hits_40) >= MIN_ANCHORS and not hits_20:
        return "4.0"
    if len(hits_20) >= MIN_ANCHORS and not hits_40:
        return "2.0"
    if not hits_40 and not hits_20 and len(hits_30) >= MIN_ANCHORS:
        return "3.0"  # por descarte
    return None


def _combine_votes(evidence: dict) -> tuple[str, str, float]:
    """(versión, método, confianza) a partir de los votos del texto y de la imagen."""
    text_vote = evidence["text"]["vote"]
    visual_vote = evidence["visual"].get("vote")

    if text_vote and visual_vote:
        agree = (text_vote == "4.0") == (visual_vote == "4.0")  # los dos dicen 4.0, o ninguno
        if agree:
            return text_vote, "both", 0.98
        evidence["incoherencia"] = (
            f"el texto indica {text_vote} y la senal visual dice "
            f"'{visual_vote}' (ratio azul-UE "
            f"{evidence['visual'].get('eu_flag_blue_ratio')})"
        )
        return "unknown", "none", 0.0

    if text_vote:
        return text_vote, "text", 0.85
    if visual_vote == "4.0":
        return "4.0", "visual", 0.70
    return "unknown", "none", 0.0


def _date_evidence(issue_date: str | None, date_vote: str | None, version: str) -> dict:
    """Lo que dice la fecha de emisión sobre la versión."""
    evidence = {"issue_date": issue_date, "compatible_con": date_vote}
    if not date_vote or date_vote == version:
        return evidence
    if version == "unknown":
        evidence["nota"] = "la fecha no se usa como senal primaria; no desempata"
    else:
        # Podría ser una señal de documento compuesto, pero aún no se sabe cuánto salta
        # con documentos auténticos, así que solo se anota.
        evidence["incoherencia"] = (
            f"la maqueta indica {version} pero la emision {issue_date} "
            f"corresponde a {date_vote}"
        )
    return evidence


def _tokenize(words: list[dict] | None) -> set[str]:
    """Tokens normalizados del OCR del anverso, de 3 caracteres o más y no solo números."""
    tokens: set[str] = set()
    for word in words or []:
        text = normalize_text(word.get("value") or "") or ""
        for token in re.split(r"[^A-Z0-9]+", text):
            if len(token) >= 3 and not token.isdigit():
                tokens.add(token)
    return tokens


def _hits(tokens: set[str], anchors: tuple[str, ...]) -> list[str]:
    """Anclas presentes, exactas o, si son largas, por coincidencia difusa."""
    return [anchor for anchor in anchors if anchor in tokens or _fuzzy_hit(anchor, tokens)]


def _fuzzy_hit(anchor: str, tokens: set[str]) -> bool:
    """Si algún token se parece lo bastante al ancla."""
    if len(anchor) < MIN_LEN_FOR_FUZZY:
        return False
    return any(
        len(token) >= len(anchor) - MAX_TOKEN_SHORTFALL
        and fuzz.ratio(token, anchor) >= TOKEN_MATCH_THRESHOLD
        for token in tokens
    )
