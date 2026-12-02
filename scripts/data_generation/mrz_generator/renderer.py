"""Calibra la zona MRZ del reverso con el OCR y dibuja una MRZ nueva sobre la plantilla.

- calibrate(): pasa PaddleOCR por el reverso del espécimen, localiza las tres líneas
  MRZ y saca su geometría (x0, la altura de cada línea, el paso y el alto de carácter,
  el color de la tinta). Se guarda en data/templates/mrz_calibration.json.
- render_mrz_on_template(): dibuja cada carácter en x0 + i * paso con la fuente OCR-B,
  desenfoca 0,5 px solo la zona MRZ y guarda en JPEG de calidad 90.

Hay una plantilla y una calibración por versión del reverso (BACKS): la del 4.0 para los
casos de data/synthetic y la del 2.0 para los reversos de MIDV-2020.

Lanzado como script, recalibra y sobrescribe la calibración de una versión:
    python scripts/data_generation/mrz_generator/renderer.py --version 4.0
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

# Reverso del espécimen de cada versión, con su calibración y su plantilla limpia.
BACKS = {
    "4.0": {"specimen": "data/raw/4.0/back.jpg",
            "calibration": "data/templates/mrz_calibration.json",
            "template": "data/templates/back_template_clean.png"},
    "2.0": {"specimen": "data/raw/2.0/back.png",
            "calibration": "data/templates/mrz_calibration_20.json",
            "template": "data/templates/back_template_clean_20.png"},
}
SPECIMEN_BACK = BACKS["4.0"]["specimen"]
CALIBRATION_PATH = BACKS["4.0"]["calibration"]
TEMPLATE_PATH = BACKS["4.0"]["template"]
FONT_PATH = "assets/fonts/OCRB.ttf"

_MRZ_CHARSET = re.compile(r"[A-Z0-9<]+")


# ---------------------------------------------------------------------------
# Calibración
# ---------------------------------------------------------------------------

def _mrz_rows(words: list[dict], img_height: int) -> list[dict]:
    """Agrupa las palabras OCR candidatas a MRZ en filas por proximidad vertical."""
    cands = []
    for w in words:
        value = (w.get("value") or "").upper().replace(" ", "")
        bbox = w.get("bbox")
        if not bbox or len(value) < 8:
            continue
        if not _MRZ_CHARSET.fullmatch(value):
            continue
        # Señales MRZ: fillers '<', ancla IDESP o bloque de 6 dígitos (fechas L2).
        if "<" not in value and "IDESP" not in value and not re.search(r"\d{6}", value):
            continue
        y_center = (bbox["y_min"] + bbox["y_max"]) / 2
        if y_center < 0.5 * img_height:
            continue  # la MRZ vive en la mitad inferior del reverso
        cands.append({"text": value, "bbox": dict(bbox), "y": y_center})

    if not cands:
        return []

    heights = [c["bbox"]["y_max"] - c["bbox"]["y_min"] for c in cands]
    row_tol = 0.6 * float(np.median(heights))

    cands.sort(key=lambda c: c["y"])
    rows: list[list[dict]] = []
    for c in cands:
        if rows and abs(c["y"] - np.mean([r["y"] for r in rows[-1]])) < row_tol:
            rows[-1].append(c)
        else:
            rows.append([c])

    merged = []
    for row in rows:
        row.sort(key=lambda c: c["bbox"]["x_min"])
        text = "".join(c["text"] for c in row)
        # Los trozos de una misma detección comparten caja: se toma la envolvente.
        x_min = min(c["bbox"]["x_min"] for c in row)
        y_min = min(c["bbox"]["y_min"] for c in row)
        x_max = max(c["bbox"]["x_max"] for c in row)
        y_max = max(c["bbox"]["y_max"] for c in row)
        merged.append({
            "text": text,
            "bbox": [x_min, y_min, x_max, y_max],
            "char_width_est": (x_max - x_min) / len(text),
        })
    return merged


def _sample_text_color(img_bgr: np.ndarray, bbox: list[float]) -> list[int]:
    """Color medio RGB de los píxeles oscuros (tinta) dentro del bbox MRZ."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    crop = img_bgr[max(0, y0):y1, max(0, x0):x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = gray < thresh
    if not dark.any():
        return [40, 40, 40]
    b, g, r = (float(crop[..., ch][dark].mean()) for ch in range(3))
    return [int(r), int(g), int(b)]


def calibrate(
    specimen_path: str = SPECIMEN_BACK,
    out_path: str = CALIBRATION_PATH,
    force: bool = False,
) -> dict:
    """Deriva la geometría MRZ del espécimen y la cachea en JSON."""
    out = Path(out_path)
    if out.exists() and not force:
        return json.loads(out.read_text(encoding="utf-8"))

    from src.ocr import get_ocr_engine
    ocr = get_ocr_engine("paddleocr")
    words = ocr.extract_words(specimen_path)

    img = cv2.imread(specimen_path)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {specimen_path}")
    h, w = img.shape[:2]

    rows = _mrz_rows(words, h)
    if len(rows) < 3:
        raise RuntimeError(
            f"Se esperaban 3 líneas MRZ, encontradas {len(rows)}: "
            + json.dumps(rows, ensure_ascii=False, indent=2)
        )
    rows = rows[-3:]  # las 3 filas inferiores son la MRZ

    # char_width: preferir filas con los 30 chars leídos (paso exacto);
    # si no hay, usar la estimación mínima (filas con chars omitidos la inflan).
    full_rows = [r for r in rows if len(r["text"]) == 30]
    if full_rows:
        char_width = float(np.median([r["char_width_est"] for r in full_rows]))
    else:
        char_width = float(min(r["char_width_est"] for r in rows))

    mrz_bbox = [
        min(r["bbox"][0] for r in rows),
        min(r["bbox"][1] for r in rows),
        max(r["bbox"][2] for r in rows),
        max(r["bbox"][3] for r in rows),
    ]

    calib = {
        "x0": float(min(r["bbox"][0] for r in rows)),
        "y_line1": float((rows[0]["bbox"][1] + rows[0]["bbox"][3]) / 2),
        "y_line2": float((rows[1]["bbox"][1] + rows[1]["bbox"][3]) / 2),
        "y_line3": float((rows[2]["bbox"][1] + rows[2]["bbox"][3]) / 2),
        "char_width": char_width,
        "char_height": float(np.median([r["bbox"][3] - r["bbox"][1] for r in rows])),
        "text_color": _sample_text_color(img, mrz_bbox),
        "mrz_bbox": [float(v) for v in mrz_bbox],
        "image_size": [w, h],
        "source_image": specimen_path,
        "ocr_engine": "paddleocr",
        "rows_debug": [{"text": r["text"], "bbox": r["bbox"],
                        "char_width_est": r["char_width_est"]} for r in rows],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")
    return calib


# ---------------------------------------------------------------------------
# Dibujo carácter a carácter
# ---------------------------------------------------------------------------

def _fit_font(font_path: str, char_width: float) -> ImageFont.FreeTypeFont:
    """Busca el tamaño de fuente cuyo avance de carácter ≈ char_width (±1 px)."""
    best_font, best_diff = None, float("inf")
    for size in range(6, 200):
        font = ImageFont.truetype(font_path, size)
        adv = font.getlength("0")
        diff = abs(adv - char_width)
        if diff < best_diff:
            best_font, best_diff = font, diff
        if adv > char_width + 3:
            break
    if best_font is None:
        raise RuntimeError(f"No se pudo ajustar la fuente {font_path} a {char_width:.2f}px")
    if best_diff > 1.0:
        print(f"[renderer] AVISO: mejor ajuste de fuente difiere {best_diff:.2f}px "
              f"del paso objetivo {char_width:.2f}px")
    return best_font


def render_mrz_on_template(
    lines: list[str],
    template_path: str = TEMPLATE_PATH,
    calibration_path: str = CALIBRATION_PATH,
    font_path: str = FONT_PATH,
    out_path: str = "data/synthetic/roundtrip/back.jpg",
) -> str:
    """Dibuja las líneas MRZ sobre la plantilla y guarda el reverso en out_path."""
    if not Path(font_path).exists():
        raise FileNotFoundError(
            f"Fuente OCR-B no encontrada en {font_path}. "
            "Descárgala manualmente y colócala ahí."
        )
    calib = json.loads(Path(calibration_path).read_text(encoding="utf-8"))

    img = Image.open(template_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = _fit_font(font_path, calib["char_width"])
    color = tuple(calib["text_color"])
    cw = calib["char_width"]
    x0 = calib["x0"]
    y_lines = [calib["y_line1"], calib["y_line2"], calib["y_line3"]]

    for line, y in zip(lines, y_lines):
        for i, ch in enumerate(line):
            if ch == " ":
                continue
            # Cada carácter se dibuja individualmente, centrado en su celda,
            # para garantizar el paso monoespaciado exacto.
            draw.text((x0 + (i + 0.5) * cw, y), ch, font=font, fill=color, anchor="mm")

    # Desenfoque de 0,5 px solo sobre la zona MRZ
    ch_h = calib["char_height"]
    bx0, by0, bx1, by1 = calib["mrz_bbox"]
    patch_box = (
        int(max(0, min(bx0, x0) - ch_h)),
        int(max(0, min(by0, y_lines[0] - ch_h))),
        int(min(img.width, max(bx1, x0 + 30 * cw) + ch_h)),
        int(min(img.height, max(by1, y_lines[2] + ch_h))),
    )
    patch = img.crop(patch_box).filter(ImageFilter.GaussianBlur(0.5))
    img.paste(patch, patch_box)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, "JPEG", quality=90)
    return str(out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recalibra la zona MRZ del reverso de una "
                                     "versión y sobrescribe su calibración.")
    parser.add_argument("--version", choices=sorted(BACKS), default="4.0")
    back = BACKS[parser.parse_args().version]
    calib = calibrate(back["specimen"], back["calibration"], force=True)
    print(json.dumps(calib, ensure_ascii=False, indent=2))
