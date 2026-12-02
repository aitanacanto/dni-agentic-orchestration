"""Regenera la plantilla limpia del reverso de una versión: borra la zona MRZ del
espécimen con inpainting.

Sobrescribe la plantilla de esa versión (ver BACKS en renderer.py), sobre la que se
dibujan las MRZ. Si la versión aún no tiene calibración, la crea antes con el OCR.

Uso:
    python scripts/data_generation/mrz_generator/template.py --version 4.0
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from scripts.data_generation.mrz_generator.renderer import (  # noqa: E402
    BACKS,
    CALIBRATION_PATH,
    SPECIMEN_BACK,
    TEMPLATE_PATH,
    calibrate,
)

INPAINT_FLAGS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}


def make_clean_template(
    src_path: str = SPECIMEN_BACK,
    dst_path: str = TEMPLATE_PATH,
    calibration_path: str = CALIBRATION_PATH,
    mrz_bbox: tuple | None = None,   # (x_min, y_min, x_max, y_max)
    margin: int = 10,
    method: str = "telea",
) -> str:
    """Borra la zona MRZ (la de la calibración, con un margen) y guarda la plantilla."""
    img = cv2.imread(src_path)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {src_path}")
    h, w = img.shape[:2]

    if mrz_bbox is None:
        mrz_bbox = tuple(calibrate(src_path, calibration_path)["mrz_bbox"])

    x0 = max(0, int(mrz_bbox[0]) - margin)
    y0 = max(0, int(mrz_bbox[1]) - margin)
    x1 = min(w, int(mrz_bbox[2]) + margin)
    y1 = min(h, int(mrz_bbox[3]) + margin)

    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255

    clean = cv2.inpaint(img, mask, inpaintRadius=7, flags=INPAINT_FLAGS[method])

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), clean)

    print(f"[template] plantilla ({method}): {dst}")
    print(f"[template] zona borrada: x=[{x0},{x1}] y=[{y0},{y1}]")
    return str(dst)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Regenera la plantilla limpia del reverso "
                                     "de una versión (sobrescribe la de BACKS).")
    parser.add_argument("--version", choices=sorted(BACKS), default="4.0")
    back = BACKS[parser.parse_args().version]
    make_clean_template(back["specimen"], back["template"], back["calibration"])
