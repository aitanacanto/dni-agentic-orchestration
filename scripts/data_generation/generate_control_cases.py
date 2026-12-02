"""Genera los controles negativos (casos 21 a 24) a partir del espécimen.

Son documentos auténticos, sin ningún dato cambiado: miden que el sistema acepta un DNI
real y que tolera capturas peores (compresión, desenfoque, poco contraste). Salen de una
transformación determinista de la imagen, sin IA, para poder reproducirlos. Se degradan
las dos caras: una foto mala lo es de las dos, y el reverso tiene la MRZ, que es lo más
sensible.

Sobrescribe las imágenes versionadas de data/synthetic/case21-24 (no su ground truth).

Uso:
    python scripts/data_generation/generate_control_cases.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image  # noqa: E402

from scripts.data_generation.robustness_sweep import (  # noqa: E402
    SPECIMEN_BACK,
    SPECIMEN_FRONT,
    _blur,
    _identity,
)

SYNTHETIC_DIR = Path("data/synthetic")


def _low_contrast(img: Image.Image) -> Image.Image:
    """Contraste al 60 % en los tres canales: px * 0.6 + 50.

    El +50 levanta los negros sin saturar los blancos (máximo 255*0.6 + 50 = 203). No es
    _contrast(0.6) del barrido, que suma 51,2.
    """
    return img.point(lambda px: int(px * 0.6 + 50))


# carpeta -> (número del caso, transformación, calidad JPEG al guardar)
CONTROLS: dict[str, tuple] = {
    "case21-control_clean":         (21, _identity, 95),
    "case22-control_jpeg":          (22, _identity, 50),
    "case23-control_blur":          (23, _blur(1), 95),
    "case24-control_low_contrast":  (24, _low_contrast, 95),
}


def generate() -> list[Path]:
    """Escribe el anverso y el reverso de cada control."""
    written: list[Path] = []
    for folder, (number, transform, quality) in CONTROLS.items():
        out_dir = SYNTHETIC_DIR / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for src, side in ((SPECIMEN_FRONT, "front"), (SPECIMEN_BACK, "back")):
            img = Image.open(src).convert("RGB")
            out = out_dir / f"{side}_case{number}.jpg"
            transform(img).save(out, "JPEG", quality=quality)
            written.append(out)
        print(f"  {folder}: front_case{number}.jpg + back_case{number}.jpg (calidad {quality})")
    return written


if __name__ == "__main__":
    import argparse
    # Solo para que --help no sobrescriba las imágenes.
    argparse.ArgumentParser(description="Regenera las imágenes de data/synthetic/case21-24 "
                            "(sobrescribe las versionadas).").parse_args()
    print("Generando controles negativos desde el espécimen...")
    files = generate()
    print(f"\n{len(files)} imágenes escritas en {SYNTHETIC_DIR}")
