"""Barrido de degradaciones sobre el espécimen: hasta dónde aguanta el sistema A antes de
dejar de dar VALIDO, y si falla antes el anverso o la MRZ del reverso.

Aquí están también las degradaciones que usan el conjunto degradado y el filtro de
calidad (_blur, _contrast, _identity y generate). El barrido no añade casos: escribe la
tabla en <out-dir>/robustness_sweep.csv y las imágenes en
experiments/robustness_sweep_<nombre de out-dir>/, que son regenerables.

Uso:
    python scripts/data_generation/robustness_sweep.py --out-dir results/<carpeta nueva>
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")

from PIL import Image, ImageFilter  # noqa: E402

SPECIMEN_FRONT = Path("data/raw/4.0/front.jpg")
SPECIMEN_BACK = Path("data/raw/4.0/back.jpg")
EXPERIMENTS_DIR = Path("experiments")
CSV_NAME = "robustness_sweep.csv"


def _identity(img: Image.Image) -> Image.Image:
    """La imagen sin tocar (la degradación la pone la calidad JPEG al guardar)."""
    return img.copy()


def _blur(sigma: float):
    """Desenfoque gaussiano de PIL con radio sigma."""
    return lambda img: img.filter(ImageFilter.GaussianBlur(radius=sigma))


def _contrast(factor: float):
    """Reduce el contraste manteniendo el gris medio: px*f + (1-f)*128."""
    offset = (1.0 - factor) * 128.0
    return lambda img: img.point(lambda px: int(px * factor + offset))


# (transformación, intensidad, función, calidad JPEG)
SWEEP: list[tuple] = [
    ("baseline", "original", _identity, 95),
]
SWEEP += [("blur", f"sigma={s}", _blur(s), 95) for s in (1, 2, 3, 4, 5)]
SWEEP += [("jpeg", f"calidad={q}", _identity, q) for q in (50, 30, 20, 10, 5)]
SWEEP += [("contrast", f"{int(f*100)}%", _contrast(f), 95) for f in (0.6, 0.4, 0.2)]


def generate(transform, quality, out_dir: Path,
             front: Path = SPECIMEN_FRONT, back: Path = SPECIMEN_BACK,
             names: tuple[str, str] = ("front.jpg", "back.jpg")) -> tuple[str, str]:
    """Degrada las dos caras (por defecto, las del espécimen) y las guarda en JPEG a la
    calidad indicada, con los nombres de `names`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for src, name in ((front, names[0]), (back, names[1])):
        img = Image.open(src).convert("RGB")
        out = out_dir / name
        transform(img).save(out, "JPEG", quality=quality)
        paths.append(str(out))
    return paths[0], paths[1]


def run(img_dir: Path) -> list[dict]:
    """Ejecuta el sistema A sobre cada nivel del barrido."""
    from src.decision.decision_model import DecisionModel
    from src.pipeline.document_pipeline import DocumentPipeline, mean_confidence

    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    rows: list[dict] = []

    for i, (name, intensity, transform, quality) in enumerate(SWEEP, 1):
        slug = f"{name}_{intensity}".replace("=", "").replace("%", "pct")
        front, back = generate(transform, quality, img_dir / slug)

        result = pipeline.run(front, back)
        vr = result["validation_result"]
        mrz = vr.evidence.mrz
        front_words = result["front"].get("words") or []
        back_words = result["back"].get("words") or []

        row = {
            "transformacion": name,
            "intensidad": intensity,
            "veredicto": vr.decision.value,
            # Distingue, por ejemplo, la revisión manual por cobertura insuficiente
            # (verificaciones centrales sin evaluar) de la de por score.
            "decision_mode": vr.decision_mode,
            "centrales_sin_evaluar": ";".join(DecisionModel.missing_core(vr.verifications)),
            "score": round(vr.score_documental * 100),
            "conf_ocr_anverso": round(mean_confidence(front_words), 4),
            "conf_ocr_reverso": round(mean_confidence(back_words), 4),
            "n_palabras_anverso": len(front_words),
            "n_palabras_reverso": len(back_words),
            "score_mrz": mrz.valid_score if mrz else 0,
            "line1_source": mrz.line1_source if mrz else "none",
            "verificaciones_fallidas": ";".join(
                v.code for v in vr.verifications if v.passed is False),
            "verificaciones_no_evaluables": ";".join(
                v.code for v in vr.verifications if v.passed is None),
        }
        rows.append(row)
        print(f"  [{i:2d}/{len(SWEEP)}] {name:9s} {intensity:12s} -> "
              f"{row['veredicto']:16s} score={row['score']:3d} "
              f"mrz={row['score_mrz']:3d} conf_a={row['conf_ocr_anverso']:.3f} "
              f"conf_r={row['conf_ocr_reverso']:.3f} "
              f"fallan=[{row['verificaciones_fallidas']}]", flush=True)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    """Una fila por nivel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Barrido de degradaciones sobre el espécimen.")
    parser.add_argument("--out-dir", type=Path, required=True, help="carpeta del CSV")
    args = parser.parse_args()
    csv_path = args.out_dir / CSV_NAME
    img_dir = EXPERIMENTS_DIR / f"robustness_sweep_{args.out_dir.name}"

    print(f"Barrido de robustez: {len(SWEEP)} configuraciones\n")
    rows = run(img_dir)
    write_csv(rows, csv_path)
    print(f"\nCSV: {csv_path}\nImágenes: {img_dir}")
