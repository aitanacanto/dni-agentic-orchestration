"""Filtro de calidad de imagen (función de apoyo IMAGE_QUALITY).

Mide cada cara antes de leerla, porque la confianza del OCR no avisa de las malas
lecturas. Nunca rechaza: dice si cada cara queda por encima o por debajo de los umbrales.
Mide el enfoque (varianza del laplaciano en las teselas con más detalle), la calidad
JPEG estimada y, solo para informar, la exposición.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.contract import (
    CauseCode,
    FailureCode,
    ImageSide,
    Provenance,
    StepId,
    StepOutcome,
    StepResult,
    StepStatus,
    run_step,
)
from src.contract.evidence import ImageQualityEvidence

CANONICAL_WIDTH = 1000  # ancho nativo del espécimen
GRID = 8                # rejilla de teselas para el enfoque (cuartil superior: 16 teselas)

# Calibrados con el espécimen, al 25 % del hueco sobre el último falso INVALIDO:
# enfoque entre σ=3 (7,50) y σ=2,75 (9,60); calidad JPEG entre 25 y 30.
FOCUS_THRESHOLD = 8.03
JPEG_QUALITY_THRESHOLD = 26.25

# Tabla de cuantización de luminancia estándar (IJG), fila a fila como la da Pillow.
_IJG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], dtype=np.int64)


def _ijg_table(quality: int) -> np.ndarray:
    """Tabla que libjpeg genera para `quality` (jpeg_set_quality, baseline)."""
    scale = 5000 // quality if quality < 50 else 200 - 2 * quality
    return np.clip((_IJG_LUMA * scale + 50) // 100, 1, 255)


_IJG_TABLES = {q: _ijg_table(q) for q in range(1, 101)}


def canonical_gray(img: Image.Image) -> np.ndarray:
    """Gris (vía RGB, así también las CMYK) escalado a CANONICAL_WIDTH de ancho."""
    gray = img.convert("RGB").convert("L")
    if gray.width != CANONICAL_WIDTH:
        height = max(1, round(gray.height * CANONICAL_WIDTH / gray.width))
        gray = gray.resize((CANONICAL_WIDTH, height), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.float64)


def _laplacian(g: np.ndarray) -> np.ndarray:
    """Laplaciano de 4 vecinos (sin bordes)."""
    return g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4.0 * g[1:-1, 1:-1]


def focus_metrics(g: np.ndarray) -> tuple[float, float]:
    """(enfoque en teselas de detalle, enfoque de la imagen completa)."""
    lap = _laplacian(g)
    tiles = sorted(_tile_variances(lap), reverse=True)
    top = tiles[: max(1, len(tiles) // 4)]  # las teselas con más detalle, casi siempre texto
    return float(np.mean(top)), float(lap.var())


def _tile_variances(lap: np.ndarray) -> list[float]:
    """Varianza del laplaciano en cada tesela de la rejilla GRID x GRID."""
    h, w = lap.shape
    variances = []
    for i in range(GRID):
        for j in range(GRID):
            tile = lap[i * h // GRID:(i + 1) * h // GRID, j * w // GRID:(j + 1) * w // GRID]
            variances.append(tile.var())
    return variances


def estimate_jpeg_quality(img: Image.Image) -> tuple[int | None, float | None]:
    """(calidad estimada 1-100, error medio por coeficiente); (None, None) si no es JPEG.

    Ante un empate se toma la calidad más alta, para no empujar por debajo del umbral.
    """
    tables = getattr(img, "quantization", None)
    if img.format != "JPEG" or not tables:
        return None, None
    luma = np.asarray(tables[0] if 0 in tables else next(iter(tables.values())), dtype=np.float64)
    if luma.size != 64:
        return None, None
    errors = {q: float(np.abs(luma - t).mean()) for q, t in _IJG_TABLES.items()}
    best = min(errors, key=lambda q: (errors[q], -q))
    return best, round(errors[best], 3)


def exposure_stats(g: np.ndarray) -> dict[str, float]:
    """Media, percentiles 5 y 95 y fracción de píxeles saturados."""
    p5, p95 = np.percentile(g, (5, 95))
    return {
        "exposure_mean": round(float(g.mean()), 2),
        "exposure_p5": round(float(p5), 2),
        "exposure_p95": round(float(p95), 2),
        "dark_clipped": round(float((g <= 5).mean()), 4),
        "bright_clipped": round(float((g >= 250).mean()), 4),
    }


def measure(path: str | Path) -> dict:
    """Todas las métricas de una imagen, sin umbrales."""
    with Image.open(path) as img:
        quality, fit_error = estimate_jpeg_quality(img)
        original_size = img.size
        g = canonical_gray(img)
    focus, focus_full = focus_metrics(g)
    return {
        "original_size": original_size,
        "canonical_size": (g.shape[1], g.shape[0]),
        "focus": round(focus, 3),
        "focus_full_image": round(focus_full, 3),
        "is_jpeg": quality is not None,
        "jpeg_quality": quality,
        "jpeg_quality_fit_error": fit_error,
        **exposure_stats(g),
    }


def _side(side: str | ImageSide) -> ImageSide:
    """La cara como ImageSide; solo valen anverso y reverso."""
    side = ImageSide(side)
    if side not in (ImageSide.FRONT, ImageSide.BACK):
        raise ValueError(f"el filtro de calidad mide una cara (front o back), no {side.value}")
    return side


def _assess(path: str | Path | None, side: ImageSide,
            focus_threshold: float, jpeg_quality_threshold: float) -> StepOutcome:
    """Mide la cara y la compara con los umbrales."""
    provenance = Provenance(image=side)
    if path is None or not Path(path).is_file():
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.INPUT_NOT_PROVIDED,
                           provenance=provenance, detail=f"no hay imagen: {path}")

    m = measure(path)
    focus_below = m["focus"] < focus_threshold
    jpeg_below = (m["jpeg_quality"] < jpeg_quality_threshold
                  if m["jpeg_quality"] is not None else None)
    evidence = ImageQualityEvidence(
        side=side.value, focus_threshold=focus_threshold, focus_below=focus_below,
        jpeg_quality_threshold=jpeg_quality_threshold, jpeg_quality_below=jpeg_below, **m)

    below = []
    if focus_below:
        below.append(f"enfoque {m['focus']:.1f} < {focus_threshold:g}")
    if jpeg_below:
        below.append(f"calidad JPEG {m['jpeg_quality']} < {jpeg_quality_threshold:g}")
    if below:
        return StepOutcome(status=StepStatus.FAILED,
                           reason_code=FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD,
                           evidence=evidence, provenance=provenance,
                           detail="Por debajo del umbral: " + "; ".join(below) + ".")
    if jpeg_below is None:
        # El enfoque pasa, pero sin la otra métrica no se puede decir que baste.
        return StepOutcome(status=StepStatus.NOT_EVALUABLE,
                           reason_code=CauseCode.METRIC_NOT_AVAILABLE,
                           evidence=evidence, provenance=provenance,
                           detail="La imagen no es JPEG: no hay métrica de compresión.")
    return StepOutcome(status=StepStatus.PASSED, evidence=evidence, provenance=provenance)


def assess_image_quality(
    path: str | Path | None,
    side: str | ImageSide,
    *,
    focus_threshold: float = FOCUS_THRESHOLD,
    jpeg_quality_threshold: float = JPEG_QUALITY_THRESHOLD,
    strict: bool | None = None,
) -> StepResult:
    """Filtro de calidad de una cara como StepResult.

    FAILED si alguna métrica queda por debajo; NOT_EVALUABLE si falta una métrica o la
    imagen; PASSED si todas pasan.
    """
    return run_step(StepId.IMAGE_QUALITY, _assess, path, _side(side),
                    focus_threshold, jpeg_quality_threshold, strict=strict)
