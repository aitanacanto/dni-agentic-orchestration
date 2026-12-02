"""Cajas del OCR dibujadas sobre la imagen, para la web."""
from __future__ import annotations

from PIL import Image, ImageDraw

# Color del borde según la confianza de la palabra.
HIGH_CONFIDENCE = 0.85    # verde
MEDIUM_CONFIDENCE = 0.65  # ámbar; por debajo, rojo
COLORS = {"high": "#10b981", "medium": "#f59e0b", "low": "#ef4444"}


def annotate_image_with_words(image_path: str, words: list[dict], output_path: str,
                              min_confidence: float = 0.5) -> None:
    """Dibuja la caja de cada palabra con confianza >= min_confidence y guarda un JPEG (85)."""
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as exc:
        raise RuntimeError(f"No se pudo abrir la imagen '{image_path}': {exc}") from exc

    stroke = max(2, min(4, img.width // 200))
    draw = ImageDraw.Draw(img)
    for word in words:
        if not word or word.get("bbox") is None:
            continue
        confidence = word.get("confidence") or 0.0
        if confidence < min_confidence:
            continue
        box = [float(word["bbox"].get(k, 0)) for k in ("x_min", "y_min", "x_max", "y_max")]
        draw.rectangle(box, outline=_color(confidence), width=stroke)

    img.save(output_path, format="JPEG", quality=85)


def _color(confidence: float) -> str:
    """Color del borde para una confianza."""
    if confidence >= HIGH_CONFIDENCE:
        return COLORS["high"]
    if confidence >= MEDIUM_CONFIDENCE:
        return COLORS["medium"]
    return COLORS["low"]
