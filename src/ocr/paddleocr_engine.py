"""Motor OCR de PaddleOCR, el que usa el sistema por defecto."""
from __future__ import annotations

import os

from src.ocr.base import BBox, OCREngine, OCRWord

# Modelos por nombre: con lang="es", PaddleOCR 3.5 elige PP-OCRv5_server_det,
# que en Windows con CPU no detecta nada.
DETECTION_MODEL = "PP-OCRv5_mobile_det"
RECOGNITION_MODEL = "latin_PP-OCRv5_mobile_rec"


def _ensure_paddle_cpu_mode() -> None:
    """Desactiva MKL-DNN, que falla en Windows. Hay que llamarla antes de importar paddleocr."""
    os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")


class PaddleOCREngine(OCREngine):
    """PaddleOCR PP-OCRv5 mobile en CPU. Las cajas salen en píxeles."""

    name = "paddleocr"

    def __init__(
        self,
        use_doc_orientation_classify: bool = False,
        use_doc_unwarping: bool = False,
        use_textline_orientation: bool = False,
    ) -> None:
        _ensure_paddle_cpu_mode()
        try:
            from paddleocr import PaddleOCR  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR no está instalado. Instala con: pip install -e .[ocr-paddle]"
            ) from exc

        self._ocr = PaddleOCR(
            text_detection_model_name=DETECTION_MODEL,
            text_recognition_model_name=RECOGNITION_MODEL,
            use_doc_orientation_classify=use_doc_orientation_classify,
            use_doc_unwarping=use_doc_unwarping,
            use_textline_orientation=use_textline_orientation,
        )

    def extract_words(self, image_path: str, min_confidence: float = 0.5) -> list[OCRWord]:
        result = self._ocr.predict(image_path)
        words: list[OCRWord] = []

        if not result:
            return words

        for page in result:
            texts: list[str] = page.get("rec_texts") or []
            scores: list[float] = page.get("rec_scores") or []
            polys = page.get("rec_polys") or []

            for text, score, poly in zip(texts, scores, polys):
                if score is None or score < min_confidence:
                    continue
                bbox = self._poly_to_bbox(poly)
                for token in text.split():
                    words.append(OCRWord(value=token, confidence=float(score), bbox=bbox))

        return words

    def engine_version(self) -> str:
        try:
            import paddleocr  # type: ignore[import]
            ver = getattr(paddleocr, "__version__", "unknown")
            return f"paddleocr-{ver}/{RECOGNITION_MODEL}"
        except ImportError:
            return "not-installed"

    @staticmethod
    def _poly_to_bbox(poly) -> BBox | None:
        """Caja que contiene el polígono de cuatro puntos."""
        try:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            return BBox(
                x_min=min(xs),
                y_min=min(ys),
                x_max=max(xs),
                y_max=max(ys),
            )
        except Exception:
            return None
