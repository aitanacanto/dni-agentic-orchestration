"""Filtro de calidad de imagen (src/quality). Imágenes generadas en el test, sin OCR."""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageFilter
from pydantic import ValidationError

from scripts.component_evaluation.evaluate_image_quality import derive_threshold
from src.contract import (
    CauseCode,
    FailureCode,
    ImageSide,
    Provenance,
    StepId,
    StepKind,
    StepResult,
    StepStatus,
)
from src.quality.image_quality import (
    assess_image_quality,
    canonical_gray,
    estimate_jpeg_quality,
    focus_metrics,
)


def _pattern(width: int = 1000, height: int = 636) -> Image.Image:
    """Bloques blancos y negros de 6 px: bordes nítidos en toda la imagen."""
    rng = np.random.default_rng(0)
    cells = rng.integers(0, 2, size=(height // 6 + 1, width // 6 + 1), dtype=np.uint8) * 255
    arr = np.kron(cells, np.ones((6, 6), dtype=np.uint8))[:height, :width]
    return Image.fromarray(arr).convert("RGB")


def _save(img: Image.Image, path, fmt: str = "JPEG", **kw):
    """Guarda la imagen en el formato indicado y devuelve su ruta."""
    img.save(path, fmt, **kw)
    return path


def test_focus_decreases_with_blur() -> None:
    img = _pattern()
    values = [focus_metrics(canonical_gray(img.filter(ImageFilter.GaussianBlur(radius=s))))[0]
              for s in (0, 1, 2, 3, 4)]
    assert values == sorted(values, reverse=True)
    assert len(set(values)) == len(values)


def test_focus_is_measured_at_canonical_size() -> None:
    """La misma imagen a otro tamaño se mide sobre el mismo ancho canónico."""
    img = _pattern()
    g = canonical_gray(img.resize((1327, 844)))
    assert g.shape[1] == 1000


@pytest.mark.parametrize("quality", [5, 10, 20, 30, 50, 75, 90, 95])
def test_jpeg_quality_estimate_matches_saved_quality(quality) -> None:
    buf = io.BytesIO()
    _pattern().save(buf, "JPEG", quality=quality)
    buf.seek(0)
    estimated, fit_error = estimate_jpeg_quality(Image.open(buf))
    assert abs(estimated - quality) <= 1
    assert fit_error is not None


def test_non_jpeg_has_no_compression_metric_and_is_not_evaluable(tmp_path) -> None:
    path = _save(_pattern(), tmp_path / "front.png", "PNG")
    r = assess_image_quality(path, "front")
    assert r.evidence.is_jpeg is False
    assert r.evidence.jpeg_quality is None and r.evidence.jpeg_quality_below is None
    assert r.evidence.focus_below is False
    # Falta una métrica con umbral: no se sabe, no es un FAILED.
    assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE, CauseCode.METRIC_NOT_AVAILABLE)


def test_non_jpeg_out_of_focus_still_fails(tmp_path) -> None:
    path = _save(_pattern().filter(ImageFilter.GaussianBlur(radius=8)), tmp_path / "b.png", "PNG")
    r = assess_image_quality(path, "back")
    assert (r.status, r.reason_code) == (StepStatus.FAILED,
                                         FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD)
    assert r.evidence.focus_below is True


class TestContract:
    def test_sharp_image_passes_with_its_evidence(self, tmp_path) -> None:
        r = assess_image_quality(_save(_pattern(), tmp_path / "f.jpg", quality=90), "front")
        assert r.step_id is StepId.IMAGE_QUALITY and r.kind is StepKind.SUPPORT
        assert r.status is StepStatus.PASSED and r.reason_code is None
        assert r.provenance.image is ImageSide.FRONT and r.evidence.side == "front"
        assert r.evidence.jpeg_quality == 90 and r.evidence.canonical_size == (1000, 636)
        assert r.duration_ms is not None

    def test_failed_on_compression_is_conclusive(self, tmp_path) -> None:
        r = assess_image_quality(_save(_pattern(), tmp_path / "f.jpg", quality=5), "back",
                                 jpeg_quality_threshold=10)
        assert (r.status, r.reason_code, r.conclusive) == (
            StepStatus.FAILED, FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD, True)
        assert r.evidence.jpeg_quality_below is True and r.evidence.jpeg_quality_threshold == 10
        assert "calidad JPEG" in r.detail

    def test_json_round_trip(self, tmp_path) -> None:
        r = assess_image_quality(_save(_pattern(), tmp_path / "f.jpg", quality=5), "back")
        back = StepResult.model_validate_json(r.model_dump_json())
        assert back == r and type(back.evidence) is type(r.evidence)

    def test_missing_image_is_not_evaluable(self, tmp_path) -> None:
        r = assess_image_quality(tmp_path / "no_existe.jpg", "front")
        assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE,
                                             CauseCode.INPUT_NOT_PROVIDED)

    def test_only_one_face_per_step(self) -> None:
        with pytest.raises(ValueError, match="una cara"):
            assess_image_quality("x.jpg", "both")

    def test_kind_is_support_not_check(self, tmp_path) -> None:
        r = assess_image_quality(_save(_pattern(), tmp_path / "f.jpg", quality=90), "front")
        with pytest.raises(ValidationError, match="es de tipo"):
            StepResult(**{**r.model_dump(), "kind": StepKind.CHECK,
                          "provenance": Provenance(image=ImageSide.FRONT)})

    def test_failure_code_belongs_to_image_quality(self, tmp_path) -> None:
        r = assess_image_quality(_save(_pattern(), tmp_path / "f.jpg", quality=90), "front")
        with pytest.raises(ValidationError, match="pertenece a IMAGE_QUALITY"):
            StepResult(step_id=StepId.NIF_MOD23, kind=StepKind.CHECK, status=StepStatus.FAILED,
                       reason_code=FailureCode.IMAGE_QUALITY_BELOW_THRESHOLD,
                       evidence=r.evidence, provenance=r.provenance)


def test_derive_threshold_sits_near_the_last_target() -> None:
    # Desenfoque: 24,6 (no marcar), 12,4 (no marcar), 7,5 y 3,7 (marcar).
    pts = [(264.0, False), (24.6, False), (12.4, False), (7.5, True), (3.7, True)]
    t = derive_threshold(pts, margin=0.25)
    assert t["last_target"] == 7.5 and t["next_safe"] == 12.4
    assert t["threshold"] == pytest.approx(7.5 + 0.25 * (12.4 - 7.5))
    assert derive_threshold([(10.0, False)])["threshold"] is None
