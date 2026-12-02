"""Relectura dirigida (src/reread). Sin PaddleOCR: el OCR del recorte es un doble."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.contract import (
    FAILURE_CODES,
    CauseCode,
    ImageSide,
    Provenance,
    StepId,
    StepKind,
    StepResult,
    StepStatus,
)
from src.contract.evidence import RereadParams
from src.reread.field_reread import FIELD_REGIONS_REF, locate_region, reread_field
from tests.helpers import word

PARAMS = RereadParams(upscale=2.0)
TALL = 60  # altura de un valor en el recorte ampliado x2 (el mínimo es 36)


APELLIDOS = word("APELLIDOS", 401, 176, 474, 190)
ESP = word("ESP", 522, 330, 575, 357)


def _ocr(*lines):
    """OCR del recorte que devuelve siempre las mismas líneas."""
    return lambda crop, params: list(lines)


class TestContract:
    def test_recovered_field_is_passed_with_provenance(self, blank) -> None:
        r = reread_field("given_name", blank, [ESP], params=PARAMS,
                         ocr_fn=_ocr(("CARMEN", (10, 10, 200, 10 + TALL))))
        assert (r.step_id, r.kind, r.status) == (StepId.FIELD_REREAD, StepKind.SUPPORT,
                                                 StepStatus.PASSED)
        ev = r.evidence
        assert (ev.field, ev.strategy, ev.obtained_text) == ("given_name", "posicion", "CARMEN")
        assert ev.previous_text is None and ev.params == PARAMS
        assert r.provenance.attempt == 1 and r.provenance.image is ImageSide.FRONT
        assert r.provenance.region == ev.region and r.provenance.method == "relectura_posicion"
        assert StepResult.model_validate_json(r.model_dump_json()) == r

    def test_reread_has_no_failure_codes(self) -> None:
        assert not [c for c, info in FAILURE_CODES.items() if info.step_id is StepId.FIELD_REREAD]

    def test_reread_cannot_be_a_check(self, blank) -> None:
        r = reread_field("surnames", blank, [ESP], params=PARAMS, ocr_fn=_ocr())
        with pytest.raises(ValidationError, match="es de tipo"):
            StepResult(**{**r.model_dump(), "kind": StepKind.CHECK,
                          "provenance": Provenance(image=ImageSide.FRONT)})


def test_never_rereads_a_field_already_read(blank) -> None:
    """Regla 1: solo recupera; un campo leído no se vuelve a leer."""
    with pytest.raises(ValueError, match="ya se leyó"):
        reread_field("given_name", blank, [ESP], previous_value="CARMEN",
                     ocr_fn=_ocr(("JUAN", (10, 10, 200, 10 + TALL))))


def test_two_readings_of_the_same_line_are_kept_and_none_chosen(blank) -> None:
    """Regla 2: dos lecturas distintas del mismo campo se registran; no se elige."""
    r = reread_field("given_name", blank, [ESP], params=PARAMS, ocr_fn=_ocr(
        ("CARMEN", (10, 10, 200, 10 + TALL)), ("CARMFN", (12, 11, 201, 11 + TALL))))
    assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE, CauseCode.AMBIGUOUS_READING)
    assert set(r.evidence.readings) == {"CARMEN", "CARMFN"}
    assert r.evidence.obtained_text is None


def test_no_region_without_label_anchors_or_flag(blank) -> None:
    r = reread_field("given_name", blank, [word("CARMEN", 397, 272, 508, 303)],
                     ocr_fn=_ocr(("CARMEN", (10, 10, 200, 10 + TALL))))
    assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE, CauseCode.REGION_NOT_FOUND)
    assert r.evidence is None


def test_empty_crop_is_not_evaluable_not_failed(blank) -> None:
    r = reread_field("surnames", blank, [APELLIDOS], params=PARAMS, ocr_fn=_ocr())
    assert (r.status, r.reason_code) == (StepStatus.NOT_EVALUABLE, CauseCode.FIELD_NOT_FOUND)


def test_label_fragments_are_not_values(blank) -> None:
    """Una detección con altura de etiqueta (parte de NOMBRE) no entra en el valor."""
    r = reread_field("given_name", blank, [APELLIDOS], params=PARAMS, ocr_fn=_ocr(
        ("SRE", (10, 0, 60, 20)), ("CARMEN", (10, 30, 200, 30 + TALL))))
    assert r.evidence.obtained_text == "CARMEN"
    assert r.evidence.ocr_lines == ("SRE", "CARMEN")


def test_surnames_ignore_structure_labels_but_keep_espanola(blank) -> None:
    r = reread_field("surnames", blank, [APELLIDOS], params=PARAMS, ocr_fn=_ocr(
        ("ESPAÑOLA", (10, 10, 300, 10 + TALL)), ("ESPAÑOLA", (10, 80, 300, 80 + TALL)),
        ("NOMBRE", (10, 150, 200, 150 + TALL))))
    assert r.evidence.obtained_text == "ESPAÑOLA ESPAÑOLA"


class TestLocalization:
    IMG = np.full((636, 1000, 3), 255, np.uint8)

    def test_label_strategy_first(self) -> None:
        loc = locate_region("surnames", self.IMG, [APELLIDOS, ESP])
        assert (loc.strategy, loc.anchors) == ("etiqueta", ("APELLIDOS",))
        assert loc.region == (385, 185, 700, 257)

    def test_position_strategy_from_specimen_constants(self) -> None:
        loc = locate_region("given_name", self.IMG, [ESP])
        assert (loc.strategy, loc.anchors) == ("posicion", ("ESP",))
        assert loc.region == tuple(int(v) for v in FIELD_REGIONS_REF["given_name"])

    def test_anchor_shift_follows_the_image(self) -> None:
        moved = word("ESP", 522, 340, 575, 367)  # 10 px más abajo
        loc = locate_region("given_name", self.IMG, [moved])
        assert loc.region[1] == FIELD_REGIONS_REF["given_name"][1] + 10

    def test_implausible_fuzzy_anchor_is_ignored(self) -> None:
        """NACIONAL (título) se parece a NACIONALIDAD pero está ~220 px más arriba."""
        title = word("NACIONAL", 480, 90, 600, 115)
        assert locate_region("given_name", self.IMG, [title]) is None
