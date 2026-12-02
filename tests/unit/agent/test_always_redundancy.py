"""Nodo del B ampliado (B4): las relecturas de redundancias del anverso, siempre.
Sin PaddleOCR: el OCR del recorte es un doble."""
from __future__ import annotations

from src.agentic.nodes.always_redundancy_nodes import make_always_redundancy_node
from src.agentic.policy import DISCARD, RECOVER
from tests.helpers import word

LATERAL = word("99999999R", 41, 132, 194, 159)
PRINCIPAL = word("99999999R", 520, 120, 741, 170)
VALIDEZ = word("VALIDEZ", 586, 368, 645, 386)


def ocr(fecha="02 06 2031", nif="99999999R"):
    """Validez (sin desenfoque) o NIF principal (con desenfoque), según los parámetros."""
    def fn(crop, params):
        """OCR simulado: el NIF en los recortes desenfocados y la fecha en el resto."""
        return [(nif if params.blur_sigma else fecha, (5, 5, 200, 35))]
    return fn


def _state(path, *, labeled=None, occurrences=(LATERAL,), injected=None):
    """Estado del grafo con la validez y las apariciones del NIF del anverso."""
    return {"front_path": path, "reread_injected": injected or {},
            "front": {"words": [VALIDEZ, LATERAL], "fields": {
                "name": "CARMEN",
                "dates_by_label": {"expiry_date": labeled},
                "compact_dates": [{"value": "020631"}],
                "document_number_occurrences": [dict(o) for o in occurrences],
                "field_origins": {}}}}


def test_missing_appearances_are_recovered_and_incorporated(blank) -> None:
    node = make_always_redundancy_node(ocr())["reread_redundancias"]
    update, _ = node(_state(blank, injected={"given_name": ("CARMEN", "relectura_etiqueta")}))
    assert [(e["target"], e["action"], e["incorporated"]) for e in update["support_log"]] == [
        ("expiry_date", RECOVER, True), ("document_number_principal", RECOVER, True)]
    assert len(update["support_steps"]) == 2
    f = update["front"]["fields"]
    assert f["dates_by_label"]["expiry_date"] == "02/06/2031"
    assert [o["value"] for o in f["document_number_occurrences"]] == ["99999999R", "99999999R"]
    assert f["name"] == "CARMEN"                          # lo de la relectura de B se conserva
    assert set(update["reread_injected"]) == {"given_name", "expiry_date",
                                              "document_number_principal"}


def test_appearances_already_read_are_reread_and_discarded(blank) -> None:
    node = make_always_redundancy_node(ocr(fecha="02 06 2081"))["reread_redundancias"]
    update, note = node(_state(blank, labeled="02/06/2031", occurrences=(LATERAL, PRINCIPAL)))
    log = update["support_log"]
    assert [(e["target"], e["action"], e["discarded"]) for e in log] == [
        ("expiry_date", DISCARD, True), ("document_number_principal", DISCARD, True)]
    assert (log[0]["discrepancy"], log[1]["discrepancy"]) == (True, False)
    assert log[0]["previous"] == "02/06/2031" and log[0]["readings"] == ["02/06/2081"]
    assert update["support_steps"] == [] and "front" not in update
    assert update["reread_injected"] == {}
    assert "DISCREPA" in note
