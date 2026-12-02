"""Sonda de las redundancias del anverso: lo que no necesita OCR (valores impresos
según el ground truth, documentos y resumen)."""
from __future__ import annotations

from collections import Counter

from scripts.component_evaluation import probe_front_redundancies as probe


def test_the_81_documents_with_their_case_label_and_role() -> None:
    docs = probe.documentos()
    assert Counter(d["set"] for d in docs) == {"adversarial": 27, "degradado": 54}
    roles = Counter(d["role"] for d in docs)
    assert roles["autentico"] + roles["control_base"] == 12
    assert {d["label"] for d in docs if d["id"].startswith("case_19a")} == {"case_19a"}


def test_printed_values_come_from_the_ground_truth() -> None:
    assert probe.impreso("case_21", "expiry_date") == "02/06/2031"
    assert probe.impreso("case_19a", "expiry_date") == "02/06/2028"
    assert probe._expiry_consistent("case_09")          # cambio coherente en las dos
    assert not probe._expiry_consistent("case_19a")
    assert not probe._expiry_consistent("case_19b")
    assert probe.impreso("case_18a", "nif_principal") == "99999999R"
    assert probe._nif_consistent("case_12") and probe._nif_consistent("case_21")
    assert not probe._nif_consistent("case_18a") and not probe._nif_consistent("case_18b")


def _row(doc_id, role, *, reading, expected="02/06/2031", consecuencia=None, falsa=False,
         det=False):
    """Fila de la sonda de la validez del anverso."""
    return {"id": doc_id, "role": role, "field": "expiry_date", "necesaria": True,
            "aplicable": True, "actual": None, "reading": reading, "expected": expected,
            "correct": None if reading is None else reading == expected,
            "cause": None if reading else "FIELD_NOT_FOUND", "consecuencia": consecuencia,
            "falsa_alarma": falsa, "deteccion": det, "discrepa_de_la_lectura": False,
            "duration_ms": 10.0}


def test_summary_separates_false_alarms_in_authentic_documents() -> None:
    rows = [_row("case_21", "autentico", reading="02/06/2031", consecuencia="coincide"),
            _row("case_22", "control_base", reading="02/06/2081", consecuencia="difiere",
                 falsa=True),
            _row("case_19a", "manipulado", reading="02/06/2028", expected="02/06/2028",
                 consecuencia="difiere", det=True),
            _row("case_13", "manipulado", reading=None)]
    s = probe.summarize(rows, ["expiry_date"])["expiry_date"]
    assert (s["aplicables"], s["recuperadas"], s["correctas"]) == (4, 3, 2)
    assert s["erroneas"] == [("case_22", "02/06/2081", "02/06/2031")]
    assert s["falsas_alarmas_autenticos"] == ["case_22"]
    assert s["detecciones"] == ["case_19a"] and s["coincidencias"] == ["case_21"]
    assert s["sin_recuperar_por_causa"] == {"FIELD_NOT_FOUND": 1}
    assert s["coste_ms_media"] == 10.0
