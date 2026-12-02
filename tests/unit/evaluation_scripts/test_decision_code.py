"""Comprobación del código del veredicto por árbol sintáctico (decision_code.py).

Un cambio de documentación (docstrings, comentarios) no es un cambio de código; un
umbral o un mensaje de motivo sí lo son.
"""
from __future__ import annotations

from scripts.system_evaluation.decision_code import (
    DECISION_CODE,
    decision_code_meta,
)
from scripts.system_evaluation.decision_code import (
    _without_docstrings as without_docstrings,
)

ORIGINAL = '''"""Módulo de ejemplo."""
LIMIT = 0.85  # umbral


class Model:
    """Clase de ejemplo."""

    def decide(self, score):
        """Decide."""
        # comentario
        return "valido" if score >= LIMIT else "revision_manual"
'''


def test_docstrings_and_comments_are_not_code() -> None:
    edited = (ORIGINAL.replace("Módulo de ejemplo.", "Otro docstring del módulo.")
              .replace("Clase de ejemplo.", "Otro de la clase.")
              .replace('"""Decide."""', '"""Otro del método,\n        en dos líneas."""')
              .replace("# comentario", "# comentario distinto")
              .replace("# umbral", ""))
    assert without_docstrings(edited) == without_docstrings(ORIGINAL)


def test_a_docstring_added_to_an_empty_module_is_not_code() -> None:
    assert without_docstrings('"""Módulo de decisión."""\n') == without_docstrings("")


def test_a_threshold_is_code() -> None:
    assert without_docstrings(ORIGINAL.replace("0.85", "0.86")) != without_docstrings(ORIGINAL)


def test_a_reason_message_is_code() -> None:
    edited = ORIGINAL.replace('"revision_manual"', '"invalido"')
    assert without_docstrings(edited) != without_docstrings(ORIGINAL)


def test_meta_key_follows_the_tag() -> None:
    """La clave de la cabecera lleva la etiqueta; sin etiqueta, el valor es None."""
    meta = decision_code_meta("etiqueta-que-no-existe", report=False)
    assert meta == {"decision_code_semantic_changes_since_etiqueta_que_no_existe": None}


def test_the_web_is_not_decision_code() -> None:
    assert not any(p.startswith("web") for p in DECISION_CODE)
