"""Efecto del filtro de calidad sobre las verificaciones.

El filtro mide las caras al principio del grafo, antes de leerlas. Su efecto se aplica
aquí, después de construir las verificaciones y antes de decidir: las que leen de una
cara por debajo del umbral quedan sin evaluar. La decisión es la del modelo, sin cambios.
"""
from __future__ import annotations

from src.contract import ImageSide, StepId
from src.decision.decision_model import DecisionModel

_CROSS = {"CROSS_NIF", "CROSS_NAME", "CROSS_SUPPORT", "CROSS_SEX", "CROSS_BIRTHDATE"}
_CHECKS = {s.value for s in StepId} - {"IMAGE_QUALITY", "FIELD_REREAD"}

# Verificaciones que leen de cada cara: del anverso, todas menos MRZ_ICAO; del reverso,
# MRZ_ICAO y las cruzadas.
VERIFICATIONS_BY_FACE: dict[str, frozenset[str]] = {
    "front": frozenset(_CHECKS - {"MRZ_ICAO"}),
    "back": frozenset({"MRZ_ICAO"} | _CROSS),
}
_FACE_NAME = {"front": "anverso", "back": "reverso"}
_SIDE_OF_FACES = {
    frozenset({"front"}): ImageSide.FRONT,
    frozenset({"back"}): ImageSide.BACK,
    frozenset({"front", "back"}): ImageSide.BOTH,
}


def quality_marks(below: frozenset[str] | set[str]) -> dict[str, ImageSide]:
    """{verificación: cara por debajo del umbral de la que lee} (BOTH si son las dos)."""
    marks: dict[str, set[str]] = {}
    for face in below:
        for code in VERIFICATIONS_BY_FACE[face]:
            marks.setdefault(code, set()).add(face)
    return {code: _SIDE_OF_FACES[frozenset(faces)] for code, faces in marks.items()}


class QualityMarkingModel(DecisionModel):
    """Modelo de decisión cuyas verificaciones respetan el filtro de calidad.

    `below` son las caras por debajo del umbral del documento en curso; el grafo la fija
    antes de cada decisión.
    """

    below: frozenset[str] = frozenset()

    def build_verifications(self, *args, **kwargs):
        """Las verificaciones del modelo, sin evaluar las que leen de una cara por debajo."""
        verifications = super().build_verifications(*args, **kwargs)
        marks = quality_marks(self.below)
        if not marks:
            return verifications
        faces = " y ".join(_FACE_NAME[f] for f in ("front", "back") if f in self.below)
        marked = []
        for v in verifications:
            if v.code not in marks:
                marked.append(v)
                continue
            marked.append(v.model_copy(update={
                "passed": None,
                "message": (f"No evaluable: la imagen del {faces} está por debajo del umbral "
                            f"de calidad. Lectura: {v.message}"),
            }))
        return marked
