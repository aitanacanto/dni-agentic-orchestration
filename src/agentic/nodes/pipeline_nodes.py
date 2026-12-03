"""Nodos que envuelven los pasos del pipeline, sin lógica nueva.

Cada nodo llama al mismo método que DocumentPipeline.run(), en el mismo orden: si run()
cambia, estos nodos tienen que cambiar igual.
"""
from __future__ import annotations

from src.agentic.nodes.support_nodes import apply_reread_to_evidence
from src.agentic.quality_gate import quality_marks
from src.contract.legacy_adapter import adapt_verifications
from src.mrz.td1_parser import parse_mrz_from_back
from src.pipeline.document_pipeline import empty_back_result, mean_confidence
from src.validation.cross_validation import cross_validate

# Orden del grafo lineal: el de run().
LINEAR_ORDER = ["read_front", "read_back", "merge", "parse_mrz", "validate",
                "build_evidence", "decide", "document_version", "assemble", "contract"]

# Claves del dict que devuelven run() y el grafo.
OUTPUT_KEYS = ("front", "back", "merged_fields", "validation", "document_version",
               "validation_result")


def make_nodes(pipeline, decision_model=None) -> dict:
    """Nodos del pipeline ligados a una instancia de DocumentPipeline.

    `decision_model` es el del pipeline (A) o un QualityMarkingModel (de B a E), que aplica
    el efecto del filtro de calidad; la decisión es la misma.
    """
    decision_model = decision_model or pipeline.decision_model
    with_support = decision_model is not pipeline.decision_model

    def read_front(state: dict) -> tuple[dict, str]:
        front = pipeline.process_single(state["front_path"], side="front")
        return {"front": front}, f"{len(front.get('words') or [])} palabras"

    def read_back(state: dict) -> tuple[dict, str]:
        if not state.get("back_path"):
            return {"back": empty_back_result()}, "sin reverso"
        back = pipeline.process_single(state["back_path"], side="back")
        return {"back": back}, f"{len(back.get('words') or [])} palabras"

    def merge(state: dict) -> tuple[dict, str]:
        merged = pipeline.merge_fields(state["front"]["fields"], state["back"]["fields"])
        return {"merged_fields": merged}, ""

    def parse_mrz(state: dict) -> tuple[dict, str]:
        mrz = None
        if state.get("back_path"):
            mrz = parse_mrz_from_back(
                state["back"].get("clean_text") or "",
                nif=state["front"]["fields"].get("document_number"),
                support_number=state["front"]["fields"].get("support_number"),
            )
        update = {"mrz": mrz}
        if mrz is not None:
            update["merged_fields"] = {**state["merged_fields"], "mrz_detected": True}
        return update, f"line1={mrz.line1_source}" if mrz else "sin MRZ"

    def validate(state: dict) -> tuple[dict, str]:
        cross = cross_validate(state["front"]["fields"], state["back"]["fields"], state["mrz"])
        return {"validation": {"cross_validation": cross}}, ""

    def build_evidence(state: dict) -> tuple[dict, str]:
        front_words = state["front"].get("words", [])
        evidence = pipeline.build_evidence(
            state["front"]["fields"],
            state["back"]["fields"],
            state["merged_fields"],
            state["mrz"],
            state["front"].get("clean_text", ""),
            front_ocr_confidence=mean_confidence(front_words),
            front_words=front_words,
        )
        injected = state.get("reread_injected") or {}
        if not injected:
            return {"evidence": evidence}, ""
        evidence = apply_reread_to_evidence(evidence, injected, state["mrz"])
        return {"evidence": evidence}, "con campos recuperados: " + ", ".join(injected)

    def decide(state: dict) -> tuple[dict, str]:
        if with_support:
            decision_model.below = frozenset(state.get("quality_below") or ())
        vr = decision_model.decide_full(
            state["merged_fields"],
            state["validation"],
            state["mrz"],
            state["evidence"],
            ocr_engine_name=pipeline.ocr.name,
            ocr_engine_version=pipeline.ocr.engine_version(),
            front_fields=state["front"]["fields"],
        )
        return {"validation_result": vr}, f"{vr.decision.value} ({vr.decision_mode})"

    def document_version(state: dict) -> tuple[dict, str]:
        # Informativa y después de decidir, como en run().
        version = pipeline.detect_document_version(
            state["front_path"], state["front"].get("words", []), state["front"]["fields"])
        return {"document_version": version}, str(version.get("version", ""))

    def assemble(state: dict) -> tuple[dict, str]:
        result = {
            "front": state["front"],
            "back": state["back"],
            "merged_fields": state["merged_fields"],
            "validation": state["validation"],
            "document_version": state["document_version"],
            "validation_result": state["validation_result"],
        }
        return {"result": result}, ""

    def contract(state: dict) -> tuple[dict, str]:
        # Las que dejó sin evaluar el filtro de calidad llevan esa causa.
        adapter_input = {
            "front": state["front"],
            "back": state["back"],
            "merged_fields": state["merged_fields"],
            "validation": state["validation"],
            "validation_result": state["validation_result"],
        }
        marks = quality_marks(state.get("quality_below") or ()) if with_support else {}
        steps = list(adapt_verifications(adapter_input, quality_marks=marks))
        update = {"verification_steps": steps, "steps": steps}
        if with_support and state.get("first_pass") is None:
            update["first_pass"] = _first_pass(state["validation_result"], steps)
        return update, f"{len(steps)} StepResult"

    return {
        "read_front": read_front,
        "read_back": read_back,
        "merge": merge,
        "parse_mrz": parse_mrz,
        "validate": validate,
        "build_evidence": build_evidence,
        "decide": decide,
        "document_version": document_version,
        "assemble": assemble,
        "contract": contract,
    }


def _first_pass(vr, steps: list) -> dict:
    """Decisión y estados antes de cualquier relectura, para medir qué cambió después."""
    return {
        "decision": vr.decision.value,
        "decision_mode": vr.decision_mode,
        "statuses": {s.step_id.value: (s.status.value,
                                       s.reason_code.value if s.reason_code else None)
                     for s in steps},
    }
