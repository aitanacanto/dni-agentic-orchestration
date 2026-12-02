"""Evaluación de los 27 documentos adversariales con uno de los sistemas.

Ejecuta el sistema sobre cada caso de data/synthetic (las imágenes salen de su
ground_truth.json, que solo se lee) y escribe en --out-dir:
    adversarial_summary.csv   una fila por documento
    adversarial_results.json  cabecera y resultado completo de cada documento

Sistemas (--system): A es el sistema base (DocumentPipeline.run); A_grafo, B, C, B4,
D_min, D y E van por el grafo (ver evaluate_degraded_set.py). Cada sistema, su carpeta:
    python scripts/system_evaluation/evaluate_adversarial_cases.py --system A --out-dir results/<carpeta>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)

SYNTHETIC_DIR = Path("data/synthetic")
CSV_NAME = "adversarial_summary.csv"
RESULTS_NAME = "adversarial_results.json"

# Modo del grafo de cada sistema; A es el pipeline directo, sin grafo.
GRAPH_MODES = {"A_grafo": "off", "B": "always", "C": "conditional", "B4": "always_all",
               "D_min": "agent_rules", "D": "agent_rules", "E": "agent_llm"}
SYSTEMS = ("A", *GRAPH_MODES)

# Las aceptaciones con alguna de estas sin evaluar se cuentan aparte.
FRONT_REDUNDANCIES = ("FRONT_NIF_CONSISTENCY", "FRONT_EXPIRY_CONSISTENCY",
                      "FRONT_SUPPORT_CONSISTENCY")

CSV_FIELDS = [
    "case_id", "expected_decision", "actual_decision", "score", "decision_mode",
    "expected_reason_codes", "actual_reason_codes",
    "expected_failing_verifications", "actual_failing_verifications",
    "matches_expected_decision", "matches_expected_diagnosis",
]


def iter_cases() -> Iterator[tuple[int, str, str | None, str | None, dict]]:
    """(nº de caso, etiqueta, anverso, reverso, ground truth) de cada documento, en orden.

    Un caso con variantes (mismo reverso, anversos distintos) da un documento por variante.
    """
    gt_files = sorted(SYNTHETIC_DIR.glob("case*/ground_truth.json"))
    for i, gt_path in enumerate(gt_files, 1):
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        case_id = gt.get("case_id", gt_path.parent.name)
        back = _clean_path(gt.get("back_image"))
        for variant in gt.get("variants") or [None]:
            if variant is None:
                yield i, case_id, _clean_path(gt.get("front_image")), back, gt
            else:
                label = _variant_label(case_id, str(variant.get("variant_id") or ""))
                yield i, label, _clean_path(variant.get("front_image")), back, gt


def _clean_path(value) -> str | None:
    """Ruta de un campo del ground truth, que puede llevar una nota detrás; None si no existe."""
    if not value or not isinstance(value, str):
        return None
    path = value.strip().split(" ")[0]  # 'ruta.jpg (espécimen original sin tocar)'
    return path if Path(path).is_file() else None


def _variant_label(case_id: str, variant_id: str) -> str:
    """case_17 con la variante 17a da case_17a, no case_1717a."""
    number = case_id.rsplit("_", 1)[-1]
    suffix = variant_id[len(number):] if variant_id.startswith(number) else variant_id
    return f"{case_id}{suffix}" if suffix else case_id


def run_evaluation(system: str = "A") -> tuple[list[dict], dict]:
    """Evalúa los 27 documentos con el sistema indicado. Devuelve las filas y los resultados."""
    runner = make_runner(system)
    rows: list[dict] = []
    results: dict = {"meta": _meta(system, runner), "cases": {}}

    for i, label, front, back, gt in iter_cases():
        if not front or not back:
            print(f"  [{i:2d}] {label}: SIN IMAGEN (front={front}, back={back}) -> saltado")
            continue

        result = runner.run(front, back)
        vr = result["validation_result"]
        case = _case_result(front, back, gt, result)
        results["meta"]["pipeline_version"] = vr.pipeline_version
        results["meta"]["ocr_engine"] = vr.model_versions.get("ocr")
        results["cases"][label] = case

        row = _csv_row(label, case, vr.score_documental)
        rows.append(row)
        flag = "OK" if row["matches_expected_diagnosis"] else (
            "~dec" if row["matches_expected_decision"] else "XX")
        print(f"  [{i:2d}] {label:10s} exp={row['expected_decision']:16s} "
              f"act={row['actual_decision']:16s} score={row['score']:3d} [{flag}] "
              f"nif_anverso={case['actual_front_nif_occurrences']} "
              f"fails={case['actual_failing_verifications']}", flush=True)

    return rows, results


def make_runner(system: str):
    """El pipeline para A y el grafo para el resto."""
    from src.pipeline.document_pipeline import DocumentPipeline

    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    if system not in GRAPH_MODES:
        return pipeline
    from src.agentic.graph import GraphRunner
    return GraphRunner.for_system(system, pipeline)


def _meta(system: str, runner) -> dict:
    """Cabecera de la ejecución: sistema, commit y comprobación del código del veredicto."""
    meta = {
        "system": system,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "head": git("rev-parse", "--short", "HEAD"),
        **decision_code_meta(BASELINE_TAG),
        "pipeline_version": None,
        "ocr_engine": None,
    }
    if system in GRAPH_MODES:
        from scripts.system_evaluation.evaluate_degraded_set import agent_meta
        meta.update(agent_meta(runner))
    return meta


def _case_result(front: str, back: str, gt: dict, result: dict) -> dict:
    """Lo esperado, lo obtenido y si coinciden, para un documento."""
    from src.decision.decision_model import DecisionModel

    vr = result["validation_result"]
    actual_decision = vr.decision.value
    actual_reason_codes = [r.code for r in vr.reasons]
    actual_failing = [v.code for v in vr.verifications if v.passed is False]
    not_evaluable = [v.code for v in vr.verifications if v.passed is None]
    actual_fcd = DecisionModel.mrz_failed_check_digits(vr.evidence.mrz)
    nif_occurrences = [
        o.get("value") for o in (result["front"]["fields"].get("document_number_occurrences") or [])
    ]

    expected_decision = gt.get("expected_decision")
    expected_rc = gt.get("expected_reason_codes") or []
    expected_fv = gt.get("expected_failing_verifications") or []
    expected_fcd = gt.get("expected_failing_check_digits") or []
    match_diagnosis = diagnosis_matches(
        {"decision": expected_decision, "failing_verifications": expected_fv,
         "reason_codes": expected_rc, "failing_check_digits": expected_fcd},
        {"decision": actual_decision, "failing_verifications": actual_failing,
         "reason_codes": actual_reason_codes, "failing_check_digits": actual_fcd},
    )

    case = {
        "front_image": Path(front).as_posix(),
        "back_image": Path(back).as_posix(),
        "expected_decision": expected_decision,
        "expected_reason_codes": expected_rc,
        "expected_failing_verifications": expected_fv,
        "expected_failing_check_digits": expected_fcd,
        "actual_decision": actual_decision,
        "actual_score_documental": round(vr.score_documental, 4),
        "actual_decision_mode": vr.decision_mode,
        "actual_reason_codes": actual_reason_codes,
        "actual_failing_verifications": actual_failing,
        "actual_not_evaluable_verifications": not_evaluable,
        "actual_failing_check_digits": actual_fcd,
        "actual_front_nif_occurrences": nif_occurrences,
        "verification_status": {v.code: _verification_status(v.passed) for v in vr.verifications},
        "matches_expected_decision": actual_decision == expected_decision,
        "matches_acceptable_decision": acceptable_decision_matches(gt, actual_decision),
        "matches_expected_diagnosis": match_diagnosis,
        **_support_info(result),
    }
    if gt.get("acceptable_decisions"):
        case["acceptable_decisions"] = gt["acceptable_decisions"]
    return case


def _csv_row(label: str, case: dict, score_documental: float) -> dict:
    """Fila del CSV de un documento."""
    return {
        "case_id": label,
        "expected_decision": case["expected_decision"],
        "actual_decision": case["actual_decision"],
        "score": round(score_documental * 100),
        "decision_mode": case["actual_decision_mode"],
        "expected_reason_codes": ";".join(case["expected_reason_codes"]),
        "actual_reason_codes": ";".join(case["actual_reason_codes"]),
        "expected_failing_verifications": ";".join(case["expected_failing_verifications"]),
        "actual_failing_verifications": ";".join(case["actual_failing_verifications"]),
        "matches_expected_decision": case["matches_expected_decision"],
        "matches_expected_diagnosis": case["matches_expected_diagnosis"],
    }


def _verification_status(passed) -> str:
    """passed, failed o not_evaluable."""
    return {True: "passed", False: "failed"}.get(passed, "not_evaluable")


def acceptable_decision_matches(gt: dict, actual_decision: str) -> bool:
    """La decisión está entre las aceptables del caso o, si no declara ninguna, es la esperada.

    Las aceptables solo las llevan casos cuyo diseño ya admitía otra decisión, como un
    control auténtico degradado que sale en revisión manual.
    """
    acceptable = gt.get("acceptable_decisions")
    if acceptable:
        return actual_decision in acceptable
    return actual_decision == gt.get("expected_decision")


def diagnosis_matches(expected: dict, actual: dict) -> bool:
    """Mismo veredicto y todo lo esperado presente (verificaciones, motivos y dígitos)."""
    if expected["decision"] != actual["decision"]:
        return False
    lists = ("failing_verifications", "reason_codes", "failing_check_digits")
    return all(set(expected[key]).issubset(actual[key]) for key in lists)


def _support_info(result: dict) -> dict:
    """Qué hicieron las funciones de apoyo (vacío en A y A_grafo, que no las tienen)."""
    log = result.get("support_log") or []
    agent = {}
    if "agent_log" in result:  # solo D y E
        agent = {"agent_profile": result["agent_profile"], "agent_log": result["agent_log"],
                 "avisos": result["avisos"]}
    return {
        "quality_below": result.get("quality_below") or [],
        "support_actions": [
            {"function": e["function"], "target": e["target"], "action": e["action"],
             "status": e.get("status"), "value": e.get("value")}
            for e in log
        ],
        "reread_incorporated": [e["target"] for e in log if e.get("incorporated")],
        "reread_discrepancies": [e["target"] for e in log if e.get("discrepancy")],
        **agent,
    }


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_results(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def print_summary(rows: list[dict], results: dict) -> None:
    n = len(rows)
    decision_hits = sum(1 for r in rows if r["matches_expected_decision"])
    acceptable_hits = sum(1 for c in results["cases"].values() if c["matches_acceptable_decision"])
    diagnosis_hits = sum(1 for r in rows if r["matches_expected_diagnosis"])
    print("\n" + "=" * 60)
    print("RESUMEN EVALUACION ADVERSARIAL")
    print("=" * 60)
    print(f"Casos evaluados            : {n}")
    print(f"Aciertos de VEREDICTO      : {decision_hits}/{n}")
    print(f"Decision ACEPTABLE         : {acceptable_hits}/{n}")
    print(f"Aciertos de DIAGNOSTICO    : {diagnosis_hits}/{n}")

    accepted = {k: c for k, c in results["cases"].items() if c["actual_decision"] == "valido"}
    unchecked = {}
    for label, case in accepted.items():
        pending = [v for v in FRONT_REDUNDANCIES
                   if case["verification_status"].get(v) == "not_evaluable"]
        if pending:
            unchecked[label] = pending
    print(f"Aceptaciones con redundancias sin comprobar: {len(unchecked)}/{len(accepted)}")
    for label, pending in unchecked.items():
        print(f"    {label}: {', '.join(pending)}")

    fail_decision = [r["case_id"] for r in rows if not r["matches_expected_decision"]]
    fail_diagnosis = [r["case_id"] for r in rows
                      if r["matches_expected_decision"] and not r["matches_expected_diagnosis"]]
    print(f"\nFallan VEREDICTO           : {fail_decision or 'ninguno'}")
    print(f"Aciertan veredicto pero NO diagnostico: {fail_diagnosis or 'ninguno'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="carpeta de salida del CSV y del JSON de resultados")
    parser.add_argument("--system", default="A", choices=SYSTEMS,
                        help="sistema a evaluar (por defecto el base)")
    args = parser.parse_args()

    print(f"Evaluando conjunto adversarial completo con el sistema {args.system}...")
    rows, results = run_evaluation(system=args.system)
    csv_path = args.out_dir / CSV_NAME
    results_path = args.out_dir / RESULTS_NAME
    write_csv(rows, csv_path)
    write_results(results, results_path)
    print(f"\nCSV: {csv_path}\nResultados: {results_path}")
    print_summary(rows, results)
