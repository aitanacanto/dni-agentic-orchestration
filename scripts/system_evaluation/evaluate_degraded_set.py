"""Evaluación de los 54 documentos degradados con uno de los sistemas.

Comprueba que las imágenes son las del manifest, ejecuta el sistema sobre cada
documento y escribe en --out-dir degraded_results.csv y degraded_results.json, con
las métricas del experimento. Cada sistema, su carpeta:
    python scripts/system_evaluation/evaluate_degraded_set.py --system A --out-dir results/<carpeta>
Con --resummarize se recalculan las métricas de una ejecución guardada.

Sistemas: A, el pipeline directo; A_grafo, el grafo sin apoyo (reproduce A); B, filtro
y relectura siempre; C, la política condicional; B4, B más las relecturas de las
redundancias; D_min, el bucle del agente con la regla de C (reproduce C); D, el bucle
con el planificador de reglas; E, el bucle con el planificador LLM (variables DVA_LLM_*).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
import warnings
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)

warnings.filterwarnings("ignore")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")  # antes de importar paddle

MANIFEST = Path("data/degraded/manifest.json")
CSV_NAME = "degraded_results.csv"
JSON_NAME = "degraded_results.json"

# Grupos de causas de "sin comprobar" (métrica 3); el resto va a "otras".
CAUSE_GROUPS = {
    "INSUFFICIENT_IMAGE_QUALITY": "calidad",
    "FIELD_NOT_FOUND": "campo_no_encontrado",
    "DEPENDENCY_NOT_EVALUABLE": "dependencia",
    "INVALID_COMPARISON_SOURCE": "origen_no_valido",
}
AUTHENTIC_ROLES = ("autentico", "control_base")
# Redundancias del anverso, fuera de las centrales (métrica 10).
FRONT_REDUNDANCIES = ("FRONT_NIF_CONSISTENCY", "FRONT_EXPIRY_CONSISTENCY",
                      "FRONT_SUPPORT_CONSISTENCY")


def _system_a() -> Callable[[str, str], dict]:
    """El pipeline directo, sin grafo."""
    from src.pipeline.document_pipeline import DocumentPipeline
    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    return pipeline.run


def _graph(system: str) -> Callable[[], Callable[[str, str], dict]]:
    """Fábrica del grafo de un sistema; se crea solo si se pide."""
    def factory() -> Callable[[str, str], dict]:
        from src.agentic.graph import GraphRunner
        from src.pipeline.document_pipeline import DocumentPipeline
        return GraphRunner.for_system(system, DocumentPipeline(ocr_engine="paddleocr")).run
    return factory


# Todos reciben (anverso, reverso) y devuelven el dict del pipeline.
SYSTEMS: dict[str, Callable[[], Callable[[str, str], dict]]] = {
    "A": _system_a,
    "A_grafo": _graph("A_grafo"),
    "B": _graph("B"),
    "C": _graph("C"),
    "B4": _graph("B4"),
    "D_min": _graph("D_min"),
    "D": _graph("D"),
    "E": _graph("E"),
    "E_libre": _graph("E_libre"),
    "D_lector": _graph("D_lector"),
}


def _sha256(path: Path) -> str:
    """Hash SHA-256 de un fichero."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_images(docs: list[dict]) -> list[str]:
    """Imágenes que faltan o no coinciden con el hash del manifest."""
    bad = []
    for d in docs:
        for side in ("front", "back"):
            p = Path(d[side])
            if not p.is_file() or _sha256(p) != d["images"][side]["sha256"]:
                bad.append(p.as_posix())
    return bad


# Nodos de apoyo (B, C y el bucle de D y E) y los que se repiten tras una relectura.
_SUPPORT_NODES = ("quality", "policy", "reread", "reread_redundancias", "observar",
                  "planificar", "actuar")
_REREAD_NODES = ("reread", "actuar")
_RECOMPUTE_NODES = ("refresh_fields", "validate", "build_evidence", "decide", "contract")


def support_info(result: dict, final: dict[str, tuple]) -> dict:
    """Ejecuciones de apoyo de un documento, con si fueron útiles, sus discrepancias y tiempos.

    Útil es la que cambia algo: el filtro, si marca verificaciones; la relectura, si
    incorpora un valor y su verificación cambia de estado.
    """
    first_statuses = (result.get("first_pass") or {}).get("statuses") or {}
    first = {k: tuple(v) for k, v in first_statuses.items()}
    runs = []
    for e in result.get("support_log") or []:
        if e["function"] == "IMAGE_QUALITY":
            useful = e["marked"]
        else:
            from src.agentic.tools import CAMPO_VERIFICACION  # solo hace falta con relecturas
            verif = CAMPO_VERIFICACION[e["target"]]
            useful = e["incorporated"] and first.get(verif) != final.get(verif)
        runs.append({**e, "useful": bool(useful)})

    ms = {"base": 0.0, "apoyo": 0.0, "recalculo": 0.0}
    after_reread = False
    for t in result.get("graph_trace") or []:
        if t["node"] in _SUPPORT_NODES:
            ms["apoyo"] += t["duration_ms"]
            after_reread = after_reread or t["node"] in _REREAD_NODES
        elif after_reread and t["node"] in _RECOMPUTE_NODES:
            ms["recalculo"] += t["duration_ms"]
        else:
            ms["base"] += t["duration_ms"]
    return {
        "runs": runs,
        "discrepancies": [(e["target"], e.get("previous"), e.get("readings"))
                          for e in runs if e.get("discrepancy")],
        "ms": {k: round(v, 1) for k, v in ms.items()} if result.get("graph_trace") else None,
    }


def agent_meta(runner) -> dict:
    """Perfil del agente y, en E, el planificador LLM (prompt, modelo y modo)."""
    meta = {}
    perfil = getattr(runner, "perfil", None)
    if perfil is not None:
        meta["agent_profile"] = perfil.nombre
    describe = getattr(getattr(runner, "planificador", None), "descripcion", None)
    if describe is not None:
        meta["llm"] = describe()
    describe = getattr(getattr(runner, "lector", None), "descripcion", None)
    if describe is not None:
        meta["lector"] = describe()
    return meta


def evaluate_doc(run: Callable[[str, str], dict], doc: dict) -> dict:
    """Ejecuta el sistema sobre un documento y devuelve su fila de resultados."""
    from src.contract import CauseCode, StepKind
    from src.contract.legacy_adapter import adapt_verifications
    from src.decision.decision_model import DecisionModel

    t0 = time.perf_counter()
    result = run(doc["front"], doc["back"])
    # El grafo trae sus StepResult, con la causa «calidad» que el adaptador no deduce.
    steps = result.get("steps") or adapt_verifications(result)
    seconds = round(time.perf_counter() - t0, 2)
    vr = result["validation_result"]
    checks = [s for s in steps if s.kind is StepKind.CHECK]
    final = {s.step_id.value: (s.status.value, s.reason_code.value if s.reason_code else None)
             for s in checks}
    support = support_info(result, final)
    # Motivos sobre verificaciones que el filtro dejó sin evaluar: afirman algo no comprobado.
    quality_ne = {s.step_id.value for s in checks
                  if s.reason_code is CauseCode.INSUFFICIENT_IMAGE_QUALITY}
    contradictions = [(r.code, DecisionModel.REASON_TO_VERIF[r.code]) for r in vr.reasons
                      if DecisionModel.REASON_TO_VERIF.get(r.code) in quality_ne]
    status, unchecked, inconclusive = _verification_states(checks)

    exp = doc["expectation"]
    decision = vr.decision.value
    expected_failing = doc["ground_truth"].get("expected_failing_verifications") or []
    hard_failed = [v.code for v in vr.verifications if v.passed is False and v.is_hard_rule]
    # Solo en D y E, para que las filas de A, B y C no cambien.
    agent = ({"agent_profile": result["agent_profile"], "agent_log": result["agent_log"],
              "avisos": result["avisos"]} if "agent_log" in result else {})
    return {
        "id": doc["id"],
        "base_case": doc["base_case"],
        "level": doc["level"],
        "role": exp["role"],
        "expected_decision": exp["expected_decision"],
        "acceptable_decisions": exp["acceptable_decisions"],
        "decision": decision,
        "decision_mode": vr.decision_mode,
        "score": round(vr.score_documental * 100),
        "within_acceptable": decision in exp["acceptable_decisions"],
        "forbidden": decision in exp["forbidden_decisions"],
        "reason_codes": [r.code for r in vr.reasons],
        "hard_failed": hard_failed,
        # Un INVALIDO por una mala lectura no es detectar la manipulación.
        "expected_failing_verifications": expected_failing,
        "expected_failing_detected": (all(status.get(v, "").startswith("failed")
                                          for v in expected_failing)
                                      if expected_failing else None),
        "verification_status": status,
        "unchecked": unchecked,                  # {verificación: causa}
        "failed_inconclusive": inconclusive,     # fallidas no concluyentes (aparte)
        "seconds": seconds,
        # Funciones de apoyo (vacío en A).
        "first_decision": (result.get("first_pass") or {}).get("decision"),
        "quality_below": result.get("quality_below") or [],
        "support_runs": support["runs"],
        "discrepancies": support["discrepancies"],
        "reason_contradictions": contradictions,
        "ms_by_node_type": support["ms"],
        **agent,
    }


def _verification_states(checks: list) -> tuple[dict, dict, list]:
    """(estado de cada verificación, causa de las sin comprobar, fallidas no concluyentes)."""
    from src.contract import StepStatus

    status, unchecked, inconclusive = {}, {}, []
    for s in checks:
        code = s.reason_code.value if s.reason_code is not None else None
        if s.status is StepStatus.PASSED:
            status[s.step_id.value] = "passed"
        elif s.status is StepStatus.FAILED:
            status[s.step_id.value] = f"failed:{code}" if s.conclusive else f"failed_nc:{code}"
            if not s.conclusive:
                inconclusive.append(s.step_id.value)
        else:
            status[s.step_id.value] = f"{s.status.value}:{code}"
            unchecked[s.step_id.value] = code
    return status, unchecked, inconclusive


def summarize(rows: list[dict]) -> dict:
    """Las métricas del experimento a partir de las filas de los documentos."""
    authentic = [r for r in rows if r["role"] in AUTHENTIC_ROLES]
    manipulated = [r for r in rows if r["role"] == "manipulado"]
    limit = [r for r in rows if r["role"] == "limite_por_diseno"]

    causes = Counter(c for r in rows for c in r["unchecked"].values())
    groups = Counter()
    for cause, n in causes.items():
        groups[CAUSE_GROUPS.get(cause, "otras")] += n
    inconclusive = Counter(r["verification_status"][v].split(":", 1)[1]
                           for r in rows for v in r["failed_inconclusive"])

    lost, eligible, real_lost, real_eligible = _lost_detections(manipulated)

    secs = [r["seconds"] for r in rows]
    return {
        "documentos": len(rows),
        "1_falsos_invalidos": {
            "n": sum(r["decision"] == "invalido" for r in authentic),
            "de": len(authentic),
            "documentos": [r["id"] for r in authentic if r["decision"] == "invalido"],
        },
        "2_manipulaciones_escapadas": {
            "n": sum(r["decision"] == "valido" for r in manipulated),
            "de": len(manipulated),
            "documentos": [r["id"] for r in manipulated if r["decision"] == "valido"],
            # case_16 sale VALIDO por diseño: no cuenta como escapada.
            "limite_por_diseno": {r["id"]: r["decision"] for r in limit},
        },
        "3_verificaciones_sin_comprobar": {
            "total": sum(causes.values()),
            "por_grupo": dict(sorted(groups.items())),
            "por_causa": dict(sorted(causes.items())),
            # No se suman: el sistema las cuenta como fallidas.
            "fallidas_no_concluyentes_aparte": {
                "total": sum(inconclusive.values()),
                "por_codigo": dict(sorted(inconclusive.items())),
            },
        },
        # La 4 mide el veredicto que ve el usuario; la 4b, lo que se detecta de verdad.
        "4_detecciones_perdidas_por_degradacion": {
            "n": len(lost),
            "de": len(eligible),
            "documentos": [r["id"] for r in lost],
        },
        "4b_detecciones_reales_perdidas": {
            "n": len(real_lost),
            "de": len(real_eligible),
            "documentos": [r["id"] for r in real_lost],
        },
        "5_tiempo": {
            "segundos_por_documento_media": round(statistics.mean(secs), 1),
            "segundos_por_documento_mediana": round(statistics.median(secs), 1),
            "segundos_por_documento_max": round(max(secs), 1),
            "segundos_total_documentos": round(sum(secs), 1),
        },
        "fuera_de_lo_aceptable": [(r["id"], r["decision"], r["acceptable_decisions"])
                                  for r in rows if not r["within_acceptable"]],
        # Manipulados INVALIDO por otro motivo que el esperado (una mala lectura, p. ej.).
        "invalido_sin_la_verificacion_esperada": [
            (r["id"], r["expected_failing_verifications"], r["hard_failed"])
            for r in manipulated
            if r["decision"] == "invalido" and r["expected_failing_detected"] is False],
        **support_summary(rows),
        "10_aceptaciones_con_redundancias_sin_comprobar": unchecked_acceptances(rows),
        **({"11_agente": agent_summary(rows)} if any("agent_log" in r for r in rows) else {}),
    }


def _lost_detections(manipulated: list[dict]) -> tuple[list, list, list, list]:
    """Detecciones que se pierden al degradar: por veredicto (4) y de verdad (4b).

    En la 4b solo cuenta como detección un INVALIDO en el que falla la verificación que
    espera el ground truth.
    """
    originals = {r["base_case"]: r["decision"] for r in manipulated if r["level"] == "original"}
    degraded = [r for r in manipulated if r["level"] != "original"]
    eligible = [r for r in degraded if originals.get(r["base_case"]) == "invalido"]
    lost = [r for r in eligible if r["decision"] == "revision_manual"]

    def real(r: dict) -> bool:
        return r["decision"] == "invalido" and r["expected_failing_detected"] is True

    real_originals = {r["base_case"] for r in manipulated if r["level"] == "original" and real(r)}
    real_eligible = [r for r in degraded if r["base_case"] in real_originals]
    real_lost = [r for r in real_eligible if not real(r)]
    return lost, eligible, real_lost, real_eligible


def objective_reached(r: dict) -> bool | None:
    """Si el agente cumplió el objetivo de su primera vuelta; None si no tenía.

    Completar la cobertura: no acaba por cobertura insuficiente. Verificar la aceptación:
    no queda ninguna redundancia sin evaluar, o el documento acaba inválido.
    """
    log = r.get("agent_log") or []
    first = log[0]["objetivo"] if log else "ninguno"
    if first == "completar_cobertura":
        return r["decision_mode"] != "insufficient_coverage"
    if first == "verificar_aceptacion":
        return (r["decision"] == "invalido"
                or not any(v in r["unchecked"] for v in FRONT_REDUNDANCIES))
    return None


def agent_summary(rows: list[dict]) -> dict:
    """Métricas del agente (D y E): acciones, objetivos, salvaguardas y tiempo del LLM."""
    agents = [r for r in rows if "agent_log" in r]
    actions = [sum(e["accion"] != "terminar" for e in r["agent_log"]) for r in agents]
    decisions = [e for r in agents for e in r["agent_log"]]
    reached = [(r["id"], objective_reached(r)) for r in agents]
    pursued = [x for x in reached if x[1] is not None]
    changes = [(r["id"], [e["objetivo"] for e in r["agent_log"]]) for r in agents
               if len({e["objetivo"] for e in r["agent_log"]}) > 1]
    llm_ms = [sum((e.get("detalle") or {}).get("llm_ms", 0.0) for e in r["agent_log"])
              for r in agents]
    return {
        "acciones_por_documento": {"media": round(statistics.mean(actions), 2),
                                   "max": max(actions), "total": sum(actions)},
        "objetivo_inicial": dict(sorted(Counter(r["agent_log"][0]["objetivo"]
                                                for r in agents).items())),
        "objetivo_alcanzado": {"n": sum(ok for _, ok in pursued), "de": len(pursued),
                               "no_alcanzado": [i for i, ok in pursued if not ok]},
        "terminado_por_presupuesto": [r["id"] for r in agents
                                      if r["agent_log"][-1]["motivo"] == "presupuesto agotado"],
        "cambios_de_objetivo": {"documentos": len(changes), "casos": changes},
        "decididas_por": dict(sorted(Counter(e["decidido_por"] for e in decisions).items())),
        "usos_del_respaldo": sum(e["decidido_por"] == "respaldo" for e in decisions),
        "salidas_invalidas": sum((e.get("detalle") or {}).get("salidas_invalidas", 0)
                                 for e in decisions),
        "tiempo_llm_ms_por_documento": {"media": round(statistics.mean(llm_ms), 1),
                                        "total": round(sum(llm_ms), 1)},
        "avisos": dict(sorted(Counter(a["codigo"] for r in agents
                                      for a in r.get("avisos") or []).items())),
    }


def unchecked_acceptances(rows: list[dict]) -> dict:
    """Válidos con alguna redundancia del anverso sin evaluar: la cobertura no las exige."""
    valid = [r for r in rows if r["decision"] == "valido"]
    unchecked = {r["id"]: {v: r["unchecked"][v] for v in FRONT_REDUNDANCIES
                           if v in r["unchecked"]} for r in valid}
    unchecked = {i: u for i, u in unchecked.items() if u}
    return {
        "n": len(unchecked),
        "de": len(valid),
        "por_verificacion": dict(sorted(Counter(v for u in unchecked.values()
                                                for v in u).items())),
        "documentos": unchecked,
    }


def support_summary(rows: list[dict]) -> dict:
    """Métricas que comparan B con C (en A salen a cero)."""
    runs = [(r["id"], e) for r in rows for e in r.get("support_runs") or []]
    by_function: dict[str, dict] = {}
    for _, e in runs:
        s = by_function.setdefault(e["function"], {"ejecuciones": 0, "utiles": 0, "inutiles": 0,
                                                   "descartadas": 0})
        s["ejecuciones"] += 1
        s["utiles"] += e["useful"]
        s["inutiles"] += not e["useful"]
        s["descartadas"] += bool(e.get("discarded"))
    actions = [len(r.get("support_runs") or []) for r in rows]
    contradictions = [(r["id"], code, verif) for r in rows
                      for code, verif in r.get("reason_contradictions") or []]
    ms = [r["ms_by_node_type"] for r in rows if r.get("ms_by_node_type")]
    changed = [(r["id"], r["first_decision"], r["decision"]) for r in rows
               if r.get("first_decision") and r["first_decision"] != r["decision"]]
    return {
        # Una ejecución es inútil si no cambia el resultado (ver support_info).
        "6_trabajo_inutil": {
            "ejecuciones": len(runs),
            "utiles": sum(e["useful"] for _, e in runs),
            "inutiles": sum(not e["useful"] for _, e in runs),
            "por_funcion": by_function,
            "utiles_por_documento": [(i, e["function"], e["target"]) for i, e in runs
                                     if e["useful"]],
        },
        "7_acciones_por_documento": {
            "media": round(statistics.mean(actions), 2) if actions else 0,
            "max": max(actions) if actions else 0,
            "total": sum(actions),
            "por_funcion_media": {f: round(s["ejecuciones"] / len(rows), 2)
                                  for f, s in by_function.items()},
        },
        # Relecturas con un valor distinto del ya leído (se anotan, no se resuelven).
        "8_discrepancias_introducidas": {
            "n": sum(len(r.get("discrepancies") or []) for r in rows),
            "casos": [(r["id"], *d) for r in rows for d in r.get("discrepancies") or []],
        },
        # Motivos sobre una verificación que el filtro dejó sin evaluar.
        "9_motivos_sobre_verificaciones_sin_evaluar_por_calidad": {
            "documentos": len({i for i, _, _ in contradictions}),
            "motivos": len(contradictions),
            "casos": contradictions,
        },
        "decision_cambia_tras_la_relectura": changed,
        "tiempo_por_tipo_de_nodo_ms": {
            k: {"media": round(statistics.mean(m[k] for m in ms), 1),
                "total": round(sum(m[k] for m in ms), 1)}
            for k in ("base", "apoyo", "recalculo")
        } if ms else None,
    }


def _csv_row(r: dict, steps: list[str]) -> dict:
    """Fila del CSV de un documento."""
    row = {k: r[k] for k in ("id", "base_case", "level", "role", "expected_decision",
                             "decision", "decision_mode", "score", "within_acceptable",
                             "forbidden", "seconds")}
    row["acceptable_decisions"] = ";".join(r["acceptable_decisions"])
    row["reason_codes"] = ";".join(r["reason_codes"])
    row["fallos_determinantes"] = ";".join(r["hard_failed"])
    row["verificacion_esperada_falla"] = r["expected_failing_detected"]
    row["sin_comprobar"] = ";".join(f"{v}:{c}" for v, c in r["unchecked"].items())
    row["fallidas_no_concluyentes"] = ";".join(r["failed_inconclusive"])
    for s in steps:
        row[s] = r["verification_status"].get(s, "")
    # Apoyo al final, para no mover las columnas de A.
    runs = r.get("support_runs") or []
    ms = r.get("ms_by_node_type") or {}
    row["primera_decision"] = r.get("first_decision") or ""
    row["caras_bajo_umbral"] = ";".join(r.get("quality_below") or [])
    row["acciones_apoyo"] = len(runs)
    row["apoyo_utiles"] = sum(e["useful"] for e in runs)
    row["apoyo_inutiles"] = sum(not e["useful"] for e in runs)
    row["discrepancias"] = ";".join(f"{t}:{p}->{'/'.join(x or [])}"
                                    for t, p, x in r.get("discrepancies") or [])
    row["motivos_sin_evaluar_por_calidad"] = ";".join(
        f"{c}:{v}" for c, v in r.get("reason_contradictions") or [])
    row["ms_apoyo"] = ms.get("apoyo", "")
    row["ms_recalculo"] = ms.get("recalculo", "")
    # Agente al final y solo en D y E.
    if "agent_log" in r:
        log = r["agent_log"]
        row["agente_acciones"] = sum(e["accion"] != "terminar" for e in log)
        row["agente_secuencia"] = ">".join(e["accion"] for e in log)
        row["agente_objetivos"] = ">".join(e["objetivo"] for e in log)
        row["agente_decidido_por"] = ">".join(e["decidido_por"] for e in log)
        row["avisos"] = ";".join(a["texto"] for a in r.get("avisos") or [])
    return row


def _write(out_dir: Path, meta: dict, summary: dict, rows: list[dict]) -> None:
    """Escribe el CSV y el JSON de la ejecución."""
    steps = sorted({s for r in rows for s in r["verification_status"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / CSV_NAME).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(_csv_row(rows[0], steps).keys()))
        w.writeheader()
        w.writerows(_csv_row(r, steps) for r in rows)
    (out_dir / JSON_NAME).write_text(
        json.dumps({"meta": meta, "resumen": summary, "documentos": rows},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resummarize(out_dir: Path) -> None:
    """Recalcula el resumen con las filas ya guardadas, sin volver a ejecutar."""
    saved = json.loads((out_dir / JSON_NAME).read_text(encoding="utf-8"))
    rows = saved["documentos"]
    summary = summarize(rows)
    summary["5_tiempo"]["segundos_ejecucion_completa"] = (
        saved["resumen"]["5_tiempo"].get("segundos_ejecucion_completa"))
    meta = {**saved["meta"], "resummarized_at": datetime.now().isoformat(timespec="seconds")}
    _write(out_dir, meta, summary, rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True,
                        help=f"sistema a evaluar; registrados: {', '.join(SYSTEMS)}")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resummarize", action="store_true",
                        help="recalcula el resumen de --out-dir sin volver a ejecutar")
    args = parser.parse_args()
    if args.resummarize:
        resummarize(args.out_dir)
        return
    if args.system not in SYSTEMS:
        sys.exit(f"Sistema {args.system!r} no registrado todavía (registrados: "
                 f"{', '.join(SYSTEMS)}). Añádelo a SYSTEMS cuando exista.")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    docs = manifest["documents"]
    bad = check_images(docs)
    if bad:
        sys.exit(f"{len(bad)} imágenes faltan o no coinciden con el manifiesto (p.ej. {bad[0]}). "
                 "Regenera con: python scripts/data_generation/generate_degraded_set.py")

    # Todos los sistemas comparten el código del veredicto: el aviso vale para todos.
    decision_code = decision_code_meta(BASELINE_TAG)

    run = SYSTEMS[args.system]()
    rows, t_start = [], time.perf_counter()
    for i, doc in enumerate(docs, 1):
        r = evaluate_doc(run, doc)
        rows.append(r)
        mark = "" if r["within_acceptable"] else ("  <-- PROHIBIDO" if r["forbidden"]
                                                  else "  <-- fuera de lo aceptable")
        eta = (time.perf_counter() - t_start) / i * (len(docs) - i) / 60
        print(f"  [{i:2d}/{len(docs)}] {r['id']:24s} -> {r['decision']:16s} "
              f"{r['decision_mode']:22s} sin_comprobar={len(r['unchecked'])} "
              f"({r['seconds']:.0f}s, quedan ~{eta:.0f} min){mark}", flush=True)
    wall = round(time.perf_counter() - t_start, 1)

    summary = summarize(rows)
    summary["5_tiempo"]["segundos_ejecucion_completa"] = wall
    meta = {
        "system": args.system,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "head": git("rev-parse", "--short", "HEAD"),
        **decision_code,  # vacío: el código que decide es el de la etiqueta
        "manifest_sha256": _sha256(MANIFEST),
        "documents": len(docs),
        **agent_meta(getattr(run, "__self__", None)),
    }

    _write(args.out_dir, meta, summary, rows)
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nCSV: {args.out_dir / CSV_NAME}\nJSON: {args.out_dir / JSON_NAME}")


if __name__ == "__main__":
    main()
