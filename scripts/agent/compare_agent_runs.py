"""Compara las decisiones de dos ejecuciones del agente, decisión a decisión.

Uso:
    python scripts/agent/compare_agent_runs.py results/54/D results/54/E    # coincidencia E-D
    python scripts/agent/compare_agent_runs.py results/54/E <otra de E>     # variabilidad de E

Lee el JSON de cada carpeta (degraded_results.json o adversarial_results.json).
En cada documento recorre los dos agent_log a la vez: una decisión es comparable
mientras las dos ejecuciones vieron la misma observación (la anonimizada que
guarda agent_log); desde la primera observación distinta los caminos ya no se
pueden comparar. Coincide si eligen la misma acción con el mismo hueco.

El veredicto y los estados se comparan aparte, con compare_degraded_runs.py
--verdicts-and-states.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NAMES = ("degraded_results.json", "adversarial_results.json")


def result_rows(data: dict) -> list[dict]:
    """Una fila por documento, tanto de los 54 (documentos) como de los 27 (cases)."""
    return data.get("documentos") or [{"id": k, **v} for k, v in (data.get("cases") or {}).items()]


def _load(folder: Path) -> dict[str, list[dict]]:
    """agent_log de cada documento de la ejecución de una carpeta."""
    for name in NAMES:
        path = folder / name
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return {r["id"]: r.get("agent_log") or [] for r in result_rows(data)}
    sys.exit(f"no hay resultados en {folder}")


def compare_logs(a: list[dict], b: list[dict]) -> dict:
    """Decisiones comparables y coincidentes de un documento, hasta que divergen."""
    comparables = coinciden = 0
    divergencia = None
    for x, y in zip(a, b):
        if x["observacion"] != y["observacion"]:
            divergencia = x["iteracion"]
            break
        comparables += 1
        same = (x["accion"], x["objetivo_hueco"]) == (y["accion"], y["objetivo_hueco"])
        coinciden += same
        if not same and divergencia is None:
            divergencia = x["iteracion"]
    return {"comparables": comparables, "coinciden": coinciden, "divergencia": divergencia,
            "secuencias": (">".join(e["accion"] for e in a), ">".join(e["accion"] for e in b))}


def compare(ref: Path, run: Path) -> dict:
    """Comparación de las dos ejecuciones en los documentos que comparten."""
    a, b = _load(ref), _load(run)
    docs = {d: compare_logs(a[d], b[d]) for d in sorted(set(a) & set(b))}
    total = sum(d["comparables"] for d in docs.values())
    same = sum(d["coinciden"] for d in docs.values())
    return {"documentos": len(docs), "decisiones_comparables": total, "coinciden": same,
            "documentos_con_la_misma_secuencia": sum(d["secuencias"][0] == d["secuencias"][1]
                                                     for d in docs.values()),
            "distintos": {k: v for k, v in docs.items()
                          if v["secuencias"][0] != v["secuencias"][1]}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = compare(args.reference, args.run)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nCoinciden {out['coinciden']} de {out['decisiones_comparables']} decisiones "
          f"comparables; misma secuencia en {out['documentos_con_la_misma_secuencia']} de "
          f"{out['documentos']} documentos.")


if __name__ == "__main__":
    main()
