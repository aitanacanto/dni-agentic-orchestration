"""Saca los ejemplos del prompt del planificador LLM (sistema E) de decisiones reales del
planificador de reglas (sistema D).

Lee una ejecución de D (degraded_results.json o adversarial_results.json), toma de
su agent_log las decisiones pedidas y escribe src/agentic/prompts/ejemplos_<versión>.json
con la entrada tal como la vería el modelo (llm_planner.entrada_llm, anonimizada) y
la salida que dio D. Cambiar los ejemplos cambia el hash del prompt, así que se
escriben en una versión nueva; la del planificador_<versión>.md se copia aparte.

Uso:
    python scripts/agent/extract_llm_examples.py --run results/54/D/degraded_results.json \\
        --version v3 --ejemplo case_19a__blur_s2:3 --ejemplo case_22__original:1
    python scripts/agent/extract_llm_examples.py --run ... --version v3 --auto 4

--auto N toma, en orden, la primera decisión de cada combinación distinta de
objetivo y acción, hasta N.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.agent.compare_agent_runs import result_rows  # noqa: E402
from src.agentic.llm_planner import PROMPTS, entrada_llm  # noqa: E402
from src.agentic.planner import observacion_desde_dict  # noqa: E402


def decisiones(run: dict) -> list[tuple[str, dict]]:
    """(documento, entrada de agent_log) de una ejecución de D, en orden."""
    return [(f["id"], e) for f in result_rows(run) for e in f.get("agent_log") or []]


def ejemplo(entrada_log: dict) -> dict:
    """Entrada anonimizada que vería el modelo y salida que dio D."""
    obs = observacion_desde_dict(entrada_log["observacion"])
    return {"entrada": entrada_llm(obs),
            "salida": {"accion": entrada_log["accion"],
                       "objetivo_hueco": entrada_log["objetivo_hueco"],
                       "motivo": entrada_log["motivo"]}}


def elegir(todas: list[tuple[str, dict]], pedidos: list[str], auto: int) -> list[tuple[str, dict]]:
    """Las decisiones pedidas o, con auto, la primera de cada objetivo y acción."""
    if pedidos:
        indice = {f"{doc}:{e['iteracion']}": (doc, e) for doc, e in todas}
        faltan = [p for p in pedidos if p not in indice]
        if faltan:
            sys.exit(f"decisiones que no están en la ejecución: {faltan}")
        return [indice[p] for p in pedidos]
    vistos, out = set(), []
    for doc, e in todas:
        clave = (e["objetivo"], e["accion"])
        if e["decidido_por"] == "reglas" and clave not in vistos:
            vistos.add(clave)
            out.append((doc, e))
        if len(out) == auto:
            break
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="JSON de una ejecución de D")
    parser.add_argument("--version", required=True, help="versión nueva del prompt (p. ej. v2)")
    parser.add_argument("--ejemplo", action="append", default=[],
                        help="documento:iteración de una decisión (se puede repetir)")
    parser.add_argument("--auto", type=int, default=0, help="elegir N decisiones distintas")
    args = parser.parse_args()
    if not args.ejemplo and not args.auto:
        sys.exit("indica --ejemplo o --auto")
    out = PROMPTS / f"ejemplos_{args.version}.json"
    if out.exists():
        sys.exit(f"{out} ya existe: los prompts versionados no se sobrescriben")

    run = json.loads(args.run.read_text(encoding="utf-8"))
    if run["meta"].get("agent_profile") != "D":
        sys.exit(f"la ejecución no es de D (perfil {run['meta'].get('agent_profile')!r})")
    elegidas = elegir(decisiones(run), args.ejemplo, args.auto)
    datos = {"version": args.version,
             "origen": {"ejecucion": args.run.as_posix(), "head": run["meta"].get("head"),
                        "decisiones": [f"{d}:{e['iteracion']}" for d, e in elegidas]},
             "ejemplos": [ejemplo(e) for _, e in elegidas]}
    out.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(elegidas)} ejemplos en {out}")


if __name__ == "__main__":
    main()
