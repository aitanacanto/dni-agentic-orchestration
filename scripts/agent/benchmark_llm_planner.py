"""Mide un modelo como planificador LLM con decisiones reales del planificador de reglas.

Toma las primeras N decisiones del agent_log de una ejecución de D (la observación
anonimizada que vio el planificador de reglas y lo que decidió), se las plantea al
modelo servido por llama-server y mide, por decisión: tiempo, si la salida es
admisible (sin reintentos: se mide el modelo, no la salvaguarda) y si coincide con
D. Si se da el PID del servidor, mide también su memoria residente.

Antes, con el servidor arrancado (llama-server -m <modelo>.gguf --jinja ...):

    python scripts/agent/benchmark_llm_planner.py --run results/54/D/degraded_results.json \\
        --modelo <nombre> --pid <pid de llama-server> --out-dir results/<carpeta nueva>

El rendimiento bruto del modelo se mide aparte con llama-bench (mismo binario).
Escribe benchmark_llm.json (cabecera, resumen y detalle) en --out-dir.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.agent.extract_llm_examples import decisiones  # noqa: E402
from scripts.system_evaluation.decision_code import git  # noqa: E402
from src.agentic.llm_planner import ClienteLlamaServer, PlanificadorLLM  # noqa: E402
from src.agentic.planner import LLM, observacion_desde_dict  # noqa: E402


def memoria_mb(pid: int | None) -> float | None:
    """Memoria residente del proceso, en MB (None si no se da el PID)."""
    if pid is None:
        return None
    import psutil
    return round(psutil.Process(pid).memory_info().rss / 2**20, 1)


def medir(planificador: PlanificadorLLM, elegidas: list[tuple[str, dict]],
          pid: int | None = None) -> list[dict]:
    """Plantea cada decisión al modelo y anota tiempo, validez y coincidencia con D."""
    filas = []
    for doc, e in elegidas:
        obs = observacion_desde_dict(e["observacion"])
        t0 = time.perf_counter()
        a = planificador(obs)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        filas.append({"documento": doc, "iteracion": e["iteracion"], "objetivo": e["objetivo"],
                      "accion_d": e["accion"], "accion_modelo": a.accion
                      if a.decidido_por == LLM else None,
                      "valida": a.decidido_por == LLM,
                      "error": a.detalle["intentos"][-1]["error"] if a.detalle else None,
                      "coincide_con_d": a.decidido_por == LLM and a.accion == e["accion"]
                      and a.objetivo_hueco == e["objetivo_hueco"],
                      "ms": ms, "memoria_mb": memoria_mb(pid)})
        print(f"  {doc}:{e['iteracion']} D={e['accion']} modelo={filas[-1]['accion_modelo']} "
              f"({ms:.0f} ms)", flush=True)
    return filas


def resumen(filas: list[dict]) -> dict:
    """Tiempos, salidas no válidas, coincidencias con D y memoria máxima."""
    ms = [f["ms"] for f in filas]
    mem = [f["memoria_mb"] for f in filas if f["memoria_mb"] is not None]
    return {"decisiones": len(filas),
            "ms_media": round(statistics.mean(ms), 1),
            "ms_mediana": round(statistics.median(ms), 1),
            "ms_max": round(max(ms), 1),
            "salidas_no_validas": sum(not f["valida"] for f in filas),
            "coinciden_con_d": sum(f["coincide_con_d"] for f in filas),
            "memoria_mb_max": max(mem) if mem else None}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="JSON de una ejecución de D")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--modelo", required=True, help="nombre del modelo (se registra)")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--pid", type=int, help="PID de llama-server, para medir la memoria")
    parser.add_argument("-n", type=int, default=20, help="decisiones a medir")
    args = parser.parse_args()

    run = json.loads(args.run.read_text(encoding="utf-8"))
    if run["meta"].get("agent_profile") != "D":
        sys.exit(f"la ejecución no es de D (perfil {run['meta'].get('agent_profile')!r})")
    elegidas = decisiones(run)[:args.n]
    planificador = PlanificadorLLM(ClienteLlamaServer(args.url, args.modelo, args.timeout_s),
                                   reintentos=0)
    filas = medir(planificador, elegidas, args.pid)
    datos = {"meta": {"evaluated_at": datetime.now().isoformat(timespec="seconds"),
                      "head": git("rev-parse", "--short", "HEAD"), "run": args.run.as_posix(),
                      **planificador.descripcion()},
             "resumen": resumen(filas), "decisiones": filas}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "benchmark_llm.json").write_text(
        json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n" + json.dumps(datos["resumen"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
