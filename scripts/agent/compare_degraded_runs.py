"""Compara dos ejecuciones del conjunto degradado documento a documento.

Uso:
    python scripts/agent/compare_degraded_runs.py results/54/A <carpeta nueva>

Es la comprobación de que una ejecución nueva da exactamente el mismo resultado que la
versionada, y que lo único que cambia es el tiempo (depende de la carga de la máquina).
También sirve para comparar dos ejecuciones del mismo sistema.

Compara todas las claves de la referencia salvo el tiempo medido, que se quita a
cualquier nivel (TIME_KEYS): `seconds`, `ms_by_node_type` (el tiempo por tipo de
nodo del grafo, que el sistema A sin grafo deja vacío), `duration_ms` de cada
entrada de `support_runs` y `duracion_ms` de cada decisión de `agent_log`. Las
claves que solo tiene la ejecución (las columnas de apoyo de B y C) se cuentan, no
se comparan.
Sale con código 1 si hay alguna diferencia.

Con --verdicts-and-states compara solo el resultado: veredicto, modo de decisión,
score, motivos y estado de las once verificaciones, antes y después del apoyo
(VERDICT_KEYS). Es la aceptación de un sistema que debe dar el mismo resultado que
otro con otro orden de trabajo, p. ej. el bucle D_min contra C:

    python scripts/agent/compare_degraded_runs.py results/54/C results/54/D_min \\
        --verdicts-and-states
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

JSON_NAME = "degraded_results.json"
TIME_KEYS = ("seconds", "ms_by_node_type", "duration_ms", "duracion_ms")
VERDICT_KEYS = ("decision", "decision_mode", "score", "reason_codes", "hard_failed",
                "verification_status", "unchecked", "failed_inconclusive",
                "expected_failing_detected", "first_decision")


def _load(out_dir: Path) -> dict:
    """El JSON de resultados de una carpeta."""
    path = out_dir / JSON_NAME
    if not path.exists():
        sys.exit(f"no existe {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _docs(data: dict) -> dict[str, dict]:
    """Documentos por id."""
    return {d["id"]: d for d in data["documentos"]}


def _without_time(value):
    """El valor sin las claves de TIME_KEYS, a cualquier nivel."""
    if isinstance(value, dict):
        return {k: _without_time(v) for k, v in value.items() if k not in TIME_KEYS}
    if isinstance(value, list):
        return [_without_time(v) for v in value]
    return value


def compare(reference: Path, run: Path, keys: tuple[str, ...] | None = None) -> int:
    """`keys`: solo esas claves (p. ej. VERDICT_KEYS); None = todas salvo el tiempo."""
    ref_data, run_data = _load(reference), _load(run)
    ref, act = _docs(ref_data), _docs(run_data)
    problems: list[str] = []

    if ref_data["meta"]["manifest_sha256"] != run_data["meta"]["manifest_sha256"]:
        problems.append("el manifiesto del conjunto degradado no es el mismo")
    if set(ref) != set(act):
        problems.append(f"documentos distintos: solo en la referencia "
                        f"{sorted(set(ref) - set(act))}, "
                        f"solo en la ejecución {sorted(set(act) - set(ref))}")

    differing, extra_keys = [], set()
    for doc_id in sorted(set(ref) & set(act)):
        a, b = ref[doc_id], act[doc_id]
        extra_keys |= set(b) - set(a)
        compared = keys if keys is not None else [k for k in a if k not in TIME_KEYS]
        diff = [k for k in compared if _without_time(a.get(k)) != _without_time(b.get(k))]
        if diff:
            differing.append((doc_id, diff, a, b))

    print(f"referencia: {reference}  ({ref_data['meta']['system']}, "
          f"head {ref_data['meta']['head']}, {len(ref)} documentos)")
    print(f"ejecución:  {run}  ({run_data['meta']['system']}, "
          f"head {run_data['meta']['head']}, {len(act)} documentos)")
    for problem in problems:
        print(f"  DIFERENCIA: {problem}")
    if extra_keys:
        print(f"  claves solo en la ejecución (no se comparan): {sorted(extra_keys)}")

    if differing:
        print(f"  DIFERENCIA: {len(differing)} documentos cambian:")
        for doc_id, diff, a, b in differing:
            for key in diff:
                print(f"    {doc_id} · {key}: {a[key]!r} -> {b.get(key)!r}")
    elif not problems:
        ref_time = ref_data["resumen"]["5_tiempo"]["segundos_ejecucion_completa"]
        run_time = run_data["resumen"]["5_tiempo"]["segundos_ejecucion_completa"]
        if keys is not None:
            print(f"  Mismo resultado: {len(ref)} documentos, iguales en {', '.join(keys)}.")
        else:
            print(f"  Idéntico salvo el tiempo: {len(ref)} documentos, todas las claves iguales.")
        print(f"  Tiempo: {ref_time:.1f} s -> {run_time:.1f} s "
              f"({(run_time - ref_time) / ref_time * 100:+.1f} %).")
    return 1 if problems or differing else 0


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path,
                        help="ejecución de referencia (p.ej. results/54/A)")
    parser.add_argument("run", type=Path, help="ejecución a comprobar")
    parser.add_argument("--verdicts-and-states", action="store_true",
                        help="compara solo veredicto, modo, score, motivos y estados "
                             "(VERDICT_KEYS), no el trabajo de apoyo")
    args = parser.parse_args()
    sys.exit(compare(args.reference, args.run,
                     VERDICT_KEYS if args.verdicts_and_states else None))


if __name__ == "__main__":
    main()
