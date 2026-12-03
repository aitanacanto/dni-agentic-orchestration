"""Saca las cifras del agente: C, D_min, D, B4 y E en los 54 y en los 27, leídas de
results/54 y results/27.

Uso:
    python scripts/agent/analizar_agente.py

Escribe por consola:
- veredictos y métricas de los 54 en las cinco configuraciones;
- veredictos, modos y estados distintos entre C y D_min, C y D, D y B4, D y E;
- relecturas de campo por documento en C y en D, agrupadas por el veredicto de la
  primera pasada;
- objetivo inicial del agente y por qué no se alcanza;
- lo mismo en los 27 adversariales;
- decisiones de E por número de candidatas, con las que tienen exactamente la
  entrada de un ejemplo del prompt v2 (por hash, como llm_planner) aparte.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.agentic.llm_planner import PROMPTS, _canonico, _sha256  # noqa: E402

SISTEMAS = ("C", "D_min", "D", "B4", "E")
S54 = {s: REPO / "results" / "54" / s for s in SISTEMAS}
S27 = {s: REPO / "results" / "27" / s for s in SISTEMAS}
PARES = (("C", "D_min"), ("C", "D"), ("D", "B4"), ("D", "E"))
NOMBRE_SEXO = {"given_name", "surnames", "sex"}
REDUNDANCIAS_ANVERSO = ("FRONT_EXPIRY_CONSISTENCY", "FRONT_NIF_CONSISTENCY",
                        "FRONT_SUPPORT_CONSISTENCY")
EJEMPLOS = json.loads((PROMPTS / "ejemplos_v2.json").read_text(encoding="utf-8"))["ejemplos"]
# El mismo hash con el que llm_planner identifica cada entrada.
HASH_EJEMPLOS = {_sha256(_canonico(e["entrada"])) for e in EJEMPLOS}


def cargar54(carpeta: Path):
    """Resumen y documentos de una ejecución de los 54."""
    data = json.loads((carpeta / "degraded_results.json").read_text(encoding="utf-8"))
    return data["resumen"], {r["id"]: r for r in data["documentos"]}


def cargar27(carpeta: Path):
    """Casos del JSON y filas del CSV de una ejecución de los 27."""
    data = json.loads((carpeta / "adversarial_results.json").read_text(encoding="utf-8"))
    with (carpeta / "adversarial_summary.csv").open(encoding="utf-8") as f:
        filas = {r["case_id"]: r for r in csv.DictReader(f)}
    return data["cases"], filas


def ver(r):
    """Veredicto de un documento, en el formato de los 27 o de los 54."""
    return r.get("actual_decision", r.get("decision"))


def modo(r):
    """Modo de decisión de un documento."""
    return r.get("actual_decision_mode", r.get("decision_mode"))


def score(r):
    """Score de un documento."""
    return r.get("actual_score_documental", r.get("score"))


def relecturas(r):
    """Relecturas de campo de un documento."""
    return [s for s in r.get("support_runs") or [] if s["function"] == "FIELD_REREAD"]


def n_cand(e):
    """Número de acciones candidatas de una decisión."""
    return len(e["observacion"]["candidatas"])


def diferencias(a, b):
    """Documentos con veredicto, modo o estados distintos entre dos ejecuciones."""
    dv = [(d, ver(a[d]), ver(b[d])) for d in a if ver(a[d]) != ver(b[d])]
    dm = [(d, f"{modo(a[d])} ({score(a[d])})", f"{modo(b[d])} ({score(b[d])})")
          for d in a if modo(a[d]) != modo(b[d])]
    de = {d: {k: (a[d]["verification_status"][k], b[d]["verification_status"].get(k))
              for k in a[d]["verification_status"]
              if a[d]["verification_status"][k] != b[d]["verification_status"].get(k)}
          for d in a if a[d]["verification_status"] != b[d]["verification_status"]}
    return dv, dm, de


def imprimir_diferencias(docs):
    """Las diferencias de cada par de PARES."""
    for na, nb in PARES:
        dv, dm, de = diferencias(docs[na], docs[nb])
        print(f"\n{na} vs {nb}: veredicto distinto {len(dv)}, modo distinto {len(dm)}, "
              f"estados distintos en {len(de)} documentos")
        for x in dv + dm:
            print("   ", x)
        for d, cambios in de.items():
            print(f"    {d}: {cambios}")


def metricas54(s):
    """Las métricas del resumen de los 54, en una línea cada una."""
    rel = s["6_trabajo_inutil"]["por_funcion"].get("FIELD_REREAD", {})
    m = {
        "1": f"{s['1_falsos_invalidos']['n']}/{s['1_falsos_invalidos']['de']}",
        "2": f"{s['2_manipulaciones_escapadas']['n']}/{s['2_manipulaciones_escapadas']['de']} "
             f"{s['2_manipulaciones_escapadas']['documentos']}",
        "3": f"{s['3_verificaciones_sin_comprobar']['total']} "
             f"{s['3_verificaciones_sin_comprobar']['por_grupo']}",
        "4": f"{s['4_detecciones_perdidas_por_degradacion']['n']}/"
             f"{s['4_detecciones_perdidas_por_degradacion']['de']}",
        "4b": f"{s['4b_detecciones_reales_perdidas']['n']}/"
              f"{s['4b_detecciones_reales_perdidas']['de']}",
        "5": f"{s['5_tiempo']['segundos_total_documentos']} s",
        "6": f"{s['6_trabajo_inutil']['ejecuciones']} ({s['6_trabajo_inutil']['utiles']} útiles, "
             f"{s['6_trabajo_inutil']['inutiles']} inútiles)",
        "6_relecturas": f"{rel.get('ejecuciones')} ({rel.get('utiles')} útiles, "
                        f"{rel.get('inutiles')} inútiles, {rel.get('descartadas')} descartadas)",
        "7": s["7_acciones_por_documento"]["media"],
        "8": s["8_discrepancias_introducidas"]["n"],
        "9": f"{s['9_motivos_sobre_verificaciones_sin_evaluar_por_calidad']['motivos']} motivos en "
             f"{s['9_motivos_sobre_verificaciones_sin_evaluar_por_calidad']['documentos']} docs",
        "apoyo_ms_media": s["tiempo_por_tipo_de_nodo_ms"]["apoyo"]["media"],
        "apoyo_s_total": round(s["tiempo_por_tipo_de_nodo_ms"]["apoyo"]["total"] / 1000, 1),
        "base_ms_media": s["tiempo_por_tipo_de_nodo_ms"]["base"]["media"],
        "fuera_de_lo_aceptable": s["fuera_de_lo_aceptable"],
    }
    if "10_aceptaciones_con_redundancias_sin_comprobar" in s:
        m10 = s["10_aceptaciones_con_redundancias_sin_comprobar"]
        m["10"] = f"{m10['n']}/{m10['de']} {m10['por_verificacion']}"
    if "11_agente" in s:
        a = s["11_agente"]
        m["11"] = {"acciones": a["acciones_por_documento"],
                   "objetivo_inicial": a["objetivo_inicial"],
                   "alcanzado": f"{a['objetivo_alcanzado']['n']}/{a['objetivo_alcanzado']['de']}",
                   "avisos": a["avisos"], "decididas_por": a["decididas_por"]}
    return m


def objetivo_no_alcanzado(docs, resumen):
    """Por qué no se alcanza el objetivo: lo que vio la primera observación."""
    out = Counter()
    detalle = defaultdict(list)
    for d in resumen["11_agente"]["objetivo_alcanzado"]["no_alcanzado"]:
        log = docs[d]["agent_log"]
        o = log[0]["observacion"]
        ultima = log[-1]["observacion"]
        if not o["huecos"]:
            clave = f"{o['objetivo']}: sin huecos por campo no encontrado (caras bajo el umbral: " \
                    f"{','.join(o['caras_bajo_umbral']) or '-'})"
        else:
            clave = (f"{o['objetivo']}: quedan huecos sin herramienta "
                     f"{sorted(h['verificacion'] for h in ultima['huecos'])}")
        out[clave] += 1
        detalle[clave].append(d)
    return out, detalle


def relecturas_por_grupo(docs_c, docs_d):
    """Relecturas de nombre, apellidos y sexo de C y de D por veredicto de la primera
    pasada (el de la primera observación de D, que comparte primera pasada con C)."""
    grupos = defaultdict(lambda: {"docs": 0, "C": 0, "D_nombre_sexo": 0, "D_redundancias": 0,
                                  "lista": []})
    for d, r in docs_d.items():
        o = r["agent_log"][0]["observacion"]
        g = f"{o['veredicto']}/{o['modo_decision']}"
        c_ns = [s["target"] for s in relecturas(docs_c[d]) if s["target"] in NOMBRE_SEXO]
        d_ns = [s["target"] for s in relecturas(r) if s["target"] in NOMBRE_SEXO]
        d_red = [s["target"] for s in relecturas(r) if s["target"] not in NOMBRE_SEXO]
        grupos[g]["docs"] += 1
        grupos[g]["C"] += len(c_ns)
        grupos[g]["D_nombre_sexo"] += len(d_ns)
        grupos[g]["D_redundancias"] += len(d_red)
        if c_ns or d_ns or d_red:
            grupos[g]["lista"].append((d, c_ns, d_ns, d_red))
    return grupos


def decisiones_e(docs_d, docs_e, n):
    """Decisiones de E por número de candidatas y coincidencia con D mientras vieron la
    misma observación, separando las que repiten la entrada de un ejemplo."""
    tabla = defaultdict(lambda: [0, 0])
    copias = []
    for d in sorted(docs_e):
        for x, y in zip(docs_d[d].get("agent_log") or [], docs_e[d].get("agent_log") or []):
            if x["observacion"] != y["observacion"]:
                break
            copia = y["detalle"]["entrada_hash"] in HASH_EJEMPLOS
            if copia and n_cand(y):
                copias.append(f"{d}:{y['iteracion']}")
            grupo = ("sin candidatas" if not n_cand(y)
                     else f"{n_cand(y)} candidatas, copia de un ejemplo" if copia
                     else f"{n_cand(y)} candidatas")
            same = (x["accion"], x["objetivo_hueco"]) == (y["accion"], y["objetivo_hueco"])
            tabla[grupo][0] += same
            tabla[grupo][1] += 1
    print(f"\nE frente a D en los {n}, por grupo: {dict(sorted(tabla.items()))}")
    print(f"    con candidatas y entrada idéntica a un ejemplo: {copias}")
    sin_forzadas = [v for k, v in tabla.items() if k != "sin candidatas" and "copia" not in k]
    print(f"    con candidatas, sin copias: {sum(v[0] for v in sin_forzadas)}/"
          f"{sum(v[1] for v in sin_forzadas)}")
    mas_30 = sum(1 for r in docs_e.values() for e in r.get("agent_log") or []
                 if (e["detalle"].get("llm_ms") or 0) > 30000)
    print(f"    consultas de más de 30 s: {mas_30} de "
          f"{sum(len(r.get('agent_log') or []) for r in docs_e.values())}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("==================== 54 ====================")
    carga = {k: cargar54(v) for k, v in S54.items()}
    resumen = {k: v[0] for k, v in carga.items()}
    docs = {k: v[1] for k, v in carga.items()}
    for k in S54:
        print(f"{k}: veredictos {dict(Counter(ver(r) for r in docs[k].values()))}")
    for k in S54:
        print(f"\n{k}:", json.dumps(metricas54(resumen[k]), ensure_ascii=False))
    imprimir_diferencias(docs)

    print("\nveredicto que cambia tras la relectura o el agente:")
    for k in S54:
        print(f"  {k}: {resumen[k]['decision_cambia_tras_la_relectura']}")

    print("\nrelecturas por veredicto de la primera pasada (C frente a D):")
    for g, v in sorted(relecturas_por_grupo(docs["C"], docs["D"]).items()):
        print(f"  {g}: {v['docs']} docs, C {v['C']}, D nombre/sexo {v['D_nombre_sexo']}, "
              f"D redundancias {v['D_redundancias']}")
        for x in v["lista"]:
            print("     ", x)

    for k in ("D", "E"):
        cuenta, detalle = objetivo_no_alcanzado(docs[k], resumen[k])
        print(f"\nobjetivo no alcanzado en {k}: {sum(cuenta.values())}")
        for c, n in cuenta.items():
            print(f"  {n}: {c} {detalle[c]}")

    print("\nmétrica 8 de B4:", resumen["B4"]["8_discrepancias_introducidas"]["casos"])
    decisiones_e(docs["D"], docs["E"], 54)

    print("\n==================== 27 ====================")
    carga = {k: cargar27(v) for k, v in S27.items()}
    casos = {k: v[0] for k, v in carga.items()}
    for k, (_, filas) in carga.items():
        acciones = Counter(a["function"] for c in casos[k].values()
                           for a in c.get("support_actions") or [])
        validos = [d for d, c in casos[k].items() if ver(c) == "valido"]
        sin_comprobar = Counter(v for d in validos for v in REDUNDANCIAS_ANVERSO
                                if casos[k][d]["verification_status"].get(v) == "not_evaluable")
        n_sin = sum(any(casos[k][d]["verification_status"].get(v) == "not_evaluable"
                        for v in REDUNDANCIAS_ANVERSO) for d in validos)
        aciertos = sum(f["matches_expected_decision"] == "True" for f in filas.values())
        diagnosticos = sum(f["matches_expected_diagnosis"] == "True" for f in filas.values())
        print(f"{k}: veredicto {aciertos}"
              f"/{len(filas)}, diagnóstico "
              f"{diagnosticos}/{len(filas)}, "
              f"acciones de apoyo {dict(acciones)}, fallos de veredicto "
              f"{[d for d, f in filas.items() if f['matches_expected_decision'] != 'True']}, "
              f"válidos con redundancias sin comprobar {n_sin}/{len(validos)} "
              f"{dict(sin_comprobar)}")
    imprimir_diferencias(casos)
    decisiones_e(casos["D"], casos["E"], 27)


if __name__ == "__main__":
    main()
