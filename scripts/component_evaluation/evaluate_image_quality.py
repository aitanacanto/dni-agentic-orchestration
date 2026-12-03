"""Calibra y evalúa el filtro de calidad de imagen (IMAGE_QUALITY).

El filtro no está en DocumentPipeline (en B y C lo aplica el grafo), así que esto va
aparte: se degradan el espécimen y una muestra de MIDV con las funciones de
robustness_sweep.py, se ejecuta el sistema A sobre cada nivel y se mide cada cara con el
filtro.

Dos fases, para no repetir la parte lenta al recalibrar:

  run        Genera las imágenes degradadas y ejecuta el sistema A (pipeline +
             módulo de decisión). Guarda cada ejecución en <out-dir>/pipeline_runs.jsonl
             (una línea por nivel). Larga: ~1-2 h. Se puede interrumpir y
             relanzar: salta los niveles ya guardados.
  calibrate  Mide las imágenes guardadas con el filtro, deriva los umbrales con
             el espécimen, los aplica a todo y escribe image_quality.csv e
             image_quality.json en <out-dir>. Un par de minutos.

Criterio del nivel a cubrir (el que el filtro debería marcar):
- espécimen: falso INVALIDO (el documento es auténtico);
- MIDV: todos salen INVALIDO sin degradar (NIF ficticios), así que cuenta la
  aparición de una regla determinante fallida que no fallaba en el original
  del mismo documento (fallo por degradación). En el espécimen, que no falla
  nada sin degradar, ambos criterios coinciden.

Umbrales: solo con el espécimen (el enfoque con los niveles de desenfoque, la
compresión con los de JPEG); MIDV solo se usa para comprobarlos. Un nivel queda
marcado si alguna de sus caras queda por debajo.

Uso:
    python scripts/component_evaluation/evaluate_image_quality.py run --out-dir <carpeta>
    python scripts/component_evaluation/evaluate_image_quality.py calibrate --out-dir <carpeta>
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data_generation.robustness_sweep import (  # noqa: E402  (fija el entorno de Paddle)
    EXPERIMENTS_DIR,
    SPECIMEN_BACK,
    SPECIMEN_FRONT,
    _blur,
    _contrast,
    _identity,
    generate,
)
from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)

RUNS_NAME = "pipeline_runs.jsonl"
META_NAME = "run_meta.json"
CSV_NAME = "image_quality.csv"
JSON_NAME = "image_quality.json"

MIDV_DIR = Path("data/synthetic/MIDV2020")
MIDV_DOCS = [f"{i:02d}" for i in range(0, 100, 5)]  # 20 documentos, uno de cada cinco

# Barrido fino (tarea del filtro) y barrido grueso (robustness_sweep.SWEEP).
FINE_BLUR = (1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5)
FINE_JPEG = (5, 10, 15, 20, 25, 30)
COARSE_BLUR = (1, 2, 3, 4, 5)
COARSE_JPEG = (50, 30, 20, 10, 5)
CONTRAST = (0.6, 0.4, 0.2)

# Posición del umbral dentro del hueco entre el último valor que hay que marcar y
# el siguiente que no: cerca del primero, para no rechazar de más.
MARGIN = 0.25

# El filtro se calibró con el sistema A anterior a la corrección del caso 27. Aquí
# BASELINE_TAG es el código ya corregido, así que relanzar run puede no dar
# exactamente las cifras de aquella calibración.


# ---------------------------------------------------------------------------
# Niveles
# ---------------------------------------------------------------------------

def levels(dataset: str) -> list[dict]:
    """Niveles del barrido en orden de intensidad creciente."""
    coarse = dataset == "especimen"
    blur = sorted(set(FINE_BLUR) | (set(COARSE_BLUR) if coarse else set()))
    jpeg = sorted(set(FINE_JPEG) | (set(COARSE_JPEG) if coarse else set()), reverse=True)
    out = [dict(transformacion="baseline", intensidad="original", parametro=None,
                fn=_identity, calidad=95)]
    out += [dict(transformacion="blur", intensidad=f"sigma={s:g}", parametro=s,
                 fn=_blur(s), calidad=95) for s in blur]
    out += [dict(transformacion="jpeg", intensidad=f"calidad={q}", parametro=q,
                 fn=_identity, calidad=q) for q in jpeg]
    if coarse:
        out += [dict(transformacion="contrast", intensidad=f"{int(f * 100)}%", parametro=f,
                     fn=_contrast(f), calidad=95) for f in CONTRAST]
    return out


def sources(dataset: str, doc: str) -> tuple[Path, Path]:
    """Anverso y reverso de partida de un documento."""
    if dataset == "especimen":
        return SPECIMEN_FRONT, SPECIMEN_BACK
    return MIDV_DIR / "esp_id" / f"{doc}.jpg", MIDV_DIR / "esp_id_backs" / doc / "back.jpg"


def _key(r: dict) -> tuple:
    """Identifica una ejecución guardada."""
    return r["dataset"], r["doc"], r["transformacion"], r["intensidad"]


def _slug(level: dict) -> str:
    """Nombre de carpeta de un nivel."""
    return f"{level['transformacion']}_{level['intensidad']}".replace("=", "").replace("%", "pct")


# ---------------------------------------------------------------------------
# Fase run: sistema A sobre cada nivel
# ---------------------------------------------------------------------------

def _run_pipeline(pipeline, front: str, back: str) -> dict:
    """Lo que interesa de una ejecución del sistema A."""
    from src.decision.decision_model import DecisionModel
    from src.pipeline.document_pipeline import mean_confidence

    t0 = time.perf_counter()
    result = pipeline.run(front, back)
    vr = result["validation_result"]
    mrz = vr.evidence.mrz
    front_words = result["front"].get("words") or []
    back_words = result["back"].get("words") or []
    return {
        "veredicto": vr.decision.value,
        "decision_mode": vr.decision_mode,
        "score": round(vr.score_documental * 100),
        "fallos_determinantes": [v.code for v in vr.verifications
                                 if v.passed is False and v.is_hard_rule],
        "verificaciones_fallidas": [v.code for v in vr.verifications if v.passed is False],
        "verificaciones_no_evaluables": [v.code for v in vr.verifications if v.passed is None],
        "centrales_sin_evaluar": DecisionModel.missing_core(vr.verifications),
        "conf_ocr_anverso": round(mean_confidence(front_words), 4),
        "conf_ocr_reverso": round(mean_confidence(back_words), 4),
        "n_palabras_anverso": len(front_words),
        "n_palabras_reverso": len(back_words),
        "score_mrz": mrz.valid_score if mrz else 0,
        "line1_source": mrz.line1_source if mrz else "none",
        "segundos_pipeline": round(time.perf_counter() - t0, 2),
    }


def run(out_dir: Path, datasets: list[str], midv_docs: list[str]) -> None:
    """Fase run: el sistema A sobre cada nivel pendiente, una línea por nivel."""
    from src.pipeline.document_pipeline import DocumentPipeline

    out_dir.mkdir(parents=True, exist_ok=True)
    img_root = EXPERIMENTS_DIR / f"image_quality_{out_dir.name}"
    runs_path = out_dir / RUNS_NAME

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "head": git("rev-parse", "--short", "HEAD"),
        # Vacío: el código que decide es el de BASELINE_TAG (ver decision_code.py).
        **decision_code_meta(BASELINE_TAG),
        "images": str(img_root),
        "midv_docs": midv_docs,
    }
    (out_dir / META_NAME).write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                     encoding="utf-8")

    jobs = [(ds, doc, lv) for ds in datasets
            for doc in (["especimen"] if ds == "especimen" else midv_docs)
            for lv in levels(ds)]
    done = set()
    if runs_path.exists():
        with runs_path.open(encoding="utf-8") as f:
            done = {_key(json.loads(line)) for line in f if line.strip()}
    pending = [j for j in jobs
               if (j[0], j[1], j[2]["transformacion"], j[2]["intensidad"]) not in done]
    print(f"Niveles: {len(jobs)} en total, {len(done)} ya guardados, {len(pending)} pendientes.")
    if not pending:
        return

    pipeline = DocumentPipeline(ocr_engine="paddleocr")
    t_start = time.perf_counter()
    with runs_path.open("a", encoding="utf-8") as f:
        for i, (ds, doc, lv) in enumerate(pending, 1):
            front_src, back_src = sources(ds, doc)
            front, back = generate(lv["fn"], lv["calidad"], img_root / f"{ds}_{doc}" / _slug(lv),
                                   front=front_src, back=back_src)
            row = {"dataset": ds, "doc": doc, "transformacion": lv["transformacion"],
                   "intensidad": lv["intensidad"], "parametro": lv["parametro"],
                   "front_path": front, "back_path": back}
            try:
                row |= _run_pipeline(pipeline, front, back)
            except Exception as exc:  # una ejecución rota no para la noche
                row |= {"veredicto": "error", "error": f"{type(exc).__name__}: {exc}"}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            elapsed = time.perf_counter() - t_start
            eta = elapsed / i * (len(pending) - i) / 60
            print(f"  [{i:3d}/{len(pending)}] {ds:9s} {doc:9s} {lv['intensidad']:12s} -> "
                  f"{row['veredicto']:16s} "
                  f"fallos_det=[{';'.join(row.get('fallos_determinantes', []))}]"
                  f"  ({row.get('segundos_pipeline', 0):.0f}s, quedan ~{eta:.0f} min)", flush=True)
    print(f"\nEjecuciones: {runs_path}\nImágenes: {img_root}")


# ---------------------------------------------------------------------------
# Fase calibrate: filtro sobre las imágenes guardadas
# ---------------------------------------------------------------------------

def derive_threshold(points: list[tuple[float, bool]], margin: float = MARGIN) -> dict:
    """Umbral para `valor < umbral` a partir de (valor, hay_que_marcarlo).

    Se sitúa por encima del mayor valor que hay que marcar, a `margin` del hueco
    hasta el siguiente valor que no. Los niveles que no hay que marcar y quedan por
    debajo son sobre-rechazo inevitable con esta métrica (se devuelven aparte)."""
    targets = [v for v, t in points if t]
    if not targets:
        return {"threshold": None, "last_target": None, "next_safe": None}
    last_target = max(targets)
    above = [v for v, t in points if not t and v > last_target]
    next_safe = min(above) if above else None
    threshold = (last_target + margin * (next_safe - last_target) if next_safe is not None
                 else last_target * (1 + margin))
    return {"threshold": round(threshold, 3), "last_target": last_target, "next_safe": next_safe}


def _load_runs(out_dir: Path) -> list[dict]:
    """Ejecuciones guardadas, en el orden de los niveles."""
    with (out_dir / RUNS_NAME).open(encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]
    order = {}
    for ds in ("especimen", "midv"):
        for i, lv in enumerate(levels(ds)):
            order[(ds, lv["transformacion"], lv["intensidad"])] = i
    runs.sort(key=lambda r: (r["dataset"] != "especimen", r["doc"],
                             order.get((r["dataset"], r["transformacion"], r["intensidad"]), 999)))
    return runs


def _label(runs: list[dict]) -> None:
    """falso_invalido (espécimen), fallos_nuevos y a_cubrir en cada ejecución."""
    originals = {(r["dataset"], r["doc"]): set(r.get("fallos_determinantes", []))
                 for r in runs if r["transformacion"] == "baseline"}
    for r in runs:
        base = originals.get((r["dataset"], r["doc"]))
        new = sorted(set(r.get("fallos_determinantes", [])) - base) if base is not None else None
        r["fallos_nuevos"] = new
        r["falso_invalido"] = r["veredicto"] == "invalido" if r["dataset"] == "especimen" else None
        r["a_cubrir"] = r["falso_invalido"] if r["dataset"] == "especimen" else bool(new)


def _measure(runs: list[dict], focus_t: float, jpeg_t: float) -> None:
    """Pasa el filtro por las dos caras de cada ejecución con esos umbrales."""
    from src.quality.image_quality import assess_image_quality
    for r in runs:
        for side, key in (("front", "anverso"), ("back", "reverso")):
            res = assess_image_quality(r[f"{side}_path"], side, focus_threshold=focus_t,
                                       jpeg_quality_threshold=jpeg_t)
            r[f"filtro_{key}"] = res


def _threshold_points(runs: list[dict], transform: str, attr: str) -> list[tuple[float, bool]]:
    """(valor más bajo de las dos caras, hay que marcarlo) en el espécimen."""
    pts = []
    for r in runs:
        if r["dataset"] == "especimen" and r["transformacion"] in ("baseline", transform):
            vals = [getattr(r[f"filtro_{k}"].evidence, attr) for k in ("anverso", "reverso")]
            vals = [v for v in vals if v is not None]
            if vals:
                pts.append((min(vals), r["a_cubrir"]))
    return pts


def _faces_below(r: dict, attr: str) -> str:
    """Qué caras quedan por debajo del umbral: anverso, reverso, ambas o ninguna."""
    below = [k for k in ("anverso", "reverso") if getattr(r[f"filtro_{k}"].evidence, attr)]
    return "ambas" if len(below) == 2 else (below[0] if below else "")


def _row(r: dict) -> dict:
    """Fila del CSV de una ejecución."""
    row = {k: r.get(k) for k in ("dataset", "doc", "transformacion", "intensidad", "parametro",
                                 "veredicto", "decision_mode")}
    row["fallos_determinantes"] = ";".join(r.get("fallos_determinantes", []))
    row["fallos_nuevos"] = ";".join(r["fallos_nuevos"] or [])
    row["falso_invalido"] = r["falso_invalido"]
    row["a_cubrir"] = r["a_cubrir"]
    for k in ("anverso", "reverso"):
        res = r[f"filtro_{k}"]
        ev = res.evidence
        row[f"estado_{k}"] = res.status.value
        row[f"enfoque_{k}"] = ev.focus
        row[f"enfoque_bajo_{k}"] = ev.focus_below
        row[f"enfoque_completa_{k}"] = ev.focus_full_image
        row[f"calidad_jpeg_{k}"] = ev.jpeg_quality
        row[f"jpeg_bajo_{k}"] = ev.jpeg_quality_below
        row[f"exp_media_{k}"] = ev.exposure_mean
        row[f"exp_p5_{k}"] = ev.exposure_p5
        row[f"exp_p95_{k}"] = ev.exposure_p95
        row[f"saturados_negro_{k}"] = ev.dark_clipped
        row[f"saturados_blanco_{k}"] = ev.bright_clipped
        row[f"ms_filtro_{k}"] = res.duration_ms
    row["caras_enfoque_bajo"] = _faces_below(r, "focus_below")
    row["caras_jpeg_bajo"] = _faces_below(r, "jpeg_quality_below")
    row["filtro_marca"] = any(r[f"filtro_{k}"].status.value == "failed"
                              for k in ("anverso", "reverso"))
    for k in ("centrales_sin_evaluar", "verificaciones_no_evaluables"):
        row[k] = ";".join(r.get(k, []))
    for k in ("conf_ocr_anverso", "conf_ocr_reverso", "n_palabras_anverso",
              "n_palabras_reverso", "score_mrz", "segundos_pipeline"):
        row[k] = r.get(k)
    return row


def _level_name(row: dict) -> str:
    """Nombre legible de un nivel."""
    return f"{row['transformacion']} {row['intensidad']}"


def _summary(rows: list[dict], thresholds: dict) -> dict:
    """Resumen del JSON: cobertura, sobre-rechazo, caras, MIDV, tiempos y enfoque."""
    esp = [r for r in rows if r["dataset"] == "especimen"]
    midv = [r for r in rows if r["dataset"] == "midv"]

    targets = [r for r in esp if r["a_cubrir"]]
    covered = [r for r in targets if r["filtro_marca"]]
    over = [r for r in esp if not r["a_cubrir"] and r["filtro_marca"]]

    def faces(rs: list[dict]) -> dict:
        """Recuento de niveles con una sola cara o las dos por debajo."""
        out = {}
        for metric in ("caras_enfoque_bajo", "caras_jpeg_bajo"):
            only = [r for r in rs if r[metric] in ("anverso", "reverso")]
            out[metric] = {
                "solo_una_cara": len(only),
                "solo_anverso": sum(r[metric] == "anverso" for r in only),
                "solo_reverso": sum(r[metric] == "reverso" for r in only),
                "ambas": sum(r[metric] == "ambas" for r in rs),
                "niveles_solo_una_cara": [f"{r['dataset']} {r['doc']} {_level_name(r)}: {r[metric]}"
                                          for r in only],
            }
        return out

    summary = {
        "umbrales": thresholds,
        "1_falsos_invalidos_cubiertos": {
            "cubiertos": len(covered), "total": len(targets),
            "niveles": [(_level_name(r), r["filtro_marca"]) for r in targets],
        },
        "2_sobre_rechazo_especimen": {
            "marcados_sin_falso_invalido": len(over),
            "niveles": [(_level_name(r), r["veredicto"], r["decision_mode"]) for r in over],
        },
        "caras_por_debajo": {"especimen": faces(esp), "midv": faces(midv)},
    }

    if midv:
        mt = [r for r in midv if r["a_cubrir"]]
        mn = [r for r in midv if not r["a_cubrir"]]
        by_level = {}
        for r in midv:
            s = by_level.setdefault(_level_name(r), {"n": 0, "a_cubrir": 0, "marcados": 0,
                                                     "cubiertos": 0, "sobre_rechazo": 0})
            s["n"] += 1
            s["a_cubrir"] += bool(r["a_cubrir"])
            s["marcados"] += bool(r["filtro_marca"])
            s["cubiertos"] += bool(r["a_cubrir"] and r["filtro_marca"])
            s["sobre_rechazo"] += bool(not r["a_cubrir"] and r["filtro_marca"])
        summary["3_midv"] = {
            "fallos_por_degradacion_cubiertos": sum(r["filtro_marca"] for r in mt),
            "fallos_por_degradacion_total": len(mt),
            "marcados_sin_fallo_por_degradacion": sum(r["filtro_marca"] for r in mn),
            "sin_fallo_por_degradacion_total": len(mn),
            "por_nivel": by_level,
        }

    ms = [r[f"ms_filtro_{k}"] for r in rows for k in ("anverso", "reverso")
          if r[f"ms_filtro_{k}"] is not None]
    secs = [r["segundos_pipeline"] for r in rows if r.get("segundos_pipeline")]
    summary["4_tiempo"] = {
        "ms_por_cara_media": round(statistics.mean(ms), 1),
        "ms_por_cara_mediana": round(statistics.median(ms), 1),
        "ms_por_cara_max": round(max(ms), 1),
        "segundos_pipeline_mediana": round(statistics.median(secs), 1) if secs else None,
    }

    # Normalización: enfoque de los originales y de los desenfoques, por cara.
    norm = {}
    for level in ("baseline original", "blur sigma=2", "blur sigma=3"):
        for k in ("anverso", "reverso"):
            e = [r[f"enfoque_{k}"] for r in esp if _level_name(r) == level]
            m = [r[f"enfoque_{k}"] for r in midv if _level_name(r) == level]
            norm[f"{level} / {k}"] = {
                "especimen": e[0] if e else None,
                "midv_min": min(m) if m else None,
                "midv_mediana": round(statistics.median(m), 3) if m else None,
                "midv_max": max(m) if m else None,
            }
    summary["normalizacion_enfoque"] = norm
    return summary


def calibrate(out_dir: Path) -> None:
    """Fase calibrate: deriva los umbrales con el espécimen y los aplica a todo."""
    from src.quality import image_quality as iq

    runs = [r for r in _load_runs(out_dir) if r["veredicto"] != "error"]
    _label(runs)

    # 1) Medir con los umbrales actuales solo para tener los valores.
    _measure(runs, iq.FOCUS_THRESHOLD, iq.JPEG_QUALITY_THRESHOLD)
    focus = derive_threshold(_threshold_points(runs, "blur", "focus"))
    jpeg = derive_threshold(_threshold_points(runs, "jpeg", "jpeg_quality"))
    # Sin nivel de desenfoque/JPEG que cubrir no hay umbral que derivar: se deja
    # el actual y se avisa.
    focus_t = focus["threshold"] if focus["threshold"] is not None else iq.FOCUS_THRESHOLD
    jpeg_t = jpeg["threshold"] if jpeg["threshold"] is not None else iq.JPEG_QUALITY_THRESHOLD

    # 2) Aplicar los umbrales derivados con el paso real del contrato.
    _measure(runs, focus_t, jpeg_t)
    rows = [_row(r) for r in runs]
    thresholds = {"enfoque": {**focus, "aplicado": focus_t},
                  "calidad_jpeg": {**jpeg, "aplicado": jpeg_t},
                  "margen": MARGIN}
    summary = _summary(rows, thresholds)

    with (out_dir / CSV_NAME).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    payload = {"meta": {"generated_at": datetime.now().isoformat(timespec="seconds"),
                        "canonical_width": iq.CANONICAL_WIDTH, "grid": iq.GRID},
               "resumen": summary, "niveles": rows}
    (out_dir / JSON_NAME).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                     encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nFOCUS_THRESHOLD = {focus_t}\nJPEG_QUALITY_THRESHOLD = {jpeg_t}")
    print(f"CSV: {out_dir / CSV_NAME}\nJSON: {out_dir / JSON_NAME}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("run", "calibrate"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--datasets", default="especimen,midv",
                        help="especimen, midv o ambos separados por coma")
    parser.add_argument("--midv-docs", type=int, default=len(MIDV_DOCS),
                        help="cuántos documentos de la muestra de MIDV (para pruebas)")
    args = parser.parse_args()
    if args.phase == "run":
        run(args.out_dir, args.datasets.split(","), MIDV_DOCS[: args.midv_docs])
    else:
        calibrate(args.out_dir)


if __name__ == "__main__":
    main()
