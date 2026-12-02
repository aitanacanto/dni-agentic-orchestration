"""Compara los tres motores OCR (paddleocr, doctr y tesseract) sobre el espécimen del DNI.

Cada motor lee las dos caras y después se ejecuta el sistema A con ese motor. El JSON de
--output guarda, por motor, los tiempos, las palabras leídas, la confianza media, la
memoria, el veredicto y de dónde sale la línea 1 de la MRZ (line1_source).

Uso:
    python scripts/component_evaluation/benchmark_ocrs.py --engines paddleocr,doctr,tesseract \\
        --output results/<carpeta>/ocr_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")  # antes de importar paddle

from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)


def _measure_peak_mb() -> float:
    """Pico de memoria desde tracemalloc.start(), en MB; detiene la medición."""
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 * 1024)


def _benchmark_engine(engine_name: str, front_path: str, back_path: str) -> dict:
    """Un motor en tres fases: carga del modelo, OCR de las dos caras y sistema A."""
    from src.pipeline.document_pipeline import DocumentPipeline, mean_confidence

    result: dict = {"engine": engine_name}

    # ---- Carga del modelo ----
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        from src.ocr import get_ocr_engine
        engine = get_ocr_engine(engine_name)
        result["engine_version"] = engine.engine_version()
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["load_time_s"] = None
        tracemalloc.stop()
        return result
    result["load_time_s"] = round(time.perf_counter() - t0, 3)

    # ---- OCR de las dos caras ----
    words = {}
    for side, path in (("front", front_path), ("back", back_path)):
        t1 = time.perf_counter()
        try:
            words[side] = engine.extract_words(path, min_confidence=0.5)
        except Exception as exc:
            result["error"] = f"{side} OCR failed: {exc}"
            tracemalloc.stop()
            return result
        result[f"{side}_ocr_time_s"] = round(time.perf_counter() - t1, 3)
        result[f"{side}_words_detected"] = len(words[side])

    result["avg_confidence"] = round(mean_confidence(words["front"] + words["back"]), 4)
    result["ram_peak_mb"] = round(_measure_peak_mb(), 1)

    # ---- Sistema A ----
    t3 = time.perf_counter()
    try:
        pipeline = DocumentPipeline(ocr_engine=engine_name)
        vr = pipeline.run(front_path, back_path)["validation_result"]
        result["pipeline_time_s"] = round(time.perf_counter() - t3, 3)
        mrz = vr.evidence.mrz
        result["decision"] = vr.decision.value
        result["score_documental"] = vr.score_documental
        result["mrz_valid_score"] = mrz.valid_score if mrz else None
        result["mrz_line1_source"] = mrz.line1_source if mrz else None
    except Exception as exc:
        result["pipeline_time_s"] = None
        result["decision"] = f"ERROR: {exc}"
        result["score_documental"] = None
        result["mrz_valid_score"] = None
        result["mrz_line1_source"] = None

    return result


def _print_table(rows: list[dict]) -> None:
    """Tabla resumen por consola."""
    header = (f"{'Engine':<12} {'Decision':<18} {'MRZ score':>9} {'line1_source':<14} "
              f"{'Load(s)':>7} {'Front(s)':>8} {'Back(s)':>8}")
    print(header)
    print("-" * len(header))
    for r in rows:
        if r.get("error"):
            print(f"{r['engine']:<12} ERROR: {r['error'][:40]}")
            continue
        print(
            f"{r.get('engine', '?'):<12} "
            f"{r.get('decision', '?'):<18} "
            f"{str(r.get('mrz_valid_score', '?')):>9} "
            f"{str(r.get('mrz_line1_source', '?')):<14} "
            f"{r.get('load_time_s', '?'):>7} "
            f"{r.get('front_ocr_time_s', '?'):>8} "
            f"{r.get('back_ocr_time_s', '?'):>8}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compara los motores OCR sobre el espécimen del DNI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--front", default="data/raw/4.0/front.jpg", help="Anverso.")
    parser.add_argument("--back", default="data/raw/4.0/back.jpg", help="Reverso.")
    parser.add_argument("--engines", default="paddleocr,doctr",
                        help="Motores separados por coma.")
    parser.add_argument("--output", type=Path, required=True, help="JSON de salida.")
    args = parser.parse_args(argv)

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    print(f"Motores a evaluar: {engines}")
    print(f"Anverso: {args.front}")
    print(f"Reverso: {args.back}\n")

    rows: list[dict] = []
    for name in engines:
        print(f"[{name}] running...", end=" ", flush=True)
        row = _benchmark_engine(name, args.front, args.back)
        rows.append(row)
        print(f"done -> {row.get('decision', row.get('error', '?'))}")

    print("\n=== Resultados ===")
    _print_table(rows)

    output = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "head": git("rev-parse", "--short", "HEAD"),
            **decision_code_meta(BASELINE_TAG),
        },
        "specimen": {"front": args.front, "back": args.back},
        "system": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)
    print(f"\nJSON guardado en: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
