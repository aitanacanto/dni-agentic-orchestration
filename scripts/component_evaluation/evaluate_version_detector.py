"""Evalúa el detector de versión del DNI (2.0, 3.0 o 4.0) sobre los 129 anversos etiquetados.

Verdad de referencia:
  2.0: los 100 anversos de MIDV-2020 esp_id (DNIe clásico, 2006-2015);
  3.0: data/raw/3.0/front.png, el único ejemplar;
  4.0: el espécimen y los anversos de los casos de data/synthetic, que salen de él.

Las palabras del OCR de cada anverso se guardan en una caché (por defecto
experiments/ocr_cache_fronts.json, regenerable): la primera vez se pasa PaddleOCR por
todos y después solo por los que falten. Escribe en --out el CSV y, al lado,
<nombre>_meta.json con el commit, la comprobación del código del veredicto y el hash de
la caché.

Uso:
    python scripts/component_evaluation/evaluate_version_detector.py \\
        --out <carpeta>/version_detection.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.system_evaluation.decision_code import (  # noqa: E402
    BASELINE_TAG,
    decision_code_meta,
    git,
)
from src.extraction.field_extractor import FieldExtractor  # noqa: E402
from src.extraction.version_detector import detect_version  # noqa: E402

_EXTRACTOR = FieldExtractor()

CACHE = Path("experiments/ocr_cache_fronts.json")
CLASSES = ("2.0", "3.0", "4.0", "unknown")


def labelled() -> list[tuple[str, str]]:
    """(ruta del anverso, versión real) de los 129 anversos."""
    items = [(p, "2.0") for p in sorted(glob.glob("data/synthetic/MIDV2020/esp_id/*.jpg"))]
    items.append(("data/raw/3.0/front.png", "3.0"))
    items.append(("data/raw/4.0/front.jpg", "4.0"))
    items += [(p, "4.0") for p in sorted(glob.glob("data/synthetic/case*/front_case*.jpg"))]
    return [(p.replace("\\", "/"), v) for p, v in items]


def fill_cache(cache_path: Path, items: list[tuple[str, str]]) -> dict:
    """La caché de OCR, completada con los anversos que falten."""
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    todo = [(p, v) for p, v in items if p not in cache]
    if not todo:
        return cache

    from src.ocr import get_ocr_engine
    ocr = get_ocr_engine("paddleocr")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"OCR pendiente: {len(todo)} anversos", flush=True)
    t0 = time.time()
    for i, (path, version) in enumerate(todo):
        cache[path] = {"version": version, "words": ocr.extract_words(path)}
        # Se guarda cada diez para no perderlo todo si se corta.
        if i % 10 == 0 or i == len(todo) - 1:
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  {i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    return cache


def issue_date_from_words(words: list[dict] | None) -> str | None:
    """Fecha de emisión leída del anverso, en ISO, o None si no la hay.

    Se usa la extracción real por etiqueta (EMISION), no una fecha conocida de antemano:
    se quiere medir en cuántos documentos existe de verdad esa segunda opinión. Solo el
    4.0 imprime la emisión; el 3.0 y el 2.0 solo la validez.
    """
    if not words:
        return None
    dates = _EXTRACTOR.assign_dates_by_proximity(
        words, _EXTRACTOR.reconstruct_dates_from_words(words)
    )
    raw = dates.get("issue_date")
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%d/%m/%Y").date().isoformat()
    except ValueError:
        return None


def _row(path: str, truth: str, words: list[dict] | None) -> dict:
    """Fila del CSV de un anverso."""
    result = detect_version(path, words, issue_date=issue_date_from_words(words))
    ev = result["evidence"]
    return {
        "path": path,
        "verdad": truth,
        "predicho": result["version"],
        "acierto": truth == result["version"],
        "confidence": result["confidence"],
        "method": result["method"],
        "eu_flag_ratio": ev["visual"].get("eu_flag_blue_ratio", ""),
        "voto_visual": ev["visual"].get("vote", ""),
        "voto_texto": ev["text"].get("vote") or "",
        "anclas_4.0": "|".join(ev["text"]["anchors_4.0"]),
        "anclas_2.0": "|".join(ev["text"]["anchors_2.0"]),
        "anclas_3.0": "|".join(ev["text"]["anchors_3.0_debiles"]),
        "coverage": ev["visual"].get("coverage", ""),
        "fecha_emision": ev["date"].get("issue_date") or "",
        "fecha_compatible_con": ev["date"].get("compatible_con") or "",
        "incoherencia": ev.get("incoherencia", "") or ev["date"].get("incoherencia", ""),
    }


def print_report(rows: list[dict]) -> None:
    """Matriz de confusión, precisión y recall, fallos, fecha de emisión y método."""
    cm = Counter((r["verdad"], r["predicho"]) for r in rows)
    truths = ("2.0", "3.0", "4.0")
    print("=== MATRIZ DE CONFUSION (filas = verdad, columnas = predicho) ===")
    print(f"{'':>10}" + "".join(f"{c:>10}" for c in CLASSES) + f"{'total':>10}")
    for t in truths:
        total = sum(1 for r in rows if r["verdad"] == t)
        print(f"{t:>10}" + "".join(f"{cm[(t, c)]:>10}" for c in CLASSES) + f"{total:>10}")

    print()
    print("=== PRECISION / RECALL / UNKNOWN ===")
    print(f"{'clase':>8}{'soporte':>9}{'TP':>5}{'FP':>5}{'FN':>5}"
          f"{'precision':>11}{'recall':>9}{'unknown':>9}")
    for c in truths:
        support = sum(1 for r in rows if r["verdad"] == c)
        tp = cm[(c, c)]
        fp = sum(cm[(t, c)] for t in truths if t != c)
        fn = support - tp
        unk = cm[(c, "unknown")]
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / support if support else float("nan")
        print(f"{c:>8}{support:>9}{tp:>5}{fp:>5}{fn:>5}"
              f"{prec:>11.3f}{rec:>9.3f}{unk / support:>9.1%}")
    n = len(rows)
    n_unk = sum(1 for r in rows if r["predicho"] == "unknown")
    n_ok = sum(1 for r in rows if r["acierto"])
    print(f"\n  global: {n_ok}/{n} correctos ({n_ok/n:.1%}), "
          f"{n_unk}/{n} unknown ({n_unk/n:.1%})")

    print()
    print("=== MAL CLASIFICADOS ===")
    bad = [r for r in rows if not r["acierto"]]
    if not bad:
        print("  ninguno")
    for r in bad:
        print(f"  {r['path']}: verdad={r['verdad']} predicho={r['predicho']} "
              f"metodo={r['method']} ratio={r['eu_flag_ratio']} "
              f"texto={r['voto_texto']} visual={r['voto_visual']} "
              f"anclas40=[{r['anclas_4.0']}] anclas20=[{r['anclas_2.0']}] "
              f"{r['incoherencia']}")

    print()
    print("=== CONFIRMACION POR FECHA DE EMISION ===")
    with_date = [r for r in rows if r["fecha_compatible_con"]]
    agree = [r for r in with_date if r["fecha_compatible_con"] == r["predicho"]]
    print(f"  documentos con fecha de emision disponible: {len(with_date)}/{n}")
    for c in truths:
        tot = sum(1 for r in rows if r["verdad"] == c)
        wd = sum(1 for r in with_date if r["verdad"] == c)
        print(f"    verdad {c}: {wd}/{tot}")
    print(f"  ambas senales coinciden: {len(agree)}/{len(with_date)}")
    print(f"  incoherencias fecha/maqueta: "
          f"{sum(1 for r in with_date if r['incoherencia'])}")

    print()
    print("=== METODO EMPLEADO ===")
    for m, k in Counter(r["method"] for r in rows).most_common():
        print(f"  {m:<16}{k:>5}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el detector de versión del DNI.")
    parser.add_argument("--out", type=Path, required=True,
                        help="CSV de salida (la cabecera va a <nombre>_meta.json)")
    parser.add_argument("--cache", type=Path, default=CACHE, help="caché de OCR de los anversos")
    args = parser.parse_args()
    out = args.out

    items = labelled()
    cache = fill_cache(args.cache, items)
    decision_code = decision_code_meta(BASELINE_TAG)
    rows = [_row(path, truth, cache[path]["words"]) for path, truth in items]

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "head": git("rev-parse", "--short", "HEAD"),
        **decision_code,
        "cache": args.cache.as_posix(),
        "cache_sha256": hashlib.sha256(args.cache.read_bytes()).hexdigest(),
        "images": len(rows),
        "correct": sum(1 for r in rows if r["acierto"]),
    }
    meta_path = out.with_name(out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print_report(rows)
    print(f"\n(escrito {out} y {meta_path})")


if __name__ == "__main__":
    main()
