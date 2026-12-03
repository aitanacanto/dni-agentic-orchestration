"""Regenera las imágenes del conjunto degradado (los 54 documentos) y las comprueba contra
data/degraded/manifest.json.

Toma casos de data/synthetic (solo los lee), degrada las dos caras con las funciones de
robustness_sweep.py y escribe las imágenes en data/degraded/<id>/. Las imágenes no se
versionan; el manifiesto sí, con el hash de cada una, y por defecto no se toca: los
resultados guardan su hash y compare_degraded_runs.py lo compara. Con --manifest se
reescribe también, solo si cambia el diseño del conjunto.

Uso:
    python scripts/data_generation/generate_degraded_set.py
    python scripts/data_generation/generate_degraded_set.py --manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from scripts.data_generation.robustness_sweep import (  # noqa: E402
    _blur,
    _contrast,
    _identity,
    generate,
)
from scripts.system_evaluation.evaluate_adversarial_cases import iter_cases  # noqa: E402

SYNTHETIC_DIR = Path("data/synthetic")
OUT_DIR = Path("data/degraded")
MANIFEST_NAME = "manifest.json"

# (caso, variante, rol). Orden del diseño del experimento.
DEGRADED_BASES = [
    ("case_21", None, "autentico"),
    ("case_13", None, "manipulado"),
    ("case_14", None, "manipulado"),
    ("case_17", None, "manipulado"),
    ("case_15", None, "manipulado"),
    ("case_11", None, "manipulado"),
    ("case_18", "18b", "manipulado"),
    ("case_19", "19a", "manipulado"),
    ("case_12", None, "manipulado"),
    ("case_07", None, "manipulado"),
]
UNDEGRADED = [
    ("case_16", None, "limite_por_diseno"),
    ("case_22", None, "control_base"),
    ("case_23", None, "control_base"),
    ("case_24", None, "control_base"),
]

# nivel -> (transformación, parámetros, función, calidad JPEG al guardar)
LEVELS = {
    "original": None,
    "blur_s2": ("blur", {"sigma": 2}, _blur(2), 95),
    "blur_s3": ("blur", {"sigma": 3}, _blur(3), 95),
    "jpeg_q20": ("jpeg", {"calidad": 20}, _identity, 20),
    "contrast_20": ("contrast", {"factor": 0.2}, _contrast(0.2), 95),
}

# Notas del manifiesto. Se dejan como se escribieron: cambiarlas cambia su hash.
NOTES = {
    "proposito": (
        "Conjunto común del experimento que compara el sistema base (A), las funciones "
        "de apoyo aplicadas siempre (B) y el grafo que decide cuándo aplicarlas (C). "
        "Los niveles son los del barrido de baseline-A sobre el espécimen donde la "
        "lectura falla: σ=2 y contraste 20% (no se leen nombre ni sexo), σ=3 (falso "
        "INVALIDO) y JPEG 20 (falla CROSS_NIF)."
    ),
    "degradaciones": (
        "Funciones de scripts/robustness_sweep.py a través de generate(): desenfoque "
        "gaussiano de PIL (radius=sigma), contraste px*f + (1-f)*128, y reguardado en "
        "JPEG a la calidad indicada (95 para desenfoque y contraste, 20 para el nivel "
        "JPEG). La degradación es determinista: --verify lo comprueba por hash."
    ),
    "dos_caras_mismo_nivel": (
        "Se degradan las dos caras con el mismo nivel. En la realidad son capturas "
        "distintas y podrían tener calidades distintas; degradarlas por separado "
        "multiplicaría el conjunto y no cabía en el plazo."
    ),
    "nivel_original": (
        "El nivel original copia los bytes de las imágenes del ground truth, sin "
        "reguardar: coincide con lo que evalúa scripts/evaluate_adversarial_cases.py. "
        "Por eso el original no pasa por el reguardado en JPEG que sí tienen los niveles "
        "degradados, y la comparación entre el original y sus niveles incluye esa "
        "diferencia."
    ),
    "sin_degradar": (
        "case_22, case_23 y case_24 ya están degradados (JPEG 50, desenfoque σ=1 y "
        "contraste 60%): degradarlos otra vez apilaría degradaciones, así que entran "
        "sin degradar como controles del sistema base. case_16 (falsificación "
        "coherente) entra sin degradar: sale VALIDO por diseño y comprueba que los tres "
        "sistemas lo mantienen."
    ),
    "nitidez_de_partida": (
        "Los anversos manipulados no son comparables entre sí en nitidez de partida: "
        "Nano Banana los reescribió a 1024x651 con varianzas del laplaciano muy "
        "distintas entre sí y respecto al espécimen (ver images.*.laplacian_var). Al "
        "desenfocar convergen, pero en JPEG y contraste la diferencia puede notarse. "
        "Es una limitación declarada, no corregida. laplacian_var: varianza del "
        "laplaciano de 4 vecinos sobre la imagen completa en gris (PIL, a su tamaño); "
        "focus_filter: la métrica del filtro de calidad (teselas, ancho 1000)."
    ),
    "filtro_no_rechaza": (
        "En el experimento no hay veredicto de 'repetir captura': el filtro de calidad "
        "marca las verificaciones afectadas como no evaluables por calidad y el "
        "veredicto se emite igual. En un sistema real correspondería pedir una captura "
        "nueva (NO_CONCLUYENTE está reservado para eso); aquí no se usa porque las "
        "imágenes son fijas y sin veredicto no habría nada que comparar."
    ),
    "expectativas": (
        "autentico: esperado valido, aceptable valido o revision_manual, nunca invalido. "
        "manipulado en el nivel original: la expectativa estricta de su ground truth, "
        "nunca valido. manipulado degradado: esperado el veredicto del ground truth, "
        "aceptable también revision_manual (puede no haber podido comprobarlo), nunca "
        "valido. limite_por_diseno (case_16): valido. control_base: la del ground truth "
        "(acceptable_decisions), nunca invalido. El manifiesto recoge lo esperado por "
        "diseño, no lo que sale."
    ),
}


# ---------------------------------------------------------------------------
# Casos base
# ---------------------------------------------------------------------------

def load_base(case_id: str, variant_id: str | None) -> dict:
    """Ground truth e imágenes de un caso, las mismas que evalúa evaluate_adversarial_cases."""
    label = f"case_{variant_id}" if variant_id else case_id
    front, back, gt = next((f, b, g) for _, lb, f, b, g in iter_cases() if lb == label)
    if not front or not back:
        raise FileNotFoundError(f"{label}: sin imagen (front={front}, back={back})")
    num = case_id.split("_")[1]
    (gt_path,) = sorted(SYNTHETIC_DIR.glob(f"case{num}-*/ground_truth.json"))
    variant = None
    if variant_id:
        (variant,) = [v for v in gt["variants"] if v.get("variant_id") == variant_id]
    return {"label": label, "gt": gt, "gt_path": gt_path, "variant": variant,
            "front": Path(front), "back": Path(back)}


def inherited(base: dict) -> dict:
    """Lo que el documento hereda del ground truth de su caso."""
    gt = base["gt"]
    keys = ("manipulation_type", "fields_modified", "expected_decision", "acceptable_decisions",
            "expected_failing_verifications", "expected_reason_codes",
            "expected_failing_check_digits")
    out = {k: gt[k] for k in keys if k in gt}
    out["ground_truth"] = base["gt_path"].as_posix()
    if base["variant"]:
        out["variant_id"] = base["variant"]["variant_id"]
        out["altered_appearance"] = base["variant"].get("altered_appearance")
    return out


def expectation(role: str, level: str, gt: dict) -> dict:
    """Veredictos aceptables y prohibidos según el rol y el nivel (ver NOTES)."""
    expected = gt["expected_decision"]
    if role == "autentico":
        acceptable, forbidden = ["valido", "revision_manual"], ["invalido"]
    elif role == "manipulado" and level == "original":
        acceptable, forbidden = list(gt.get("acceptable_decisions") or [expected]), ["valido"]
    elif role == "manipulado":
        acceptable = list(dict.fromkeys([expected, "revision_manual"]))
        forbidden = ["valido"]
    elif role == "limite_por_diseno":
        acceptable, forbidden = ["valido"], []
    else:  # control_base
        acceptable, forbidden = list(gt.get("acceptable_decisions") or [expected]), ["invalido"]
    return {"role": role, "expected_decision": expected, "acceptable_decisions": acceptable,
            "forbidden_decisions": forbidden}


# ---------------------------------------------------------------------------
# Imágenes
# ---------------------------------------------------------------------------

def image_stats(path: Path) -> dict:
    """Hash, tamaño, nitidez y calidad JPEG estimada de una imagen."""
    from src.quality.image_quality import canonical_gray, estimate_jpeg_quality, focus_metrics

    data = path.read_bytes()
    with Image.open(path) as img:
        size = img.size
        quality, _ = estimate_jpeg_quality(img)
        native = np.asarray(img.convert("RGB").convert("L"), dtype=np.float64)
        canonical = canonical_gray(img)
    return {
        "path": path.as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "size": list(size),
        # Varianza del laplaciano de la imagen completa, a su tamaño (nitidez de partida).
        "laplacian_var": round(focus_metrics(native)[1], 2),
        # Métrica de enfoque del filtro de calidad (teselas, ancho 1000), informativa.
        "focus_filter": round(focus_metrics(canonical)[0], 2),
        "jpeg_quality_estimated": quality,
    }


def build() -> list[dict]:
    """Genera todas las imágenes en OUT_DIR y devuelve las entradas del manifiesto."""
    docs = []
    plan = [(b, LEVELS) for b in DEGRADED_BASES] + [(b, {"original": None}) for b in UNDEGRADED]
    for (case_id, variant_id, role), levels in plan:
        base = load_base(case_id, variant_id)
        tag = "case" + base["label"].removeprefix("case_").lstrip("0")  # case_07 -> case7
        names = (f"front_{tag}_degraded.jpg", f"back_{tag}_degraded.jpg")
        for level, spec in levels.items():
            doc_id = f"{base['label']}__{level}"
            out = OUT_DIR / doc_id
            if spec is None:
                out.mkdir(parents=True, exist_ok=True)
                front, back = out / names[0], out / names[1]
                shutil.copyfile(base["front"], front)
                shutil.copyfile(base["back"], back)
                degradation = {"transform": "none", "reguardado": False}
            else:
                transform, params, fn, quality = spec
                front, back = map(Path, generate(fn, quality, out, front=base["front"],
                                                 back=base["back"], names=names))
                degradation = {"transform": transform, **params, "jpeg_guardado": quality,
                               "reguardado": True}
            docs.append({
                "id": doc_id,
                "base_case": base["label"],
                "level": level,
                "degradation": degradation,
                "front": front.as_posix(),
                "back": back.as_posix(),
                "source": {"front": base["front"].as_posix(), "back": base["back"].as_posix()},
                "images": {"front": image_stats(front), "back": image_stats(back)},
                "ground_truth": inherited(base),
                "expectation": expectation(role, level, base["gt"]),
            })
    return docs


def manifest(docs: list[dict]) -> dict:
    """El manifiesto completo: niveles, notas y documentos."""
    return {
        "meta": {
            "generator": "scripts/data_generation/generate_degraded_set.py",
            "levels": {k: (None if v is None
                           else {"transform": v[0], **v[1], "jpeg_guardado": v[3]})
                       for k, v in LEVELS.items()},
            "count": len(docs),
            "notes": NOTES,
        },
        "documents": docs,
    }


def differing_images(docs: list[dict], saved: list[dict]) -> list[str]:
    """Imágenes generadas cuyo nombre, hash o tamaño no es el del manifiesto."""
    def key(d: dict, side: str) -> tuple:
        image = d["images"][side]
        return image["path"], image["sha256"], image["bytes"]

    expected = {(d["id"], s): key(d, s) for d in saved for s in ("front", "back")}
    got = {(d["id"], s): key(d, s) for d in docs for s in ("front", "back")}
    return [f"{doc_id} {side}: manifiesto={expected.get((doc_id, side))} "
            f"generada={got.get((doc_id, side))}"
            for doc_id, side in sorted(expected.keys() | got.keys())
            if expected.get((doc_id, side)) != got.get((doc_id, side))]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Regenera el conjunto degradado.")
    parser.add_argument("--manifest", action="store_true",
                        help="reescribe también el manifiesto (cambia su hash)")
    args = parser.parse_args()

    docs = build()
    path = OUT_DIR / MANIFEST_NAME
    if args.manifest:
        path.write_text(json.dumps(manifest(docs), indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"{len(docs)} documentos en {OUT_DIR}; manifiesto reescrito: {path}")
        return

    saved = json.loads(path.read_text(encoding="utf-8"))["documents"]
    bad = differing_images(docs, saved)
    print(f"{len(docs)} documentos en {OUT_DIR}; imágenes distintas del manifiesto: {len(bad)}")
    for line in bad:
        print(f"  {line}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
