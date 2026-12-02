"""Genera los reversos de los casos 04 a 08 (dígitos de control y línea 2 de la MRZ) y la
prueba de ida y vuelta con la MRZ del espécimen.

cases: dibuja la MRZ corrupta de cada caso sobre la plantilla limpia y sobrescribe su
back_caseN.jpg. Antes comprueba que la MRZ y la corrupción coinciden con las de su
ground_truth.json, que no se toca (lleva notas y expectativas añadidas a mano).
roundtrip: dibuja la MRZ exacta del espécimen en data/synthetic/roundtrip/back.jpg, para
pasarla por el pipeline y ver que se lee igual que la original.

Uso:
    python scripts/data_generation/mrz_generator/generate_cases.py --step cases
    python scripts/data_generation/mrz_generator/generate_cases.py --step roundtrip
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.data_generation.mrz_generator.mrz_builder import build_mrz_td1  # noqa: E402
from scripts.data_generation.mrz_generator.renderer import render_mrz_on_template  # noqa: E402
from scripts.data_generation.mrz_generator.test_fidelity import (  # noqa: E402
    CARMEN,
    REF_LINE1,
    REF_LINE2,
    REF_LINE3,
)

SYNTHETIC_DIR = Path("data/synthetic")
FRONT_SPECIMEN = "data/raw/4.0/front.jpg"
ROUNDTRIP_BACK = "data/synthetic/roundtrip/back.jpg"

# (carpeta del caso, número, corrupción de la MRZ)
CASES = [
    ("case04-mrz_support_check", 4, {"doc_number_check": "9"}),
    ("case05-mrz_birth_check", 5, {"birth_check": "7"}),
    ("case06-mrz_expiry_check", 6, {"expiry_check": "1"}),
    ("case07-mrz_composite_check", 7, {"composite": "0"}),
    ("case08-mrz_truncated_line2", 8, {"line2_truncate": 28}),
]


def run_roundtrip() -> str:
    """Comprueba que la MRZ del espécimen sale idéntica y la dibuja."""
    lines, _ = build_mrz_td1(**CARMEN)
    refs = [REF_LINE1, REF_LINE2, REF_LINE3]
    for i, (got, exp) in enumerate(zip(lines, refs), start=1):
        if got != exp:
            raise AssertionError(f"Fidelidad rota en línea {i}:\n  got: {got}\n  exp: {exp}")
    out = render_mrz_on_template(lines, out_path=ROUNDTRIP_BACK)
    print(f"[roundtrip] MRZ fiel al espécimen. Reverso sintético: {out}")
    print(f"[roundtrip] Anverso para el pipeline: {FRONT_SPECIMEN}")
    return out


def generate_cases() -> None:
    """Dibuja el reverso de cada caso tras comprobarlo contra su ground truth."""
    for dirname, number, corrupt in CASES:
        case_dir = SYNTHETIC_DIR / dirname
        gt = json.loads((case_dir / "ground_truth.json").read_text(encoding="utf-8"))
        lines, meta = build_mrz_td1(**CARMEN, corrupt=corrupt)
        if lines != gt["mrz_lines"] or meta["corruptions"] != gt["corruption_detail"]:
            raise AssertionError(f"{dirname}: la MRZ generada no es la de su ground truth")

        back_path = render_mrz_on_template(lines, out_path=str(case_dir / f"back_case{number}.jpg"))
        print(f"[case_{number:02d}] {back_path} · corrupción {meta['corruptions']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reversos de los casos MRZ sintéticos.")
    parser.add_argument("--step", choices=["roundtrip", "cases"], required=True)
    args = parser.parse_args()
    if args.step == "roundtrip":
        run_roundtrip()
    else:
        generate_cases()


if __name__ == "__main__":
    main()
