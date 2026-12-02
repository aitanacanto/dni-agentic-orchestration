"""Genera los 100 reversos sintéticos de MIDV-2020 esp_id, con una MRZ coherente con lo
anotado en cada anverso.

Escribe en data/synthetic/MIDV2020/esp_id_backs/<NN>/ el back.jpg y su ground_truth.json.
El pipeline sobre los 100 pares lo ejecuta scripts/component_evaluation/run_midv_batch.py.

Los anversos de MIDV son DNI 2.0, pero la plantilla del reverso sale de
data/raw/3.0/back.png, un DNI 3.0: los pares son quimeras 2.0/3.0. No afecta a la MRZ
(TD1 es igual en las dos generaciones) ni a las verificaciones cruzadas, que solo leen la
MRZ, pero sí a cualquier lectura del reverso basada en su maqueta. El sufijo _30 de
TEMPLATE_30 y CALIBRATION_30 describe la plantilla, no el par.

Uso:
    python scripts/data_generation/mrz_generator/generate_midv_backs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.data_generation.mrz_generator.mrz_builder import build_mrz_td1  # noqa: E402
from scripts.data_generation.mrz_generator.parse_midv_annotations import (  # noqa: E402
    load_esp_id_annotations,
)
from scripts.data_generation.mrz_generator.renderer import render_mrz_on_template  # noqa: E402

FRONT_DIR = Path("data/synthetic/MIDV2020/esp_id")
BACKS_DIR = Path("data/synthetic/MIDV2020/esp_id_backs")
TEMPLATE_30 = "data/templates/back_template_clean_30.png"
CALIBRATION_30 = "data/templates/mrz_calibration_30.json"
FONT_PATH = "assets/fonts/OCRB.ttf"


def generate_all_backs(backs_dir: Path = BACKS_DIR) -> dict[str, Path]:
    """Genera los reversos y su ground truth; devuelve {anverso: reverso}."""
    annotations = load_esp_id_annotations()
    generated: dict[str, Path] = {}

    for filename in sorted(annotations):
        fields = annotations[filename]
        doc_id = filename.replace(".jpg", "")
        out_dir = backs_dir / doc_id
        out_path = out_dir / "back.jpg"

        lines, meta = build_mrz_td1(
            support_number=fields["support_number"],
            nif=fields["nif"],
            birth_date=fields["birth_date"],
            sex=fields["sex"],
            expiry_date=fields["expiry_date"],
            nationality=fields["nationality"],
            surname1=fields["surname1"],
            surname2=fields["surname2"],
            given_name=fields["given_name"],
        )

        render_mrz_on_template(
            lines,
            template_path=TEMPLATE_30,
            calibration_path=CALIBRATION_30,
            font_path=FONT_PATH,
            out_path=str(out_path),
        )

        gt = {
            "case_id": f"midv_{doc_id}",
            "source": "MIDV-2020 esp_id",
            "front_image": str(FRONT_DIR / filename),
            "back_image": str(out_path),
            "fields": fields,
            "mrz_lines": lines,
            "mrz_meta": meta,
            "tool_used": "mrz_generator (anverso 2.0 + plantilla reverso 3.0)",
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "ground_truth.json").write_text(
            json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        generated[filename] = out_path

    return generated


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Genera los 100 reversos de MIDV-2020.")
    parser.add_argument("--out-dir", type=Path, default=BACKS_DIR,
                        help="carpeta de los reversos (por defecto, la de MIDV)")
    args = parser.parse_args()
    generated = generate_all_backs(args.out_dir)
    print(f"{len(generated)} reversos en {args.out_dir}")
