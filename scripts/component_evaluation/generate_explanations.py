"""Genera el texto de la plantilla de explicación de cada documento de un conjunto con un
sistema, y comprueba que es fiel y completo.

Uso:
    python scripts/component_evaluation/generate_explanations.py --set degradado --system C
    python scripts/component_evaluation/generate_explanations.py --set adversarial --system A

Escribe en --out-dir (por defecto results/explicaciones):
    <conjunto>_<sistema>.md    el texto de cada documento, uno detrás de otro
    <conjunto>_<sistema>.json  las tres comprobaciones, documento a documento

La plantilla es determinista, así que no hay experimento: se genera el texto de
todo lo que ya está evaluado y se comprueban tres cosas.

1. Fidelidad: cada frase lleva detrás un código o un estado del informe. Se
   comprueba que el origen que declara cada frase existe de verdad en los pasos
   del contrato, y que ninguna frase sale de un código sin redactar.
2. Cobertura: ningún veredicto sin explicación, y una frase por cada
   verificación fallida y por cada verificación sin evaluar.
3. Motivos filtrados: los motivos del módulo de decisión que la plantilla no repite por
   apuntar a una verificación que no está fallida (métrica 9 del experimento).

No evalúa aciertos: para eso están evaluate_degraded_set.py y
evaluate_adversarial_cases.py. Aquí solo se redacta lo que ellos ya calculan.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")

from scripts.system_evaluation.evaluate_adversarial_cases import (  # noqa: E402
    GRAPH_MODES,
    iter_cases,
    make_runner,
)
from src.contract.step_result import StepKind, StepStatus  # noqa: E402
from src.explanation import explain_parts  # noqa: E402

MANIFEST = Path("data/degraded/manifest.json")
DEFAULT_OUT_DIR = Path("results/explicaciones")
ORIGENES = ("decision_mode:", "STEP:", "SUPPORT_LOG:", "AGENT_LOG:", "AVISO:")


def documentos_degradados() -> list[tuple[str, str, str]]:
    """(id, anverso, reverso) de los 54 degradados."""
    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    return [(d["id"], d["front"], d["back"]) for d in docs]


def documentos_adversariales() -> list[tuple[str, str, str]]:
    """(id, anverso, reverso) de los 27 adversariales, con el recorrido de iter_cases."""
    salida = []
    for _, label, front, back, _ in iter_cases():
        if front and back:
            salida.append((label, front, back))
    return salida


CONJUNTOS = {"degradado": documentos_degradados, "adversarial": documentos_adversariales}


def comprobar(exp, pasos) -> dict:
    """Las tres comprobaciones sobre un documento."""
    checks = {p.step_id.value: p for p in pasos if p.kind is StepKind.CHECK}
    fallidas = [c for c, p in checks.items() if p.status is StepStatus.FAILED]
    sin_evaluar = [c for c, p in checks.items() if p.status is StepStatus.NOT_EVALUABLE]

    # 1. Fidelidad: origen declarado y existente, y ninguna frase sin redactar.
    infieles = []
    for f in exp.frases:
        if not f.origen.startswith(ORIGENES):
            infieles.append({"frase": f.texto, "motivo": "origen desconocido"})
        elif "no tiene frase" in f.texto:
            infieles.append({"frase": f.texto, "motivo": "código sin redactar"})
        elif f.origen.startswith("STEP:"):
            _, step_id, code = (f.origen.split(":", 2) + [""])[:3]
            paso = next((p for p in pasos if p.step_id.value == step_id), None)
            if paso is None:
                infieles.append({"frase": f.texto, "motivo": f"paso inexistente: {step_id}"})
            elif code and paso.kind is StepKind.CHECK:
                real = paso.reason_code.value if paso.reason_code else ""
                if real != code:
                    infieles.append({"frase": f.texto,
                                     "motivo": f"código declarado {code}, real {real}"})

    # 2. Cobertura.
    huecos = []
    if not exp.veredicto.texto.startswith("VEREDICTO:"):
        huecos.append("sin frase de veredicto")
    if len(exp.fallos) != len(fallidas):
        huecos.append(f"{len(fallidas)} fallidas y {len(exp.fallos)} frases")
    if len(exp.sin_comprobar) != len(sin_evaluar):
        huecos.append(f"{len(sin_evaluar)} sin evaluar y {len(exp.sin_comprobar)} frases")

    return {
        "fallidas": fallidas,
        "sin_evaluar": sin_evaluar,
        "frases": len(exp.frases),
        "fidelidad": infieles,
        "cobertura": huecos,
        "motivos_filtrados": [list(m) for m in exp.motivos_filtrados],
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", dest="conjunto", required=True, choices=sorted(CONJUNTOS))
    parser.add_argument("--system", default="A", choices=("A", *GRAPH_MODES))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    documentos = CONJUNTOS[args.conjunto]()
    run = make_runner(args.system).run
    print(f"{len(documentos)} documentos · conjunto {args.conjunto} · sistema {args.system}")

    textos, informe = [], {}
    for i, (doc_id, front, back) in enumerate(documentos, 1):
        resultado = run(front, back)
        exp = explain_parts(resultado)
        pasos = resultado.get("steps") or []
        if not pasos:
            from src.contract.legacy_adapter import adapt_verifications
            pasos = list(adapt_verifications(resultado))
        informe[doc_id] = comprobar(exp, pasos)
        textos.append(f"## {doc_id}\n\n```\n{exp.texto()}```\n")
        marca = ""
        if informe[doc_id]["fidelidad"] or informe[doc_id]["cobertura"]:
            marca = "  <-- REVISAR"
        print(f"  [{i:2d}/{len(documentos)}] {doc_id:24s} "
              f"{len(exp.fallos)} fallos · {len(exp.sin_comprobar)} sin comprobar · "
              f"{len(exp.motivos_filtrados)} motivos filtrados{marca}", flush=True)

    infieles = {d: v["fidelidad"] for d, v in informe.items() if v["fidelidad"]}
    huecos = {d: v["cobertura"] for d, v in informe.items() if v["cobertura"]}
    filtrados = {d: v["motivos_filtrados"] for d, v in informe.items() if v["motivos_filtrados"]}
    resumen = {
        "conjunto": args.conjunto,
        "sistema": args.system,
        "generado": datetime.now().isoformat(timespec="seconds"),
        "documentos": len(documentos),
        "1_fidelidad": {"frases_sin_respaldo": sum(len(v) for v in infieles.values()),
                        "documentos": infieles},
        "2_cobertura": {"documentos_incompletos": len(huecos), "documentos": huecos},
        "3_motivos_filtrados": {
            "n": sum(len(v) for v in filtrados.values()),
            "documentos": len(filtrados),
            "detalle": filtrados,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = f"{args.conjunto}_{args.system}"
    cabecera = (f"# Explicaciones · conjunto {args.conjunto} · sistema {args.system}\n\n"
                f"Generado por `scripts/component_evaluation/generate_explanations.py` el "
                f"{resumen['generado']}. {len(documentos)} documentos.\n\n")
    (args.out_dir / f"{base}.md").write_text(cabecera + "\n".join(textos), encoding="utf-8")
    (args.out_dir / f"{base}.json").write_text(
        json.dumps({"resumen": resumen, "documentos": informe}, ensure_ascii=False, indent=2)
        + "\n", encoding="utf-8")

    print("\n" + json.dumps({k: resumen[k] for k in
                             ("1_fidelidad", "2_cobertura", "3_motivos_filtrados")},
                            ensure_ascii=False, indent=2)[:2000])
    print(f"\nTextos: {args.out_dir / (base + '.md')}\nComprobaciones: "
          f"{args.out_dir / (base + '.json')}")


if __name__ == "__main__":
    main()
