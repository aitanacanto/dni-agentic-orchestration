"""Valida un DNI desde la línea de comandos con el sistema A (DocumentPipeline, sin grafo).

Uso:
    python main.py --front <anverso> --back <reverso> [--ocr paddleocr] [--output result.json]

Sin argumentos valida el espécimen del DNI 4.0. Sale con código 0 si el veredicto es
VALIDO y 1 en cualquier otro caso.
"""
from __future__ import annotations

import warnings

# Avisos de las dependencias que no dicen nada útil; tienen que ir antes de importar el OCR.
# requests no reconoce las versiones de urllib3 y charset_normalizer que instala paddleocr.
warnings.filterwarnings("ignore",
                        message=r".*urllib3.*chardet.*charset_normalizer.*doesn't match.*")
# Paddle avisa de que no hay ccache, que solo importa al compilar.
warnings.filterwarnings("ignore", message=r".*No ccache found.*", category=UserWarning)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from src.explanation import explain  # noqa: E402
from src.pipeline.document_pipeline import DocumentPipeline  # noqa: E402
from src.schemas import Decision  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valida un DNI español con el sistema A.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--front", default="data/raw/4.0/front.jpg", help="Imagen del anverso.")
    parser.add_argument("--back", default="data/raw/4.0/back.jpg", help="Imagen del reverso.")
    parser.add_argument("--ocr", default="paddleocr", choices=["paddleocr", "doctr", "tesseract"],
                        help="Motor OCR.")
    parser.add_argument("--output", type=Path, default=None,
                        help="JSON donde guardar el resultado completo (opcional).")
    parser.add_argument("--quiet", action="store_true",
                        help="Silencia los mensajes de carga de los modelos de PaddleOCR.")
    args = parser.parse_args(argv)

    print(f"Anverso: {args.front}\nReverso: {args.back}\nMotor OCR: {args.ocr}")
    if args.quiet:
        # PaddleX escribe la carga de los modelos en stdout y stderr.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pipeline = DocumentPipeline(ocr_engine=args.ocr)
    else:
        pipeline = DocumentPipeline(ocr_engine=args.ocr)

    result = pipeline.run(args.front, args.back)
    vr = result["validation_result"]

    _print_section("CAMPOS DEL ANVERSO", result["front"]["fields"])
    _print_section("CAMPOS DEL REVERSO", result["back"]["fields"])
    _print_section("CAMPOS JUNTADOS", result["merged_fields"])
    _print_section("VALIDACIÓN CRUZADA", result["validation"]["cross_validation"])
    _print_section("RESULTADO", vr.model_dump_json(indent=2))
    _print_section("EXPLICACIÓN", explain(result))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_safe(result), indent=4, ensure_ascii=False),
                               encoding="utf-8")
        print(f"\nResultado guardado en {args.output}")

    print(f"\nVeredicto: {vr.decision.value.upper()}")
    return 0 if vr.decision == Decision.VALIDO else 1


def _print_section(title: str, content) -> None:
    """Un bloque de la salida con su título."""
    print(f"\n=== {title} ===")
    text = content if isinstance(content, str) else str(content)
    try:
        print(text)
    except UnicodeEncodeError:  # consolas de Windows sin UTF-8
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))


def _json_safe(result: dict) -> dict:
    """El resultado del pipeline con el ValidationResult pasado a dict."""
    return {key: (value.model_dump(mode="json") if key == "validation_result" else value)
            for key, value in result.items()}


if __name__ == "__main__":
    sys.exit(main())
