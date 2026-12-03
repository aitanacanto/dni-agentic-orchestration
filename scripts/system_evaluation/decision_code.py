"""Comprueba si el código del veredicto difiere del de una etiqueta del sistema base.

Compara el árbol sintáctico de cada fichero sin docstrings (los comentarios no forman
parte del árbol): vacío significa que el código que decide es el de la etiqueta. Un
fichero añadido, borrado o que no sea .py cuenta siempre como cambio.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Etiqueta del sistema base: el código del veredicto de cualquier ejecución se compara con ella.
BASELINE_TAG = "baseline-A"

# Código que verifica y decide, común a todas las configuraciones. La orquestación y las
# funciones de apoyo quedan fuera: para ellas la garantía es comparar sus ejecuciones.
DECISION_CODE = [
    "src/decision", "src/pipeline", "src/validation", "src/ocr",
    "src/extraction", "src/mrz", "src/normalization", "src/schemas.py",
]

DOCSTRING_OWNERS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def git(*args: str) -> str:
    """Salida de un comando git en el repo, o una cadena vacía si falla."""
    try:
        completed = subprocess.run(["git", *args], capture_output=True, text=True,
                                   encoding="utf-8", cwd=REPO, check=False)
    except OSError:
        return ""
    return completed.stdout.strip()


def tag_exists(tag: str) -> bool:
    return bool(git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"))


def semantic_changes(tag: str) -> list[str] | None:
    """Ficheros del código del veredicto que difieren de la etiqueta; None si no existe."""
    if not tag_exists(tag):
        return None
    changed = git("diff", "--name-only", tag, "--", *DECISION_CODE).splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard", "--", *DECISION_CODE).splitlines()
    return [path for path in dict.fromkeys(changed + untracked) if _code_differs(tag, path)]


def decision_code_meta(tag: str, *, report: bool = True) -> dict[str, list[str] | None]:
    """Clave para la cabecera de una ejecución. Avisa si el código difiere o falta la etiqueta."""
    changes = semantic_changes(tag)
    if report and changes is None:
        print(f"AVISO: no existe la etiqueta {tag}; "
              "no se puede comprobar el código del veredicto.")
    elif report and changes:
        print(f"AVISO: el código del veredicto difiere de {tag}: {changes}")
    return {f"decision_code_semantic_changes_since_{tag.replace('-', '_')}": changes}


def _code_differs(tag: str, path: str) -> bool:
    """Si el código de un fichero difiere del de la etiqueta, sin contar docstrings."""
    current = REPO / path
    if not path.endswith(".py") or not current.is_file():
        return True
    old = subprocess.run(["git", "show", f"{tag}:{path}"], capture_output=True, text=True,
                         encoding="utf-8", cwd=REPO, check=False)
    if old.returncode != 0:
        return True
    try:
        new_source = current.read_text(encoding="utf-8")
        return _without_docstrings(old.stdout) != _without_docstrings(new_source)
    except SyntaxError:
        return True


def _without_docstrings(source: str) -> str:
    """Árbol sintáctico del código sin los docstrings de módulo, clase y función."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, DOCSTRING_OWNERS):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:]
    return ast.dump(tree, include_attributes=False)
