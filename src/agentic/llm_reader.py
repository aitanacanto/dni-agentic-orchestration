"""Lector LLM: el modelo de lenguaje con visión lee el recorte en lugar de PaddleOCR.

Tiene la firma de OcrFn, así que las herramientas del agente no cambian: localizan la
zona, la recortan y se la pasan; aquí solo cambia quién lee. Lo usa D_lector, en el que
deciden las reglas, con el mismo Bonsai que E servido por llama-server con su mmproj.
Las reglas de la relectura siguen igual: solo recupera lo que falta, el valor se acepta
por su forma y nunca se lee una cara por debajo del umbral.

El modelo devuelve texto sin posiciones: sale como una sola detección que ocupa todo el
recorte, que es lo que necesitan los parsers. Las etiquetas pequeñas, que en PaddleOCR se
quitan por altura, aquí se quitan en el prompt. Modos, como en el planificador: directo,
grabar y repetir. Cada lectura se graba por el hash del recorte y del prompt.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from src.agentic.llm_planner import MODOS, PROMPTS, SEMILLA, ErrorLLM, _ruta_relativa, _sha256
from src.contract.evidence import RereadParams

VERSION = "v1"
VACIO = "VACIO"  # lo que responde el modelo cuando no lee nada
MAX_TOKENS = 48

Box = tuple[float, float, float, float]


class SinLectura(Exception):
    """En modo repetir, no hay lectura grabada para ese recorte."""


def cargar_prompt(version: str = VERSION) -> str:
    """El prompt del lector de esa versión."""
    return (PROMPTS / f"lector_{version}.md").read_text(encoding="utf-8").strip()


def png_base64(crop: np.ndarray) -> str:
    """El recorte (BGR) en PNG y base64, sin pérdida."""
    ok, png = cv2.imencode(".png", crop)
    if not ok:
        raise ValueError("no se pudo codificar el recorte")
    return base64.b64encode(png.tobytes()).decode("ascii")


def limpiar(salida: str | None) -> str:
    """El texto leído en una línea, o "" si el modelo dice que no lee nada."""
    texto = " ".join((salida or "").replace('"', " ").split())
    if texto.upper().strip(".") == VACIO:
        return ""
    return texto


class ClienteVision:
    """Cliente de /v1/chat/completions con una imagen; temperatura 0 y semilla fija."""

    def __init__(self, url: str = "http://127.0.0.1:8080", modelo: str = "local",
                 timeout_s: float = 120.0, semilla: int = SEMILLA) -> None:
        self.url = url.rstrip("/")
        self.modelo = modelo
        self.timeout_s = timeout_s
        self.semilla = semilla

    def cuerpo(self, prompt: str, imagen_b64: str) -> dict:
        """La petición: la imagen primero y después el prompt, sin razonamiento."""
        imagen = {"type": "image_url",
                  "image_url": {"url": f"data:image/png;base64,{imagen_b64}"}}
        texto = {"type": "text", "text": prompt}
        return {"model": self.modelo, "temperature": 0, "seed": self.semilla,
                "max_tokens": MAX_TOKENS,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "messages": [{"role": "user", "content": [imagen, texto]}]}

    def leer(self, prompt: str, imagen_b64: str) -> str:
        """Lo que responde el modelo; ErrorLLM si no responde."""
        peticion = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(self.cuerpo(prompt, imagen_b64)).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(peticion, timeout=self.timeout_s) as respuesta:
                datos = json.load(respuesta)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ErrorLLM(str(error)) from error
        try:
            return datos["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise ErrorLLM(f"respuesta sin contenido: {datos!r:.200}") from error


class GrabacionLecturas:
    """Las lecturas del modelo en un único JSON, por el hash del recorte y del prompt.

    El recorte sale igual en cada ejecución, así que su hash identifica la lectura sin
    depender de la ruta de la imagen.
    """

    def __init__(self, carpeta: str | Path) -> None:
        self.carpeta = Path(carpeta)
        self.datos: dict = {"lecturas": {}}
        if self._path().exists():
            self.datos = json.loads(self._path().read_text(encoding="utf-8"))

    def _path(self) -> Path:
        """Fichero de la grabación."""
        return self.carpeta / "lecturas.json"

    def guardar(self, clave: str, registro: dict) -> None:
        """Añade una lectura y reescribe el fichero."""
        self.datos["lecturas"][clave] = registro
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self._path().write_text(json.dumps(self.datos, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")

    def leer(self, clave: str) -> dict:
        """La lectura grabada de un recorte; SinLectura si no está."""
        try:
            return self.datos["lecturas"][clave]
        except KeyError:
            raise SinLectura(f"sin lectura grabada para el recorte {clave[:12]}") from None


class LectorLLM:
    """OcrFn que lee con el modelo. Si el modelo falla, no lee nada (como un OCR vacío)."""

    def __init__(self, cliente: ClienteVision | None = None, *, modo: str = "directo",
                 grabacion: GrabacionLecturas | None = None, version: str = VERSION) -> None:
        if modo not in MODOS:
            raise ValueError(f"modo desconocido: {modo} (disponibles: {MODOS})")
        if modo != "directo" and grabacion is None:
            raise ValueError(f"el modo {modo} necesita una GrabacionLecturas")
        if modo != "repetir" and cliente is None:
            raise ValueError(f"el modo {modo} necesita un cliente del modelo")
        self.cliente = cliente
        self.modo = modo
        self.grabacion = grabacion
        self.version = version
        self.prompt = cargar_prompt(version)
        self.prompt_hash = _sha256(self.prompt)[:12]
        self.lecturas: list[dict] = []  # las de esta ejecución, para el informe

    def __call__(self, crop: np.ndarray, params: RereadParams) -> list[tuple[str, Box]]:
        """Lee el recorte: una detección que ocupa todo el recorte, o ninguna."""
        imagen = png_base64(crop)
        clave = _sha256(imagen + self.prompt_hash)
        registro = self._consultar(imagen, clave)
        self.lecturas.append({"clave": clave[:16], **registro})
        texto = limpiar(registro["salida"])
        if not texto:
            return []
        alto, ancho = crop.shape[:2]
        return [(texto, (0.0, 0.0, float(ancho), float(alto)))]

    def _consultar(self, imagen: str, clave: str) -> dict:
        """Pregunta al modelo (o a la grabación, al repetir) y devuelve el registro."""
        if self.modo == "repetir":
            return self.grabacion.leer(clave)
        inicio = time.perf_counter()
        salida, error = None, None
        try:
            salida = self.cliente.leer(self.prompt, imagen)
        except ErrorLLM as fallo:
            error = f"el modelo no respondió: {fallo}"
        registro = {"salida": salida, "error": error,
                    "llm_ms": round((time.perf_counter() - inicio) * 1000, 3),
                    "modelo": self.cliente.modelo, "prompt_hash": self.prompt_hash}
        if self.modo == "grabar":
            self.grabacion.guardar(clave, registro)
        return registro

    def descripcion(self) -> dict:
        """Para la cabecera de una evaluación."""
        grabacion = None
        if self.grabacion is not None:
            grabacion = _ruta_relativa(self.grabacion.carpeta)
        return {"prompt_version": self.version, "prompt_hash": self.prompt_hash,
                "modelo": getattr(self.cliente, "modelo", None), "modo": self.modo,
                "url": getattr(self.cliente, "url", None), "grabacion": grabacion}


def desde_entorno() -> LectorLLM:
    """El lector según el entorno: DVA_LLM_URL, DVA_LLM_MODELO y DVA_LLM_TIMEOUT_S, como el
    planificador, y DVA_LECTOR_MODO (directo | grabar | repetir), DVA_LECTOR_GRABACION
    (carpeta, obligatoria al grabar o repetir) y DVA_LECTOR_PROMPT (v1)."""
    modo = os.environ.get("DVA_LECTOR_MODO", "directo")
    cliente = None
    if modo != "repetir":
        cliente = ClienteVision(
            url=os.environ.get("DVA_LLM_URL", "http://127.0.0.1:8080"),
            modelo=os.environ.get("DVA_LLM_MODELO", "local"),
            timeout_s=float(os.environ.get("DVA_LLM_TIMEOUT_S", "120")))
    grabacion = None
    carpeta = os.environ.get("DVA_LECTOR_GRABACION")
    if carpeta:
        grabacion = GrabacionLecturas(carpeta)
    return LectorLLM(cliente, modo=modo, grabacion=grabacion,
                     version=os.environ.get("DVA_LECTOR_PROMPT", VERSION))
