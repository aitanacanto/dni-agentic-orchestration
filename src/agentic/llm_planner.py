"""Planificador LLM del agente (E): la misma firma que planner.siguiente_accion.

Elige un modelo de lenguaje local servido por llama-server; las herramientas, el
presupuesto y el veredicto son los de D. Ve solo la observación anonimizada y responde un
JSON con esquema forzado ({accion, objetivo_hueco, motivo}, limitado a las candidatas),
con temperatura 0 y semilla fija. Cada salida se valida; si no vale, falla o tarda
demasiado, se reintenta una vez y luego decide el planificador de reglas («respaldo»).
Modos: directo; grabar, que guarda cada respuesta por documento; y repetir, que reproduce
una ejecución sin el modelo y falla si falta una respuesta. Los prompts están versionados
en prompts/ y su hash va en cada decisión.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

from src.agentic import planner
from src.agentic.planner import LLM, TERMINAR, Accion, Candidata, Observacion

PROMPTS = Path(__file__).parent / "prompts"
REPO = Path(__file__).resolve().parents[2]
VERSION = "v1"
MOTIVO_MAX = 240
SEMILLA = 42
MODOS = ("directo", "grabar", "repetir")


def _canonico(x) -> str:
    """JSON estable para calcular hashes: claves ordenadas, sin espacios."""
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(texto: str) -> str:
    """Hash SHA-256 de un texto."""
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def esquema(obs: Observacion) -> dict:
    """Esquema JSON de la respuesta para esta observación: solo las candidatas o
    "terminar", y solo los huecos que cubren las candidatas (o null). Con el catálogo
    completo, cualquier hueco de la vuelta."""
    acciones = [c.nombre for c in obs.candidatas] + [TERMINAR]
    if planner.es_catalogo_completo(obs):
        huecos = sorted({h.verificacion for h in obs.huecos})
    else:
        huecos = sorted({v for c in obs.candidatas for v in c.cubre})
    hueco = ({"anyOf": [{"type": "string", "enum": huecos}, {"type": "null"}]} if huecos
             else {"type": "null"})
    return {"type": "object", "additionalProperties": False,
            "required": ["accion", "objetivo_hueco", "motivo"],
            "properties": {"accion": {"type": "string", "enum": acciones},
                           "objetivo_hueco": hueco,
                           "motivo": {"type": "string", "maxLength": MOTIVO_MAX}}}


# Plantilla del esquema, para el hash del prompt (el esquema real cambia con las
# candidatas de cada vuelta, la plantilla no).
_PLANTILLA_ESQUEMA = esquema(Observacion(0, "", "", "", (), (), (), (), 0))


@dataclass(frozen=True)
class Prompt:
    version: str
    sistema: str
    ejemplos: tuple[dict, ...]   # [{"entrada": {...}, "salida": {...}}]

    @property
    def hash(self) -> str:
        return _sha256(_canonico({"sistema": self.sistema, "ejemplos": list(self.ejemplos),
                                  "esquema": _PLANTILLA_ESQUEMA}))


def cargar_prompt(version: str = VERSION) -> Prompt:
    sistema = (PROMPTS / f"planificador_{version}.md").read_text(encoding="utf-8").strip()
    ejemplos = json.loads((PROMPTS / f"ejemplos_{version}.json").read_text(encoding="utf-8"))
    return Prompt(version, sistema, tuple(ejemplos["ejemplos"]))


def entrada_llm(obs: Observacion) -> dict:
    """Lo único que ve el modelo. Sin la iteración: el historial basta."""
    return {
        "veredicto_provisional": obs.veredicto,
        "modo_decision": obs.modo_decision,
        "objetivo": obs.objetivo,
        "huecos": [{"verificacion": h.verificacion, "estado": h.estado, "causa": h.causa,
                    "central": h.central} for h in obs.huecos],
        "caras_bajo_umbral": list(obs.caras_bajo_umbral),
        "candidatas": [_candidata_llm(c) for c in obs.candidatas],
        "historial": [{"iteracion": i.iteracion, "accion": i.accion,
                       "resultados": [{"campo": c, "estado": e, "causa": k}
                                      for c, e, k in i.resultados]} for i in obs.historial],
        "presupuesto": obs.presupuesto,
    }


def _candidata_llm(c: Candidata) -> dict:
    """Una herramienta como la ve el modelo; `utilizable`, solo con el catálogo completo."""
    out = {"nombre": c.nombre, "descripcion": c.descripcion, "cubre": list(c.cubre),
           "coste_ms": c.coste_ms}
    if c.utilizable is not None:
        out["utilizable"] = c.utilizable
    return out


def mensajes(prompt: Prompt, entrada: dict) -> list[dict]:
    """Un único mensaje de sistema al principio; los ejemplos como turnos."""
    out = [{"role": "system", "content": prompt.sistema}]
    for ej in prompt.ejemplos:
        out += [{"role": "user", "content": _canonico(ej["entrada"])},
                {"role": "assistant", "content": _canonico(ej["salida"])}]
    out.append({"role": "user", "content": _canonico(entrada)})
    return out


def interpretar(salida: str, obs: Observacion) -> tuple[Accion | None, str | None]:
    """(acción, None) si la salida es admisible; (None, motivo) si no."""
    try:
        data = json.loads(salida)
    except (TypeError, json.JSONDecodeError):
        return None, "la salida no es JSON"
    if not isinstance(data, dict) or set(data) != {"accion", "objetivo_hueco", "motivo"}:
        return None, "la salida no tiene exactamente accion, objetivo_hueco y motivo"
    if not isinstance(data["accion"], str) or not isinstance(data["motivo"], str):
        return None, "accion y motivo deben ser texto"
    if data["accion"] == TERMINAR and data["objetivo_hueco"] is not None:
        return None, "terminar no lleva hueco"
    accion = Accion(data["accion"], data["objetivo_hueco"], data["motivo"][:MOTIVO_MAX], LLM)
    error = planner.validar(accion, obs)
    return (None, error) if error else (accion, None)


class ErrorLLM(Exception):
    """El modelo no respondió: conexión, tiempo agotado o respuesta sin contenido."""


class ClienteLlamaServer:
    """Cliente mínimo de /v1/chat/completions (llama-server arrancado con --jinja).

    Pide el JSON con esquema (`response_format`), temperatura 0, semilla fija y
    `reasoning_effort: "none"` (en la petición y en los argumentos de la
    plantilla de chat, según lo lea el servidor). Solo devuelve `content`: el
    razonamiento, si lo hubiera, no se guarda ni se reenvía."""

    def __init__(self, url: str = "http://127.0.0.1:8080", modelo: str = "local",
                 timeout_s: float = 30.0, semilla: int = SEMILLA,
                 extra: dict | None = None) -> None:
        self.url = url.rstrip("/")
        self.modelo = modelo
        self.timeout_s = timeout_s
        self.semilla = semilla
        self.extra = extra or {}

    def cuerpo(self, msgs: list[dict], esq: dict) -> dict:
        return {"model": self.modelo, "messages": msgs, "temperature": 0, "seed": self.semilla,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "accion", "strict": True,
                                                    "schema": esq}},
                "reasoning_effort": "none",
                "chat_template_kwargs": {"reasoning_effort": "none"},
                **self.extra}

    def completar(self, msgs: list[dict], esq: dict) -> str:
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions", data=json.dumps(self.cuerpo(msgs, esq)).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.load(r)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ErrorLLM(str(e)) from e
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ErrorLLM(f"respuesta sin contenido: {data!r:.200}") from e


class SinGrabacion(Exception):
    """En modo repetir, no hay respuesta grabada para esa entrada."""


class Grabacion:
    """Las respuestas del modelo, en un JSON por documento. El documento se
    identifica por el hash de sus dos imágenes (no por la ruta, que cambia de una
    máquina a otra) y cada respuesta por el hash de la entrada y el intento."""

    def __init__(self, carpeta: str | Path) -> None:
        self.carpeta = Path(carpeta)
        self.documento: str | None = None
        self.datos: dict = {}

    def empezar_documento(self, front: str, back: str | None) -> None:
        h = hashlib.sha256(Path(front).read_bytes())
        if back:
            h.update(Path(back).read_bytes())
        self.documento = h.hexdigest()[:16]
        path = self._path()
        self.datos = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else
                      {"documento": self.documento,
                       "imagenes": [Path(p).as_posix() for p in (front, back) if p],
                       "decisiones": {}})

    def _path(self) -> Path:
        """Fichero de la grabación del documento en curso."""
        if self.documento is None:
            raise RuntimeError("Grabacion sin documento: falta empezar_documento()")
        return self.carpeta / f"{self.documento}.json"

    def guardar(self, entrada_hash: str, intento: int, registro: dict) -> None:
        self.datos["decisiones"].setdefault(entrada_hash, {})[str(intento)] = registro
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self._path().write_text(json.dumps(self.datos, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")

    def leer(self, entrada_hash: str, intento: int) -> dict:
        try:
            return self.datos["decisiones"][entrada_hash][str(intento)]
        except KeyError:
            raise SinGrabacion(f"documento {self.documento}: sin respuesta grabada para la "
                               f"entrada {entrada_hash[:12]}, intento {intento}") from None


class PlanificadorLLM:
    """Planificador con la firma de planner.siguiente_accion; `reintentos`: consultas extra."""

    def __init__(self, cliente=None, *, modo: str = "directo", grabacion: Grabacion | None = None,
                 reintentos: int = 1, prompt: Prompt | None = None) -> None:
        if modo not in MODOS:
            raise ValueError(f"modo desconocido: {modo} (disponibles: {MODOS})")
        if modo != "directo" and grabacion is None:
            raise ValueError(f"el modo {modo} necesita una Grabacion")
        if modo != "repetir" and cliente is None:
            raise ValueError(f"el modo {modo} necesita un cliente del modelo")
        self.cliente = cliente
        self.modo = modo
        self.grabacion = grabacion
        self.reintentos = reintentos
        self.prompt = prompt or cargar_prompt()

    @property
    def modelo(self) -> str | None:
        return getattr(self.cliente, "modelo", None)

    def empezar_documento(self, front: str, back: str | None) -> None:
        if self.grabacion is not None:
            self.grabacion.empezar_documento(front, back)

    def _consultar(self, msgs: list[dict], esq: dict, entrada: dict, entrada_hash: str,
                   intento: int) -> dict:
        """Una consulta al modelo (o a la grabación, al repetir) con su resultado y su tiempo."""
        if self.modo == "repetir":
            return self.grabacion.leer(entrada_hash, intento)
        t0 = time.perf_counter()
        salida, error = None, None
        try:
            salida = self.cliente.completar(msgs, esq)
        except ErrorLLM as e:
            error = f"el modelo no respondió: {e}"
        except Exception as e:   # una caída del cliente no tumba el documento
            error = f"error del cliente: {type(e).__name__}: {e}"
        registro = {"salida": salida, "error": error,
                    "llm_ms": round((time.perf_counter() - t0) * 1000, 3),
                    "modelo": self.modelo, "prompt_hash": self.prompt.hash}
        if self.modo == "grabar":
            self.grabacion.guardar(entrada_hash, intento, {**registro, "entrada": entrada})
        return registro

    def __call__(self, obs: Observacion) -> Accion:
        entrada = entrada_llm(obs)
        entrada_hash = _sha256(_canonico(entrada))
        esq = esquema(obs)
        msgs = mensajes(self.prompt, entrada)
        intentos = []
        for n in range(1 + self.reintentos):
            r = self._consultar(msgs, esq, entrada, entrada_hash, n)
            if r["error"]:
                accion, error = None, r["error"]
            else:
                accion, error = interpretar(r["salida"], obs)
            intentos.append({"intento": n, "salida": r["salida"], "error": error,
                             "llm_ms": r["llm_ms"]})
            if accion is not None:
                return replace(accion, detalle=self._detalle(entrada_hash, intentos))
        return planner.respaldo(obs, intentos[-1]["error"], self._detalle(entrada_hash, intentos))

    def _detalle(self, entrada_hash: str, intentos: list[dict]) -> dict:
        """La traza de la decisión: prompt, entrada, intentos y tiempo del modelo."""
        return {"prompt_version": self.prompt.version, "prompt_hash": self.prompt.hash,
                "entrada_hash": entrada_hash, "modelo": self.modelo, "modo": self.modo,
                "intentos": intentos,
                "salidas_invalidas": sum(i["error"] is not None for i in intentos),
                "llm_ms": round(sum(i["llm_ms"] for i in intentos), 3)}

    def descripcion(self) -> dict:
        """Para la cabecera de una evaluación."""
        return {"prompt_version": self.prompt.version, "prompt_hash": self.prompt.hash,
                "modelo": self.modelo, "modo": self.modo, "reintentos": self.reintentos,
                "url": getattr(self.cliente, "url", None),
                "grabacion": _ruta_relativa(self.grabacion.carpeta) if self.grabacion else None}


def _ruta_relativa(carpeta: Path) -> str:
    """La carpeta relativa al repositorio, para no guardar rutas de la máquina en la cabecera."""
    try:
        return carpeta.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return carpeta.name


def desde_entorno() -> PlanificadorLLM:
    """El planificador de la configuración E según variables de entorno:
    DVA_LLM_URL (http://127.0.0.1:8080), DVA_LLM_MODELO (local),
    DVA_LLM_TIMEOUT_S (30), DVA_LLM_MODO (directo | grabar | repetir),
    DVA_LLM_GRABACION (carpeta de la grabación, obligatoria al grabar o repetir) y
    DVA_LLM_PROMPT (versión del prompt, v1)."""
    modo = os.environ.get("DVA_LLM_MODO", "directo")
    carpeta = os.environ.get("DVA_LLM_GRABACION")
    cliente = None if modo == "repetir" else ClienteLlamaServer(
        url=os.environ.get("DVA_LLM_URL", "http://127.0.0.1:8080"),
        modelo=os.environ.get("DVA_LLM_MODELO", "local"),
        timeout_s=float(os.environ.get("DVA_LLM_TIMEOUT_S", "30")))
    return PlanificadorLLM(cliente, modo=modo,
                           grabacion=Grabacion(carpeta) if carpeta else None,
                           prompt=cargar_prompt(os.environ.get("DVA_LLM_PROMPT", VERSION)))
