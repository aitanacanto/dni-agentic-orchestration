"""Servidor web de la validación del DNI (FastAPI).

Ejecuta el grafo del sistema elegido (A, B, C, D o E) con TracedGraphRunner y la web
pregunta por el progreso cada poco. E solo se acepta si el modelo local responde
(traced_graph.estado_llm). PaddleOCR se carga en segundo plano al arrancar, para que la
primera validación no espere al modelo.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

# Para importar src.* al ejecutar `python web/server.py`
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from src.decision.decision_model import DecisionModel
from src.explanation import explain
from src.mrz.td1_parser import mrz_full_year
from src.pipeline.document_pipeline import DocumentPipeline
from src.schemas import MRZTD1, Decision, DocumentEvidence, ValidationResult
from web.annotators import annotate_image_with_words
from web.card_crop import detect_card, encode_jpeg, load_image, warp_card
from web.traced_graph import (
    EXPECTED_NODES,
    LLM_NOTE,
    SYSTEM_MODES,
    TracedGraphRunner,
    estado_llm,
    graph_topology,
    ocr_stats,
)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Carga PaddleOCR en segundo plano nada más arrancar el servidor."""
    threading.Thread(target=_get_pipeline, args=("paddleocr",), daemon=True).start()
    yield


app = FastAPI(title="Validación documental del DNI", version="1.0.0", lifespan=_lifespan)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Dos hilos para el pipeline (el OCR satura la CPU) y otros dos para anotar las imágenes,
# para que una anotación no retrase el siguiente documento.
executor = ThreadPoolExecutor(max_workers=2)
annotation_executor = ThreadPoolExecutor(max_workers=2)

tasks: dict[str, dict[str, Any]] = {}

_pipeline_cache: dict[str, DocumentPipeline] = {}
_pipeline_lock = threading.Lock()  # la precarga y una petición no crean dos a la vez
VALID_ENGINES = {"paddleocr", "doctr", "tesseract"}


def _get_pipeline(engine: str) -> DocumentPipeline:
    """Un pipeline por motor OCR, creado la primera vez que se pide."""
    with _pipeline_lock:
        if engine not in _pipeline_cache:
            _pipeline_cache[engine] = DocumentPipeline(ocr_engine=engine)
        return _pipeline_cache[engine]



# --- Informe para app.js ---

_DECISION_MAP = {
    Decision.VALIDO:          "VÁLIDO",
    Decision.INVALIDO:        "INVÁLIDO",
    Decision.REVISION_MANUAL: "REVISIÓN MANUAL",
}


def _value(fe: Any) -> str:
    """Valor de un FieldEvidence, o cadena vacía."""
    return (fe.value or "") if fe is not None else ""


def _mrz_date_to_iso(aammdd: str, is_expiry: bool = False) -> str:
    """Fecha AAMMDD de la MRZ en YYYY-MM-DD, con la misma regla de siglo que src/."""
    if not aammdd or len(aammdd) != 6:
        return ""
    yy, mm, dd = int(aammdd[0:2]), aammdd[2:4], aammdd[4:6]
    return f"{mrz_full_year(yy, is_expiry)}-{mm}-{dd}"


def _mrz_name(raw: str) -> str:
    """Nombre de la MRZ sin los «<» de relleno."""
    return raw.replace("<", " ").strip() if raw else ""


def _build_report(result: dict) -> dict:
    """El informe que pinta renderResult() en app.js, a partir de la salida del grafo."""
    vr: ValidationResult = result["validation_result"]
    evidence: DocumentEvidence = vr.evidence
    mrz: MRZTD1 | None = evidence.mrz

    verificaciones = [
        {
            "nombre":            v.name,
            "valido":            v.passed,
            "peso":              int(round(v.weight * 100)),
            "mensaje":           v.message,
            "es_regla_dura":     v.is_hard_rule,
            "limita_a_revision": v.caps_at_review,
        }
        for v in vr.verifications
    ]

    datos_anverso = {
        "numero_dni":       _value(evidence.document_number),
        "nombre":           _value(evidence.given_names),
        "apellido1":        _value(evidence.surname_1),
        "apellido2":        _value(evidence.surname_2),
        "fecha_nacimiento": _value(evidence.birth_date),
        "fecha_emision":    _value(evidence.issue_date),
        "fecha_validez":    _value(evidence.expiry_date),
        "sexo":             _value(evidence.sex),
        "nacionalidad":     _value(evidence.nationality),
        "numero_soporte":   result.get("merged_fields", {}).get("support_number") or "",
    }

    datos_reverso = {
        "tipo_documento":       mrz.document_type if mrz else "",
        "pais_emisor":          mrz.issuing_country if mrz else "",
        "numero_soporte":       mrz.document_number if mrz else "",
        # Sin el relleno «<»: solo es presentación.
        "numero_dni_mrz":       (DecisionModel.mrz_nif(mrz) or "").rstrip("<"),
        "apellidos_mrz":        _mrz_name(mrz.surname) if mrz else "",
        "nombre_mrz":           _mrz_name(mrz.given_names) if mrz else "",
        "sexo_mrz":             mrz.sex.value if mrz else "",
        "nacionalidad_mrz":     mrz.nationality if mrz else "",
        "fecha_nacimiento_mrz": _mrz_date_to_iso(mrz.birth_date) if mrz else "",
        "fecha_caducidad_mrz":  _mrz_date_to_iso(mrz.expiry_date, is_expiry=True) if mrz else "",
        "score_mrz":            str(mrz.valid_score) if mrz else "",
        "fuente_linea1":        mrz.line1_source if mrz else "",
    }

    reasons = [
        {"code": r.code, "field": r.field or "", "severity": r.severity, "message": r.message}
        for r in vr.reasons
    ]

    mrz_anatomy = {
        "raw_lines":           mrz.raw_lines,
        "valid_check_digits":  mrz.valid_check_digits,
        "check_digits_detail": mrz.check_digits_detail,
        "valid_score":         mrz.valid_score,
        "line1_source":        mrz.line1_source,
    } if mrz else None

    # La versión del documento es informativa: no entra en el veredicto.
    version_info = result.get("document_version") or {}

    # Si la plantilla fallara, el informe sale igual con la explicación corta.
    try:
        explicacion_detallada = explain(result)
    except Exception:
        traceback.print_exc()
        explicacion_detallada = None

    # En D y E, las decisiones y avisos del agente también van al JSON del informe.
    agente = ({"perfil": result.get("agent_profile"), "decisiones": result["agent_log"],
               "avisos": result.get("avisos") or []} if "agent_log" in result else None)

    return {
        "agente":                agente,
        "veredicto":             _DECISION_MAP[vr.decision],
        "score_documental":      int(round(vr.score_documental * 100)),
        "decision_mode":         vr.decision_mode,
        "explicacion":           vr.explanation,
        "explicacion_detallada": explicacion_detallada,
        "verificaciones":        verificaciones,
        "datos":                 {"anverso": datos_anverso, "reverso": datos_reverso},
        "model_versions":        vr.model_versions,
        "reasons":               reasons,
        "mrz_anatomy":           mrz_anatomy,
        "version_detectada":     version_info.get("version", "unknown"),
        "version_confidence":    version_info.get("confidence", 0.0),
        "version_evidence":      version_info.get("evidence", {}),
        "version_method":        version_info.get("method", "none"),
    }


# --- Imágenes anotadas y limpieza ---

def _annotate_async(task_id: str, cara: str, image_path: str, words: list,
                    output_path: str) -> None:
    """Anota una cara en segundo plano y deja su estado en la tarea."""
    task = tasks.get(task_id)
    if task is None:
        return
    ann = task["annotations"][cara]
    ann["status"] = "processing"
    try:
        annotate_image_with_words(image_path, words, output_path)
        ann["path"] = output_path
        ann["status"] = "ready"
    except OSError as e:
        ann["error"] = f"tmp_dir limpiado antes de terminar: {e}"
        ann["status"] = "failed"
    except Exception as e:
        ann["error"] = str(e)
        ann["status"] = "failed"


def _schedule_cleanup(task_id: str, delay_sec: int = 600) -> None:
    """Borra la carpeta temporal de la tarea a los 10 minutos, con las anotaciones ya hechas."""
    def _do_cleanup() -> None:
        """Borra la carpeta si sigue ahí."""
        tmp_dir = tasks.get(task_id, {}).get("tmp_dir", "")
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    t = threading.Timer(delay_sec, _do_cleanup)
    t.daemon = True
    t.start()


# --- Hilo del pipeline ---

def run_verification_sync(task_id: str, anverso_path: str, reverso_path: str,
                          ocr_engine: str, sistema: str) -> None:
    """Ejecuta el grafo del sistema y deja el informe en la tarea.

    Cada nodo avisa al empezar (current_node, para resaltarlo en el grafo) y al terminar
    (un evento). Las imágenes anotadas se generan después de marcar la tarea como hecha.
    """
    try:
        # Si el modelo aún se está cargando, la web lo dice en vez de quedarse parada.
        if ocr_engine not in _pipeline_cache:
            tasks[task_id]["phase"] = "cargando_modelo"
        pipeline = _get_pipeline(ocr_engine)
        tasks[task_id]["phase"] = "ejecutando"
        runner = TracedGraphRunner(
            pipeline,
            sistema,
            on_event=lambda ev: tasks[task_id]["events"].append(ev),
            on_node_start=lambda node: tasks[task_id].update(current_node=node),
        )
        result = runner.run(anverso_path, reverso_path)
        task = tasks[task_id]
        task["current_node"] = None

        front_words = result["front"].get("words", [])
        back_words = result["back"].get("words", [])
        has_back = bool(result["back"]["image_path"])

        informe = _build_report(result)
        informe["annotated_status_url"] = f"/api/anotada/{task_id}/status"
        informe["ocr_stats"] = {
            "anverso": ocr_stats(front_words),
            "reverso": ocr_stats(back_words) if has_back else None,
        }
        task["result"] = informe
        task["status"] = "done"

        annotated_dir = Path(task["tmp_dir"]) / "annotated"
        annotated_dir.mkdir(parents=True, exist_ok=True)
        annotation_executor.submit(_annotate_async, task_id, "anverso", anverso_path,
                                   front_words, str(annotated_dir / "anverso_annotated.jpg"))
        if has_back:
            annotation_executor.submit(_annotate_async, task_id, "reverso", reverso_path,
                                       back_words, str(annotated_dir / "reverso_annotated.jpg"))
        else:
            task["annotations"]["reverso"]["status"] = "not_applicable"

        _schedule_cleanup(task_id)

    except Exception as exc:
        task = tasks.get(task_id)
        if task:
            task["error"] = f"{exc}\n\n{traceback.format_exc()}"
            task["status"] = "error"
        # Con error, la carpeta temporal se borra en el momento.
        tmp_dir = tasks.get(task_id, {}).get("tmp_dir", "")
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


# --- Endpoints ---

def _get_task(task_id: str) -> dict:
    """La tarea, o 404 si no existe."""
    task = tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Tarea no encontrada")
    return task


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.get("/api/sistemas")
async def sistemas() -> dict:
    """Configuraciones de la web y si se pueden ejecutar ahora (E necesita el modelo local)."""
    llm = estado_llm()
    return {s: (llm if s == "E" else {"disponible": True, "nota": None, "motivo": None})
            for s in SYSTEM_MODES}


@app.get("/api/grafo/{sistema}")
async def grafo(sistema: str) -> dict:
    """Nodos y flechas del grafo que ejecuta ese sistema, para dibujarlo en la web."""
    if sistema not in SYSTEM_MODES:
        raise HTTPException(status_code=404, detail=f"Sistema no válido: '{sistema}'")
    return graph_topology(sistema)


def _read_photo(data: bytes):
    """La foto subida, o 400 si no es una imagen que se pueda abrir."""
    try:
        return load_image(data)
    except Exception as exc:
        raise HTTPException(status_code=400,
                            detail="No se ha podido abrir la imagen (prueba con JPG o PNG)") from exc


@app.post("/api/tarjeta/esquinas")
async def tarjeta_esquinas(imagen: UploadFile = File(...)) -> dict:
    """Dónde está el DNI en una foto: cuatro esquinas en fracciones de la imagen."""
    image = _read_photo(await imagen.read())
    corners = await asyncio.to_thread(detect_card, image)
    h, w = image.shape[:2]
    return {"detectada": corners is not None,
            "esquinas": None if corners is None else corners.round(4).tolist(),
            "ancho": w, "alto": h}


@app.post("/api/tarjeta/recorte")
async def tarjeta_recorte(imagen: UploadFile = File(...), esquinas: str = Form(...)) -> Response:
    """La tarjeta enderezada a partir de sus cuatro esquinas, en JPEG."""
    try:
        corners = json.loads(esquinas)
        valid = (len(corners) == 4
                 and all(len(c) == 2 and all(0 <= float(v) <= 1 for v in c) for c in corners))
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise HTTPException(status_code=400,
                            detail="Las esquinas son cuatro pares [x, y] entre 0 y 1")
    image = _read_photo(await imagen.read())
    card = await asyncio.to_thread(warp_card, image, corners)
    return Response(content=encode_jpeg(card), media_type="image/jpeg")


@app.post("/api/verificar")
async def verificar(
    anverso:    UploadFile = File(...),
    reverso:    UploadFile = File(...),
    ocr_engine: str        = Form(default="paddleocr"),
    sistema:    str        = Form(default="A"),
) -> dict:
    if ocr_engine not in VALID_ENGINES:
        raise HTTPException(
            status_code=400,
            detail=f"Motor OCR no válido: '{ocr_engine}'. Opciones: {sorted(VALID_ENGINES)}",
        )
    if sistema not in SYSTEM_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Sistema no válido: '{sistema}'. Opciones: {sorted(SYSTEM_MODES)}",
        )
    if sistema == "E":
        llm = estado_llm()
        if not llm["disponible"]:
            raise HTTPException(
                status_code=503,
                detail=(f"La configuración E {LLM_NOTE}: {llm['motivo']}. Arranca "
                        f"llama-server con --jinja y define DVA_LLM_URL."),
            )

    task_id = str(uuid.uuid4())
    tmp_dir = Path(tempfile.gettempdir()) / "dni_agentic_orchestration" / task_id
    tmp_dir.mkdir(parents=True, exist_ok=True)

    anv_path = tmp_dir / f"anverso{Path(anverso.filename or 'anverso.jpg').suffix or '.jpg'}"
    rev_path = tmp_dir / f"reverso{Path(reverso.filename or 'reverso.jpg').suffix or '.jpg'}"
    anv_path.write_bytes(await anverso.read())
    rev_path.write_bytes(await reverso.read())

    tasks[task_id] = {
        "status":       "processing",
        "result":       None,
        "error":        None,
        "events":       [],
        "sistema":      sistema,
        "current_node": None,
        "phase":        "en_cola",
        "tmp_dir":      str(tmp_dir),
        "annotations": {
            "anverso": {"status": "pending", "path": None, "error": None},
            "reverso": {"status": "pending", "path": None, "error": None},
        },
        "created": datetime.now().isoformat(),
    }

    asyncio.get_running_loop().run_in_executor(
        executor, run_verification_sync,
        task_id, str(anv_path), str(rev_path), ocr_engine, sistema,
    )
    return {"task_id": task_id}


@app.get("/api/progreso/{task_id}")
async def progreso(task_id: str) -> dict:
    """Eventos y nodo en curso; app.js saca el % de len(events) / n_events_total."""
    task = _get_task(task_id)
    return {
        "task_id":        task_id,
        "status":         task["status"],
        "sistema":        task["sistema"],
        "current_node":   task.get("current_node"),
        "phase":          task.get("phase"),
        "events":         task.get("events", []),
        "n_events_total": EXPECTED_NODES[task["sistema"]],
        "error":          task.get("error"),
    }


@app.get("/api/resultado/{task_id}")
async def resultado(task_id: str) -> dict:
    task = _get_task(task_id)
    if task["status"] == "error":
        return {"status": "error", "error": task["error"]}
    if task["status"] == "done":
        return {"status": "done", "result": task["result"]}
    return {"status": "processing"}


@app.get("/api/informe/{task_id}/json")
async def descargar_json(task_id: str) -> dict:
    task = _get_task(task_id)
    if not task.get("result"):
        raise HTTPException(status_code=400, detail="Resultado no disponible aún")
    return task["result"]


@app.get("/api/anotada/{task_id}/status")
async def anotaciones_status(task_id: str) -> dict:
    """Estado de las dos imágenes anotadas; app.js lo consulta cada segundo."""
    ann = _get_task(task_id).get("annotations", {})

    def _entry(cara: str) -> dict:
        """Estado y URL de una cara."""
        status = ann.get(cara, {}).get("status", "pending")
        return {
            "status": status,
            "url":    f"/api/anotada/{task_id}/{cara}" if status == "ready" else None,
            "error":  ann.get(cara, {}).get("error"),
        }
    return {"anverso": _entry("anverso"), "reverso": _entry("reverso")}


@app.get("/api/anotada/{task_id}/{cara}")
async def imagen_anotada(task_id: str, cara: str) -> FileResponse:
    """La imagen con las cajas del OCR: 404 si aún no está lista, 410 si ya se borró."""
    if cara not in {"anverso", "reverso"}:
        raise HTTPException(status_code=400, detail="cara debe ser 'anverso' o 'reverso'")
    ann = _get_task(task_id).get("annotations", {}).get(cara, {})
    status = ann.get("status", "pending")
    if status != "ready":
        raise HTTPException(
            status_code=404,
            detail=f"Imagen anotada '{cara}' no disponible (estado: {status})",
        )
    path = ann.get("path")
    if not path or not os.path.isfile(path):
        raise HTTPException(
            status_code=410,
            detail="Imagen anotada expirada, vuelve a procesar el documento",
        )
    return FileResponse(path, media_type="image/jpeg")


if __name__ == "__main__":
    # PORT la pone el entorno cuando asigna un puerto libre; si no, 8000.
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
