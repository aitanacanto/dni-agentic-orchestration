# Resultados

Una carpeta por conjunto y, dentro, una por sistema:

- `27/<sistema>/`: los 27 documentos adversariales
  (`scripts/system_evaluation/evaluate_adversarial_cases.py`), con `adversarial_summary.csv`
  y `adversarial_results.json`.
- `54/<sistema>/`: los 54 degradados de `data/degraded/manifest.json`
  (`scripts/system_evaluation/evaluate_degraded_set.py`), con `degraded_results.csv` y
  `degraded_results.json`.
- `midv/`: el informe agregado del sistema A sobre los 100 pares de MIDV-2020
  (`scripts/component_evaluation/run_midv_batch.py`). El CSV y el JSON no se versionan,
  porque llevan lo anotado de cada documento y MIDV-2020 no se redistribuye.
- `componentes/`: las pruebas de piezas sueltas del sistema A, ejecutadas en d49607b.
  - `robustness_sweep.csv` (`scripts/data_generation/robustness_sweep.py`): el espécimen
    con desenfoque, JPEG y bajo contraste a varias intensidades.
  - `ocr_benchmark.json` (`scripts/component_evaluation/benchmark_ocrs.py`): PaddleOCR,
    docTR y Tesseract sobre el espécimen.
  - `version_detection.csv` y `version_detection_meta.json`
    (`scripts/component_evaluation/evaluate_version_detector.py`): el detector de generación
    sobre 129 anversos. El CSV solo tiene las 29 filas que no son de MIDV-2020, por lo dicho
    arriba; el total de 129 aciertos está en el meta.
- `grabaciones/E_27/` y `grabaciones/E_54/`: las respuestas del LLM que E lee en modo
  `repetir`. No son resultados, sino la entrada de E; un JSON por documento, identificado
  por el hash de sus imágenes.

Los sistemas son A, A_grafo, B, C, B4, D_min, D y E. La cabecera `meta` de cada JSON guarda
el commit y la fecha de la ejecución.

## Entorno

Todo se ejecutó en el portátil (i7-1255U, 15,7 GB, sin GPU) con Python 3.12, PaddleOCR
3.5.0, Pillow 13.0.0 y OpenCV 5.0.0 (el `opencv-python-headless` de `requirements.txt`, que
es el que carga `cv2`). Este es el entorno de referencia del repo.

Las de A son anteriores al resto: `27/A` en 6f385f2 y `54/A` en 8fb1e16. Las demás marcan
545638d porque se lanzaron con el bloque agentic todavía sin commitear; el código es el de
39d12bc, que no cambia nada de lo que se ejecutó.

E se repitió con la grabación y el prompt v2:

```
DVA_LLM_MODO=repetir DVA_LLM_GRABACION=results/grabaciones/E_54 DVA_LLM_PROMPT=v2 \
python scripts/system_evaluation/evaluate_degraded_set.py --system E --out-dir results/54/E
```

Cómo se lanzan las demás está en el [README principal](../README.md#reproducir-los-resultados).

