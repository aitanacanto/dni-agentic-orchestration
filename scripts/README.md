# Scripts

Todos se lanzan desde la raíz del repositorio. Aquí va qué hace cada uno y su comando
básico; las opciones y los detalles están en la docstring de cada script (y en `--help`).

Los que evalúan escriben en la carpeta que se les da con `--out-dir`, para no pisar nada.
En `results/` solo están versionados los resultados de los sistemas en los dos conjuntos
(`system_evaluation/`); lo que sacan los demás scripts no se versiona.

## system_evaluation: los sistemas completos

| Script | Qué hace |
|---|---|
| `evaluate_adversarial_cases.py` | Ejecuta un sistema sobre los 27 documentos adversariales y compara cada veredicto y diagnóstico con su ground truth. |
| `evaluate_degraded_set.py` | Ejecuta un sistema sobre los 54 degradados y calcula las métricas del experimento: falsos inválidos, manipulaciones que se escapan, verificaciones sin comprobar, trabajo inútil, tiempos… |
| `decision_code.py` | No se lanza: lo usan los demás para anotar en su cabecera si el código del veredicto difiere de la etiqueta `baseline-A`. |

```bash
python scripts/system_evaluation/evaluate_adversarial_cases.py --system C --out-dir <carpeta>
python scripts/system_evaluation/evaluate_degraded_set.py --system C --out-dir <carpeta>
```

Los sistemas son A, A_grafo, B, C, B4, D_min, D y E. Para E hacen falta las variables
`DVA_LLM_*` del [README principal](../README.md#reproducir-los-resultados).

## data_generation: los datos de `data/`

| Script | Qué hace |
|---|---|
| `generate_degraded_set.py` | Regenera las imágenes de los 54 degradados, que no se versionan, y comprueba que coinciden con el manifiesto. Con `--manifest` reescribe también el manifiesto. |
| `generate_control_cases.py` | Vuelve a generar los controles auténticos (casos 21 a 24) a partir del espécimen. |
| `robustness_sweep.py` | Barrido de desenfoque, compresión y contraste sobre el espécimen con el sistema A. Tiene además las funciones de degradación que usan los otros dos scripts. |
| `mrz_generator/template.py` | Borra la MRZ del reverso de un espécimen y deja la plantilla limpia. |
| `mrz_generator/renderer.py` | Calibra con el OCR dónde va la MRZ en ese reverso y dibuja una MRZ nueva, carácter a carácter, con la fuente OCR-B. |
| `mrz_generator/mrz_builder.py` | Construye las tres líneas de la MRZ con sus dígitos de control y, si se pide, con uno corrompido. |
| `mrz_generator/generate_cases.py` | Vuelve a dibujar los reversos de los casos 04 a 08, los de la MRZ manipulada. |
| `mrz_generator/parse_midv_annotations.py` | Lee las anotaciones de MIDV-2020. |
| `mrz_generator/generate_midv_backs.py` | Genera un reverso con una MRZ coherente para cada uno de los 100 anversos de MIDV-2020, sobre el reverso del espécimen del DNI 2.0. |

La plantilla y la calibración de cada modelo de reverso ya están en `data/templates/`, así
que normalmente basta con:

```bash
python scripts/data_generation/generate_degraded_set.py
python scripts/data_generation/mrz_generator/generate_midv_backs.py   # solo con MIDV-2020
```

### Los reversos de MIDV-2020

MIDV-2020 solo tiene el anverso de cada DNI, y el sistema necesita también el reverso. Para
cada uno de los 100 documentos, `generate_midv_backs.py`:

1. lee de las anotaciones el número de soporte, el NIF, las fechas, el sexo, la
   nacionalidad, los apellidos y el nombre (`parse_midv_annotations.py`). Ojo con los
   nombres de MIDV: `id_number` es el soporte y `number` es el NIF;
2. construye las tres líneas de la MRZ con esos datos y sus dígitos de control
   (`mrz_builder.py`);
3. las dibuja con la fuente OCR-B sobre el reverso del espécimen del DNI 2.0 sin su MRZ
   (`data/templates/back_template_clean_20.png`), en la posición calibrada
   (`mrz_calibration_20.json`), y desenfoca un poco la zona para que no quede más nítida
   que el resto (`renderer.py`).

El resto del reverso es el del espécimen; solo cambia la MRZ. Cada reverso queda en
`data/synthetic/MIDV2020/esp_id_backs/<NN>/back.jpg`, con un `ground_truth.json` con los
datos y las líneas de la MRZ. Como salen de MIDV-2020, tampoco se versionan.

Los que reescriben imágenes versionadas (`generate_control_cases.py`, `generate_cases.py`,
`template.py`) tienen que dar los mismos bytes: después, `git status` no debería mostrar
cambios. `template.py` usa la calibración guardada y solo la rehace con el OCR si no la
encuentra; `renderer.py`, lanzado como script, la rehace siempre. Los dos eligen el modelo
de reverso con `--version 4.0` o `--version 2.0`.

## component_evaluation: cada componente por separado

| Script | Qué mide |
|---|---|
| `evaluate_image_quality.py` | Calibra los umbrales del filtro de calidad con el espécimen degradado y los comprueba con una muestra de MIDV-2020. Tiene dos fases: `run` (larga, de 1 a 2 horas) y `calibrate`. |
| `evaluate_reread.py` | La relectura dirigida de nombre, apellidos y sexo en los degradados: cuántos campos recupera, si los lee bien y qué pasa con los que ya estaban leídos. |
| `probe_front_redundancies.py` | La relectura de la validez y del NIF principal del anverso en los 81 documentos. El coste medio por relectura es el que declaran las herramientas del agente. |
| `evaluate_version_detector.py` | El detector de versión del DNI (2.0, 3.0 o 4.0) sobre 129 anversos. La primera vez pasa el OCR por todos y lo guarda en `experiments/`. |
| `run_midv_batch.py` | El sistema A sobre los 100 pares de MIDV-2020, comparando campo a campo con lo anotado. El CSV y el JSON llevan lo anotado de cada documento y no se versionan. |
| `benchmark_ocrs.py` | PaddleOCR, docTR y Tesseract sobre el espécimen: palabras, confianza, tiempos, veredicto y de dónde sale la línea 1 de la MRZ. |
| `generate_explanations.py` | El texto de la plantilla de explicación para cada documento de un conjunto, con las comprobaciones de que cada frase tiene respaldo y de que no falta ninguna. |

```bash
python scripts/component_evaluation/evaluate_reread.py --out-dir <carpeta>
python scripts/component_evaluation/benchmark_ocrs.py --engines paddleocr,doctr,tesseract --output <carpeta>/ocr_benchmark.json
```

## agent: el agente de D y E

| Script | Qué hace |
|---|---|
| `analizar_agente.py` | Saca por consola las cifras de C, D_min, D, B4 y E en los dos conjuntos, a partir de `results/`: veredictos, métricas, diferencias entre sistemas y objetivos del agente. |
| `compare_degraded_runs.py` | Compara dos ejecuciones de los 54 documento a documento. Sin opciones, tienen que ser idénticas salvo los tiempos; con `--verdicts-and-states`, solo el resultado. |
| `compare_agent_runs.py` | Compara las decisiones de dos ejecuciones del agente mientras vieron la misma observación. |
| `extract_llm_examples.py` | Saca ejemplos para el prompt de E de decisiones reales de D, en una versión nueva del prompt. |
| `benchmark_llm_planner.py` | Mide un modelo servido por llama-server como planificador: tiempo, salidas válidas y coincidencia con D. |

```bash
python scripts/agent/analizar_agente.py
python scripts/agent/compare_degraded_runs.py results/54/C results/54/D_min --verdicts-and-states
python scripts/agent/compare_agent_runs.py results/54/D results/54/E
```
