# Herramientas frente a decisión en la orquestación agéntica: el DNI español como caso de estudio

Trabajo de Fin de Grado de Aitana Cantó Rico, del Grado en Ingeniería Informática de la
Escuela Politécnica Superior de la Universidad de Alicante, hecho en colaboración con
Facephi. Lo tutorizan José García Rodríguez, del Departamento de Tecnología Informática y
Computación de la Universidad de Alicante, y Ángela Sánchez Pérez, de Facephi.

El sistema valida un DNI español a partir de dos fotos, anverso y reverso. Lee los campos por OCR, comprueba la zona MRZ con los dígitos de
control de ICAO 9303, contrasta los datos en 11 verificaciones y da uno de tres
veredictos: **válido**, **inválido** o **revisión manual**.

Sobre ese sistema base, determinista, se prueban varias formas de orquestar dos
herramientas que pueden ayudar cuando la foto es mala (un filtro de calidad de imagen y la
relectura dirigida de un campo) y se compara qué aporta cada una. En todos los sistemas el
veredicto lo decide el mismo modelo de decisión; lo que cambia es quién decide qué
herramienta usar y cuándo.

> Es un prototipo académico. No es una solución oficial de autenticación del DNI: no lee
> el chip, no hace biometría facial y no cumple ningún estándar de identificación legal.

## Los sistemas

| Sistema | Qué hace |
|---|---|
| A | El sistema base (`DocumentPipeline`), sin grafo ni herramientas. |
| A_grafo | El mismo sistema dentro del grafo de LangGraph, sin herramientas. Es un control: tiene que dar lo mismo que A. |
| B | El filtro de calidad y la relectura, siempre. |
| C | Una política fija decide cuándo usar cada herramienta. |
| B4 | B y, además, las relecturas de las redundancias del anverso (la validez y el NIF principal), siempre. |
| D_min | El bucle del agente con la regla de C. Es otro control: tiene que dar lo mismo que C. |
| D | El bucle del agente con un planificador de reglas que elige la siguiente herramienta de un catálogo. |
| E | El mismo bucle, pero la herramienta la elige un modelo de lenguaje local. El modelo solo ve códigos, estados y causas, nunca datos personales, y nunca decide el veredicto. |

Los modos del grafo de cada sistema están en `GRAPH_SYSTEMS`, en `src/agentic/graph.py`.

## El repositorio

| Carpeta | Contenido |
|---|---|
| `src/` | El sistema. `ocr/`, `normalization/` y `extraction/` leen los campos; `mrz/` analiza la MRZ; `validation/` hace las comparaciones; `decision/` es el modelo de decisión; `pipeline/` es el sistema base; `contract/` y `explanation/` son la trazabilidad (el resultado de cada paso y el texto que explica el veredicto); `quality/` y `reread/` son las dos herramientas; `agentic/` es el grafo, la política de C y el agente de D y E. |
| `web/` | Una interfaz web para probar los sistemas A a E con un documento. |
| `scripts/` | Regeneración de los datos y evaluaciones. Ver [scripts/README.md](scripts/README.md). |
| `results/` | Los resultados versionados de los 8 sistemas en los dos conjuntos. Ver [results/README.md](results/README.md). |
| `data/` | Los especímenes, los casos adversariales, el manifiesto del conjunto degradado y las plantillas del generador de MRZ. |
| `tests/` | Tests unitarios (sin OCR) y de integración (con PaddleOCR e imágenes reales). |
| `assets/` | La fuente OCR-B con la que se dibujan las MRZ sintéticas. |
| `main.py` | Valida un documento con el sistema A desde la línea de comandos. |

## Instalación

Con Python 3.12:

```bash
pip install -r requirements.txt
pip install --force-reinstall --no-deps opencv-python-headless==5.0.0.93
```

La segunda línea hace falta porque paddlex y docTR instalan cada uno su OpenCV y los tres
paquetes dan el mismo módulo `cv2`: los resultados se obtuvieron con el headless 5.0, que
tiene que ser el último instalado. Las versiones de `requirements.txt` son las exactas del
entorno de referencia (un portátil con Windows 11, i7-1255U y 15,7 GB, sin GPU).

Aparte de los paquetes de Python:

- **Tesseract**, solo para usar ese motor OCR: el programa, con el idioma español.
- **llama-server** (de llama.cpp), solo para ejecutar E en directo; para repetir los
  resultados de E no hace falta (ver más abajo).

## Uso rápido

Validar el espécimen del DNI 4.0 con el sistema A:

```bash
python main.py
python main.py --front <anverso> --back <reverso> --ocr paddleocr --output resultado.json
```

Imprime los campos leídos, la validación cruzada, el resultado completo y la explicación
del veredicto. Sale con 0 si el veredicto es válido y con 1 si no.

La web:

```bash
python web/server.py
```

Se abre en `http://localhost:8000` (o en el puerto de la variable `PORT`). Se suben las dos
caras, se elige el sistema (A, B, C, D o E) y se ve el avance paso a paso, las
verificaciones, la MRZ, las cajas del OCR sobre las imágenes y la explicación. E solo se
ofrece si hay un llama-server configurado en `DVA_LLM_URL` que responda.

Desde Python, cualquier sistema del grafo:

```python
from src.agentic.graph import GraphRunner
from src.pipeline.document_pipeline import DocumentPipeline

resultado = GraphRunner.for_system("C", DocumentPipeline()).run(anverso, reverso)
```

## Casos adversariales

Los sistemas se evalúan con dos conjuntos hechos a partir del espécimen del DNI 4.0. El
sistema A se prueba, además, con otro modelo de DNI.

**Los 27 adversariales** (`data/synthetic/`). Son 24 casos; tres de ellos (18, 19 y 20)
tienen dos variantes del anverso, y por eso salen 27 documentos. Cada uno cambia algo del
espécimen, y su `ground_truth.json` dice qué se cambió y qué veredicto se espera:

- 1 a 3: el NIF del anverso, con la letra, un dígito o el formato mal.
- 4 a 8: un dígito de control de la MRZ corrompido, o la línea 2 recortada. Los reversos
  salen del generador de MRZ, y lo esperado es revisión manual, porque un solo carácter
  mal leído no basta para rechazar un documento.
- 9 a 15 y 17: datos que no cuadran. La validez es anterior a la emisión, el nacimiento
  está en el futuro, o el nacimiento, el NIF, el nombre, los apellidos, el soporte o el
  sexo no coinciden entre el anverso y el reverso.
- 16: una falsificación coherente, con los datos cambiados a la vez en las dos caras. Sale
  válido por diseño, porque es el límite de lo que ve un sistema que solo compara los
  datos impresos.
- 18 a 20: las dos apariciones del NIF, de la validez o del soporte en el anverso no
  coinciden entre sí.
- 21 a 24: controles auténticos, sin ningún dato cambiado: el espécimen tal cual, en JPEG
  de calidad 50, desenfocado y con poco contraste. Tienen que salir válidos o, como mucho,
  en revisión manual.

Los anversos manipulados se editaron con Nano Banana, un modelo de generación de imágenes.

**Los 54 degradados** (`data/degraded/`). Sirven para ver si las herramientas ayudan
cuando la lectura falla. Se toman diez casos de los 27 (el control 21 y nueve manipulados)
y se degradan las dos caras en cinco niveles: el original, desenfoque σ=2 y σ=3, JPEG de
calidad 20 y contraste al 20 %. Son los niveles en los que el sistema A empieza a fallar
con el espécimen. A esos 50 se suman cuatro sin degradar: los controles 22, 23 y 24, que ya
vienen degradados, y el caso 16. Un auténtico no debe salir nunca inválido ni un
manipulado válido; si la degradación impide comprobarlo, la revisión manual se acepta.

**MIDV-2020**, solo con el sistema A. Son 100 anversos de un DNI 2.0 de MIDV-2020, un
conjunto público de documentos de identidad de prueba con datos inventados, y un reverso
sintético para cada uno, con una MRZ coherente con lo anotado, dibujado sobre el reverso
del espécimen 2.0. Sirve para ver cómo se comporta con otro modelo de DNI un extractor
pensado para el 4.0. Como los NIF de MIDV son inventados, casi ninguno pasa el módulo 23
(solo 5 de los 100) y lo esperado es inválido. MIDV-2020 no se redistribuye: ni sus
imágenes ni lo anotado de cada documento están en el repositorio (ver
[Los datos](#los-datos)).

## Reproducir los resultados

Cada conjunto se evalúa con un script y cada sistema escribe en su carpeta:

```bash
python scripts/system_evaluation/evaluate_adversarial_cases.py --system C --out-dir <carpeta>
python scripts/system_evaluation/evaluate_degraded_set.py --system C --out-dir <carpeta>
```

Con PaddleOCR cada documento tarda unos 11 s, así que los 54 degradados llevan entre 10 y
15 minutos por sistema. Las imágenes degradadas no se versionan; antes de evaluarlas hay que
regenerarlas, y el script comprueba que coinciden con el manifiesto:

```bash
python scripts/data_generation/generate_degraded_set.py
```

Para comparar una ejecución nueva con la versionada:

```bash
python scripts/agent/compare_degraded_runs.py results/54/C <carpeta>
```

Tiene que salir idéntica salvo los tiempos. En los 27, el CSV sale igual byte a byte.

**E sin el modelo.** Las respuestas del modelo están grabadas en `results/grabaciones/`, y
E puede repetirlas sin llama-server:

```bash
DVA_LLM_MODO=repetir DVA_LLM_GRABACION=results/grabaciones/E_54 DVA_LLM_PROMPT=v2 \
python scripts/system_evaluation/evaluate_degraded_set.py --system E --out-dir <carpeta>
```

En directo, con el modelo con el que se grabaron (Ternary Bonsai 2 9B, GGUF PQ2_0):

```bash
llama-server -m Ternary-Bonsai-2-9B-PQ2_0.gguf --jinja -c 4096 --port 8080
DVA_LLM_URL=http://127.0.0.1:8080 DVA_LLM_MODELO=bonsai-9b-pq2_0 DVA_LLM_TIMEOUT_S=300 \
DVA_LLM_PROMPT=v2 python scripts/system_evaluation/evaluate_degraded_set.py --system E --out-dir <carpeta>
```

Con `DVA_LLM_MODO=grabar` se guardan las respuestas nuevas en `DVA_LLM_GRABACION`.

**Comprobación del código del veredicto.** Cada evaluación guarda en su cabecera qué
ficheros del código que decide difieren de la etiqueta `baseline-A`, comparando el árbol
sintáctico sin docstrings ni comentarios (`scripts/system_evaluation/decision_code.py`).
Hoy salen algunos ficheros, pero por cambios menores al ordenar el código, como funciones
que se hicieron públicas o un nombre interno que se quitó, que no tocan cómo se decide el
veredicto.

## Los datos

- `data/raw/`: los especímenes de cada modelo de DNI, anverso y reverso. El del DNI
  electrónico de 2006-2015 (el 2.0) sale de la página 19 de
  [Historia de los documentos de identidad](https://www.dnielectronico.es/PDFs/Historia_de_los_documentos_de_identidad.pdf),
  de la Dirección General de la Policía.
- `data/synthetic/case01` a `case24`: los 27 adversariales, cada uno con su
  `ground_truth.json`.
- `data/degraded/manifest.json`: los 54 degradados, con lo que se espera de cada uno y el
  hash de cada imagen.
- `data/templates/`: las plantillas del reverso, sin MRZ, y su calibración, para dibujar
  MRZ sintéticas.
- **MIDV-2020** no se redistribuye. Se descarga de la
  [página oficial](https://l3i-share.univ-lr.fr/MIDV2020/midv2020.html) del laboratorio L3i
  de la Universidad de La Rochelle, después de rellenar un formulario y aceptar su licencia,
  y cualquier uso obliga a citar a Bulatov et al., «MIDV-2020: A Comprehensive Benchmark
  Dataset for Identity Document Analysis», *Computer Optics* 46(2), 2022. Por eso no están
  en el repositorio ni sus imágenes ni los resultados documento a documento, que llevan lo
  anotado de cada uno. Para usarlo hay que poner los 100 documentos del DNI español
  (`esp_id`) en `data/synthetic/MIDV2020/esp_id/`, con su fichero de anotaciones en
  `data/synthetic/MIDV2020/esp_id.json`, y generar los reversos (ver
  [scripts/README.md](scripts/README.md#los-reversos-de-midv-2020)).

## Tests

```bash
pytest -m "not integration"   # unitarios, sin OCR ni imágenes: unos 30 s
pytest                        # todos: los de integración pasan PaddleOCR por imágenes reales
```

Los de integración tardan unos 13 minutos en el portátil. Se saltan, con un mensaje, si falta lo que
necesitan: las imágenes degradadas sin regenerar, Tesseract sin instalar o el espécimen.

## Limitaciones

Toda la evaluación sale de un único espécimen del DNI 4.0 y de sus manipulaciones. Quedan
fuera la autenticación del chip, la biometría facial, el análisis forense del soporte, el
cumplimiento de eIDAS o del RGPD y los documentos que no son el DNI español (pasaportes,
NIE, permisos de residencia).
