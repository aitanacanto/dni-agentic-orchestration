# MIDV-2020 esp_id con el sistema base (configuración A)

Configuración A, commit `4f72332`, generado el 2026-12-02T17:33:20. Código del veredicto respecto de `baseline-A`: ['src/decision/decision_model.py', 'src/normalization/text_cleaner.py', 'src/pipeline/document_pipeline.py', 'src/schemas.py'].

Documentos procesados: **100** · errores: **0**

## 1. Distribución de veredictos

| Veredicto | N | % |
|---|---|---|
| invalido | 99 | 99% |
| revision_manual | 1 | 1% |

## 2. Distribución de reason codes

| Reason code | N |
|---|---|
| NIF_CHECKSUM_FAIL | 94 |
| MRZ_NAME_MISMATCH | 89 |
| INSUFFICIENT_COVERAGE | 21 |
| NO_MRZ_PARSED | 9 |
| MISSING_REQUIRED_FIELDS | 2 |
| MRZ_PARTIAL_CHECKDIGIT_FAIL | 2 |
| MRZ_NAME_WEAK_MATCH | 2 |

INVÁLIDOs cuyo diagnóstico incluye `NIF_CHECKSUM_FAIL`: **94/99**.
INVÁLIDOs explicables *solo* por NIF (sin otros mismatch de reason): **10/99** (10%).

## 3. Calidad MRZ (generada)

- score_mrz medio: **90.5/100**
- MRZ perfecta (score 100): **89/100** (89%)

## 4. Distribución de line1_source

| line1_source | N | % |
|---|---|---|
| ocr | 90 | 90% |
| none | 9 | 9% |
| reconstructed | 1 | 1% |

## 5. Tasa de extracción por campo (anverso vs anotado)

| Campo | Aciertos | Tasa |
|---|---|---|
| NIF (número) | 99/100 | 99% |
| Fecha nacimiento | 92/100 | 92% |
| Soporte | 91/100 | 91% |
| Fecha validez | 91/100 | 91% |
| Sexo | 90/100 | 90% |
| Nombre | 88/100 | 88% |
| Apellidos | 0/100 | 0% |

## 6. Acierto de diagnóstico (INVÁLIDOs)

- Con `NIF_CHECKSUM_FAIL` (diagnóstico correcto del NIF ficticio): **94/99**
- Con mismatch adicional por extracción/layout 2.0 (CROSS_* / MRZ_NAME): **89/99**
- Explicables *solo* por NIF: **10/99**

## 7. Cinco documentos con peor resultado

| doc | veredicto | score | score_mrz | L1 | verificaciones fallidas |
|---|---|---|---|---|---|
| 05 | invalido | 0 | 0 | none | NIF_MOD23;CROSS_NIF;MRZ_ICAO;DATES |
| 09 | invalido | 0 | 0 | none | NIF_MOD23;CROSS_NIF;MRZ_ICAO;DATES |
| 13 | invalido | 0 | 0 | none | NIF_MOD23;CROSS_NIF;MRZ_ICAO;DATES |
| 22 | invalido | 0 | 0 | none | NIF_MOD23;CROSS_NIF;MRZ_ICAO;DATES |
| 35 | invalido | 0 | 0 | none | NIF_MOD23;CROSS_NIF;MRZ_ICAO;DATES |

## 8. Rendimiento

- Tiempo total: **1662s** (27.7 min)
- Tiempo medio por documento: **16.6s**
