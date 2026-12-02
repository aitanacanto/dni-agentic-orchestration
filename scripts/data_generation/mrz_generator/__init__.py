"""Reversos sintéticos del DNI con una MRZ TD1 a medida.

- template.py: plantilla limpia, con la zona MRZ del espécimen borrada.
- renderer.py: calibración de la zona MRZ con el OCR y dibujo carácter a carácter.
- mrz_builder.py: las tres líneas TD1 con sus dígitos de control.
- generate_cases.py: los reversos de los casos 04 a 08.
- parse_midv_annotations.py y generate_midv_backs.py: los 100 reversos de MIDV-2020.

Su test está en tests/unit/evaluation_scripts/test_mrz_generator.py.
"""
