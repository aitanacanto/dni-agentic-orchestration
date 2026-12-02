"""Configuración raíz de pytest.

Establece variables de entorno antes de que cualquier módulo de test importe
librerías pesadas. En particular:
- PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=False evita que PaddlePaddle 3.x use
  oneDNN (MKL-DNN) en Windows, que tiene un bug conocido con el executor PIR.
- STEP_CONTRACT_STRICT=1 hace que el envoltorio de pasos (src/contract) relance
  las excepciones en lugar de convertirlas en NOT_EVALUABLE.
"""
import os

os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")
os.environ.setdefault("STEP_CONTRACT_STRICT", "1")
