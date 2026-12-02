"""Fixtures de los tests unitarios."""
from __future__ import annotations

import cv2
import numpy as np
import pytest


@pytest.fixture
def blank(tmp_path) -> str:
    """Anverso en blanco del tamaño del espécimen (1000 x 636), sin bandera de la UE."""
    path = tmp_path / "front.jpg"
    cv2.imwrite(str(path), np.full((636, 1000, 3), 255, np.uint8))
    return str(path)
