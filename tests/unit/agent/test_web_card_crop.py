"""Recorte de la tarjeta en la web (web/card_crop.py y sus dos rutas del servidor), con
una foto sintética: una tarjeta con texto en perspectiva sobre un fondo de madera."""
from __future__ import annotations

import io
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from web import card_crop as K

PHOTO_W, PHOTO_H = 1200, 1600
CARD_QUAD = np.float32([[180, 500], [1050, 560], [1010, 1080], [150, 1020]])


def _card() -> np.ndarray:
    """Una tarjeta clara con líneas de texto, del tamaño de salida del recorte."""
    card = np.full((K.CARD_HEIGHT, K.CARD_WIDTH, 3), (225, 235, 240), np.uint8)
    cv2.rectangle(card, (40, 120), (300, 520), (90, 90, 90), -1)  # la foto
    for i, y in enumerate(range(140, 560, 60)):
        cv2.putText(card, f"ESPANOLA {i} 99999999R", (340, y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, (30, 30, 30), 2)
    return card


def _photo(card: np.ndarray) -> np.ndarray:
    """La tarjeta en perspectiva sobre madera, como una foto de móvil en vertical."""
    x = np.linspace(0, 40, PHOTO_W)
    rows = np.sin(x[None, :] + np.random.default_rng(0).normal(0, .3, (PHOTO_H, 1))) * 25 + 110
    photo = np.dstack([rows * .55, rows * .75, rows]).astype(np.uint8)
    src = np.float32([[0, 0], [K.CARD_WIDTH, 0], [K.CARD_WIDTH, K.CARD_HEIGHT], [0, K.CARD_HEIGHT]])
    matrix = cv2.getPerspectiveTransform(src, CARD_QUAD)
    warped = cv2.warpPerspective(card, matrix, (PHOTO_W, PHOTO_H))
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), matrix, (PHOTO_W, PHOTO_H))
    photo[mask > 0] = warped[mask > 0]
    return photo


@pytest.fixture(scope="module")
def card() -> np.ndarray:
    return _card()


@pytest.fixture(scope="module")
def photo(card) -> np.ndarray:
    return _photo(card)


def _jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


class TestEsquinas:
    def test_corners_are_ordered_clockwise_from_the_top_left(self) -> None:
        shuffled = np.float32([[0.9, 0.8], [0.1, 0.2], [0.1, 0.8], [0.9, 0.2]])
        expected = [[0.1, 0.2], [0.9, 0.2], [0.9, 0.8], [0.1, 0.8]]
        assert np.allclose(K.order_corners(shuffled), expected)

    def test_a_standing_card_gets_its_long_side_on_top(self) -> None:
        # De pie: el lado de arriba (0,1 de ancho) es más corto que el izquierdo (0,6).
        standing = np.float32([[0.4, 0.2], [0.5, 0.2], [0.5, 0.8], [0.4, 0.8]])
        top = K.order_corners(standing)
        assert np.linalg.norm(top[1] - top[0]) > np.linalg.norm(top[3] - top[0])

    def test_finds_the_card_in_the_photo(self, photo) -> None:
        found = K.detect_card(photo)
        truth = K.order_corners(CARD_QUAD / [PHOTO_W, PHOTO_H])
        assert found is not None
        assert np.abs(found - truth).max() < 0.015

    def test_finds_nothing_without_a_card(self) -> None:
        wall = np.full((900, 1200, 3), 140, np.uint8)
        assert K.detect_card(wall) is None


class TestEnderezado:
    def test_the_crop_is_the_card_straightened_to_id1(self, photo, card) -> None:
        corners = K.order_corners(CARD_QUAD / [PHOTO_W, PHOTO_H])
        straight = K.warp_card(photo, corners)
        assert straight.shape == (K.CARD_HEIGHT, K.CARD_WIDTH, 3)
        diff = np.abs(straight.astype(int) - card.astype(int)).mean()
        assert diff < 12

    def test_photos_are_turned_as_the_browser_shows_them(self) -> None:
        # Orientación EXIF 6: el móvil guarda la foto tumbada y la marca para girarla.
        img = Image.new("RGB", (200, 100), "white")
        exif = img.getexif()
        exif[0x0112] = 6
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", exif=exif)
        assert K.load_image(buffer.getvalue()).shape == (200, 100, 3)


@pytest.fixture
def client():
    """Cliente de la API sin arrancar el servidor (no precarga PaddleOCR)."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from web import server
    return TestClient(server.app)


class TestRutas:
    def test_corners_route_finds_the_card(self, client, photo) -> None:
        resp = client.post("/api/tarjeta/esquinas", files={"imagen": ("f.jpg", _jpeg(photo))})
        body = resp.json()
        assert resp.status_code == 200 and body["detectada"]
        assert (body["ancho"], body["alto"]) == (PHOTO_W, PHOTO_H)
        assert len(body["esquinas"]) == 4

    def test_crop_route_returns_the_straightened_card(self, client, photo) -> None:
        corners = K.order_corners(CARD_QUAD / [PHOTO_W, PHOTO_H]).tolist()
        resp = client.post("/api/tarjeta/recorte", files={"imagen": ("f.jpg", _jpeg(photo))},
                           data={"esquinas": json.dumps(corners)})
        assert resp.status_code == 200 and resp.headers["content-type"] == "image/jpeg"
        image = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (K.CARD_HEIGHT, K.CARD_WIDTH, 3)

    @pytest.mark.parametrize("esquinas", ["[[0, 0], [1, 0], [1, 1]]", "[[0, 0], [2, 0], [1, 1], [0, 1]]",
                                          "no es json"])
    def test_crop_route_rejects_bad_corners(self, client, photo, esquinas) -> None:
        resp = client.post("/api/tarjeta/recorte", files={"imagen": ("f.jpg", _jpeg(photo))},
                           data={"esquinas": esquinas})
        assert resp.status_code == 400

    def test_a_file_that_is_not_an_image_gives_400(self, client) -> None:
        resp = client.post("/api/tarjeta/esquinas", files={"imagen": ("f.txt", b"hola")})
        assert resp.status_code == 400
