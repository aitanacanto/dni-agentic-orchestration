"""Recorte de la tarjeta en las fotos que se suben a la web.

Con el móvil, la foto suele llevar fondo alrededor del DNI y el sistema espera la tarjeta
ocupando la imagen entera, como en el espécimen. La web busca las cuatro esquinas, deja
que la persona las corrija y endereza ese trozo a un rectángulo de proporción ID-1.
Es un paso de la interfaz, antes del sistema: src no cambia.
"""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

CARD_WIDTH = 1000                          # el ancho del espécimen
CARD_HEIGHT = round(CARD_WIDTH / (85.6 / 53.98))  # formato ID-1: 85,6 × 53,98 mm
DETECT_SIDE = 800                          # lado mayor de la imagen en la que se busca
MIN_AREA = 0.10                            # la tarjeta ocupa al menos un 10 % de la foto
MAX_AREA = 0.95                            # más que eso es el borde de la propia foto
ASPECT_RANGE = (1.25, 2.0)                 # proporción admitida, con margen por perspectiva
MIN_EDGES = 0.02                           # bordes mínimos dentro (el texto de la tarjeta)


def load_image(data: bytes) -> np.ndarray:
    """Imagen en BGR, girada según su EXIF como la enseña el navegador."""
    with Image.open(io.BytesIO(data)) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def order_corners(points: np.ndarray) -> np.ndarray:
    """Esquinas en orden: arriba a la izquierda, arriba a la derecha, abajo a la derecha
    y abajo a la izquierda. Si la tarjeta está de pie, el lado largo pasa a ser el de arriba."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    ordered = np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                        pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)
    top = np.linalg.norm(ordered[1] - ordered[0])
    left = np.linalg.norm(ordered[3] - ordered[0])
    if top < left:
        ordered = np.roll(ordered, -1, axis=0)
    return ordered


def _card_like(quad: np.ndarray, image_area: float) -> bool:
    """Si un cuadrilátero puede ser la tarjeta: bastante grande y con forma de tarjeta."""
    area = cv2.contourArea(quad)
    if not MIN_AREA * image_area <= area <= MAX_AREA * image_area:
        return False
    (_, _), (w, h), _ = cv2.minAreaRect(quad)
    aspect = max(w, h) / max(min(w, h), 1)
    return ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1]


def _edge_density(edges: np.ndarray, quad: np.ndarray) -> float:
    """Fracción de píxeles de borde dentro del cuadrilátero: el DNI tiene texto y una
    pared o un mueble, casi nada."""
    mask = np.zeros(edges.shape, np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    inside = mask > 0
    return float((edges[inside] > 0).mean()) if inside.any() else 0.0


def _quad_from_long_sides(poly: np.ndarray) -> np.ndarray | None:
    """Esquinas de un polígono a partir de sus cuatro lados más largos, prolongados."""
    n = len(poly)
    sides = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    longest = sorted(range(n), key=lambda i: -np.linalg.norm(sides[i][1] - sides[i][0]))[:4]
    corners = []
    for a, b in zip(sorted(longest), sorted(longest)[1:] + sorted(longest)[:1]):
        (p1, p2), (p3, p4) = sides[a], sides[b]
        d1, d2 = p2 - p1, p4 - p3
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-6:
            return None
        s = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
        corners.append(p1 + s * d1)
    return np.array(corners, dtype=np.float32)


def _candidates(gray: np.ndarray):
    """Por cada umbral de bordes: los bordes y los contornos, de mayor a menor."""
    median = float(np.median(gray))
    for low, high in ((0.66 * median, 1.33 * median), (30, 100)):
        edges = cv2.Canny(gray, low, high)
        closed = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        # RETR_LIST y no solo los externos: si la tarjeta toca un mueble o la mano,
        # su borde interior sigue siendo un contorno propio.
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        yield edges, sorted(contours, key=cv2.contourArea, reverse=True)[:25]


def detect_card(image_bgr: np.ndarray) -> np.ndarray | None:
    """Las cuatro esquinas de la tarjeta, en fracciones del ancho y el alto, o None."""
    h, w = image_bgr.shape[:2]
    scale = DETECT_SIDE / max(h, w)
    small = cv2.resize(image_bgr, (round(w * scale), round(h * scale)),
                       interpolation=cv2.INTER_AREA) if scale < 1 else image_bgr
    sh, sw = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    best, fallback = None, None
    for edges, contours in _candidates(gray):
        for contour in contours:
            hull = cv2.convexHull(contour)
            approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float32)
                if _card_like(quad, sh * sw) and _edge_density(edges, quad) >= MIN_EDGES:
                    if best is None or cv2.contourArea(quad) > cv2.contourArea(best):
                        best = quad
            elif fallback is None and 5 <= len(approx) <= 8:
                # Con una esquina tapada (un dedo), el polígono tiene algún lado de más:
                # se prolongan los cuatro lados largos y se cortan.
                box = _quad_from_long_sides(approx.reshape(-1, 2).astype(np.float32))
                if (box is not None and _card_like(box, sh * sw)
                        and _edge_density(edges, box) >= MIN_EDGES):
                    fallback = box
    quad = best if best is not None else fallback
    if quad is None:
        return None
    return order_corners(np.clip(quad / [sw, sh], 0, 1))


def warp_card(image_bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """El trozo de las cuatro esquinas (en fracciones y en orden), enderezado a ID-1."""
    h, w = image_bgr.shape[:2]
    src = np.asarray(corners, dtype=np.float32).reshape(4, 2) * [w, h]
    dst = np.array([[0, 0], [CARD_WIDTH - 1, 0], [CARD_WIDTH - 1, CARD_HEIGHT - 1],
                    [0, CARD_HEIGHT - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src.astype(np.float32), dst)
    return cv2.warpPerspective(image_bgr, matrix, (CARD_WIDTH, CARD_HEIGHT),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def encode_jpeg(image_bgr: np.ndarray, quality: int = 95) -> bytes:
    """La imagen en JPEG, con poca compresión para no empeorar la lectura."""
    ok, buffer = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("no se ha podido codificar la imagen")
    return buffer.tobytes()
