"""Los sensores: rayos que salen del auto y miden a qué distancia está la pared.

Analogía: un puntero láser y un alambrado. Los postes del alambrado son los puntos de las
paredes (uno cada 8 px, los mismos de `track.left` y `track.right`). Para saber dónde pega el
láser alcanza con mirar de qué lado de la línea del láser queda cada poste: donde dos postes
seguidos quedan de lados distintos, el alambre que los une cruza esa línea. De todos esos
cruces vale el más cercano por delante del auto: ahí pega el rayo.

Cada lectura va de 0 (la pared está encima) a 1 (no hay pared en todo el largo del rayo). Esos
números, uno por rayo, son lo único que va a ver el cerebro en la etapa 3 (más la velocidad):
nada de mapa ni de línea central.
"""

import math

import numpy as np

from autos.car import Cars
from autos.config import Config
from autos.track import Track

# Qué postes mira cada auto: los de su tramo de pista, hasta 2 largos de rayo para adelante y
# para atrás (medido sobre la pista). Un rayo que no se sale del asfalto no recorre más pista
# que su largo, así que el doble deja margen de sobra; un test lo compara, en cada circuito, con
# la cuenta lenta contra la pista entera. Mirar solo el tramo cercano la hace el doble de rápida.
WALL_REACH = 2.0


def ray_angles(cfg: Config) -> np.ndarray:
    """Hacia dónde apunta cada rayo respecto del frente del auto, en radianes: (R,).

    Se reparten parejos en un abanico de `ray_spread` grados, de la izquierda (negativo) a la
    derecha (positivo), centrados en el frente. Con las perillas de fábrica: -90°, -45°, 0°,
    45° y 90°.
    """
    if cfg.n_rays == 1:
        return np.zeros(1)  # un solo rayo: para adelante
    spread = math.radians(cfg.ray_spread)
    # En un abanico, los dos rayos de las puntas van en los bordes: hay n - 1 huecos. En la
    # vuelta entera (360°) los bordes son el mismo lugar (atrás), así que hay n huecos.
    gaps = cfg.n_rays if cfg.ray_spread >= 360 else cfg.n_rays - 1
    return (np.arange(cfg.n_rays) - (cfg.n_rays - 1) / 2) * (spread / gaps)


def read_sensors(cars: Cars, track: Track, cfg: Config) -> np.ndarray:
    """Lo que ve cada auto: (N, R), un número de 0 a 1 por auto y por rayo.

    0 = la pared está encima; 1 = el rayo no toca ninguna pared en todo su largo.
    Un auto chocado lee todo 0: tiene los sensores apagados (y no gasta tiempo en calcularlos).
    """
    readings = np.zeros((len(cars), cfg.n_rays))
    live = np.flatnonzero(cars.alive)
    if len(live) > 0:
        distance = _distance_to_wall(cars, live, track, cfg)
        readings[live] = np.minimum(distance, cfg.ray_length) / cfg.ray_length
    return readings


def ray_ends(cars: Cars, readings: np.ndarray, cfg: Config) -> np.ndarray:
    """Dónde termina cada rayo, en la pared o en su largo máximo: (N, R, 2). Sirve para dibujarlos."""
    angle = cars.heading[:, None] + ray_angles(cfg)[None, :]
    length = readings * cfg.ray_length
    x = cars.x[:, None] + np.cos(angle) * length
    y = cars.y[:, None] + np.sin(angle) * length
    return np.stack([x, y], axis=2)


def _distance_to_wall(cars: Cars, live: np.ndarray, track: Track, cfg: Config) -> np.ndarray:
    """Distancia en píxeles hasta la pared, para los autos `live` y cada rayo: (L, R).

    Si el rayo no cruza ninguna pared da infinito (después se recorta al largo del rayo).
    """
    origin = np.stack([cars.x[live], cars.y[live]], axis=1)  # (L, 2)
    angle = cars.heading[live, None] + ray_angles(cfg)[None, :]  # (L, R)
    dx, dy = np.cos(angle), np.sin(angle)  # hacia dónde va cada rayo (largo 1)

    # 1. Los postes del tramo de cada auto, de las dos paredes, en orden: (L, 2, K, 2).
    reach = min(math.ceil(WALL_REACH * cfg.ray_length / track.spacing), track.n_samples // 2)
    nearby = (cars.progress[live, None] + np.arange(-reach, reach + 1)) % track.n_samples
    posts = np.stack([track.left[nearby], track.right[nearby]], axis=1)
    to_post = posts - origin[:, None, None, :]  # del auto a cada poste

    # 2. De qué lado de la línea de cada rayo queda cada poste: positivo de un lado, negativo
    #    del otro, 0 justo encima. (L, R, 2, K): un número por auto, rayo, pared y poste.
    side = (
        dx[:, :, None, None] * to_post[:, None, :, :, 1]
        - dy[:, :, None, None] * to_post[:, None, :, :, 0]
    )

    # 3. Donde dos postes seguidos quedan de lados distintos, el alambre entre ellos cruza la
    #    línea del rayo. Son pocos casos, así que las cuentas finas se hacen solo para esos.
    positive = side > 0
    car, ray, wall, post = np.nonzero(positive[..., :-1] != positive[..., 1:])
    before, after = side[car, ray, wall, post], side[car, ray, wall, post + 1]
    share = before / (before - after)  # en qué parte del alambre está el cruce: de 0 a 1
    start = posts[car, wall, post]
    crossing = start + share[:, None] * (posts[car, wall, post + 1] - start)

    # 4. A qué distancia del auto queda cada cruce, medida a lo largo del rayo. La línea del
    #    rayo sigue también para atrás del auto: esos cruces dan negativo y no cuentan.
    along = (crossing[:, 0] - origin[car, 0]) * dx[car, ray] + (
        crossing[:, 1] - origin[car, 1]
    ) * dy[car, ray]
    ahead = along >= 0

    # 5. De todos los cruces de cada rayo, vale el más cercano: ahí pega.
    distance = np.full(angle.shape, np.inf)
    np.minimum.at(distance, (car[ahead], ray[ahead]), along[ahead])
    return distance
