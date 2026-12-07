"""Piloto automático de reglas: maneja con instrucciones escritas a mano, sin aprender nada.

Para qué sirve:
1. Prueba que cada pista se puede completar con esta física (si él no puede, nadie puede).
2. Es la vara para comparar: en la etapa 3 un cerebro aprendido reemplaza estas reglas.

Analogía: un instructor que le dice al auto "mirá un poco más adelante sobre la línea del
medio y apuntá ahí; si ves que viene una curva cerrada, frená antes".

Usa cosas que el cerebro NO va a tener: sabe dónde está la línea central y cuánto dobla la
pista más adelante. El cerebro solo va a tener sus 5 rayos y la velocidad.
"""

import numpy as np

from autos.car import Cars
from autos.config import Config
from autos.track import Track, wrap_angle

STEER_GAIN = 2.0  # cuánto volante por cada radián de error (0.5 rad de error = volante a fondo)
BRAKE_LOOK = 16  # cuántas muestras para adelante mira buscando curvas (16 × 8 px ≈ 130 px)
CORNER_MARGIN = 0.7  # entra a las curvas al 70% de la velocidad límite, por las dudas


def autopilot(
    cars: Cars, track: Track, cfg: Config, look_ahead: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (volante, pedal) para cada auto: dos arrays (N,) entre -1 y 1."""
    n = track.n_samples

    # Volante: apuntar a un punto de la línea central un poco más adelante.
    target = track.center[(cars.progress + look_ahead) % n]
    wanted = np.arctan2(target[:, 1] - cars.y, target[:, 0] - cars.x)
    steer = np.clip(wrap_angle(wanted - cars.heading) * STEER_GAIN, -1.0, 1.0)

    # Pedal: la curva más cerrada que viene marca la velocidad segura. Con el volante a
    # fondo el auto dobla con un radio de velocidad / max_turn_rate; tiene que entrar en la
    # curva, así que la velocidad máxima ahí es radio × max_turn_rate.
    upcoming = (cars.progress[:, None] + np.arange(BRAKE_LOOK)[None, :]) % n
    sharpest = np.abs(track.curvature[upcoming]).max(axis=1)  # 1 / radio de la peor curva
    safe_speed = np.minimum(cfg.max_speed, CORNER_MARGIN * cfg.max_turn_rate / sharpest)
    pedal = np.where(cars.speed < safe_speed, 1.0, -1.0)
    return steer, pedal
