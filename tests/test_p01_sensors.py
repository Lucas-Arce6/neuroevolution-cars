"""Tests de los sensores: rayos que miden la distancia a la pared, de 0 (pegado) a 1 (libre)."""

import numpy as np
import pytest
from test_p01_car import stadium_points

from autos.car import Cars
from autos.config import Config
from autos.sensors import ray_angles, ray_ends, read_sensors
from autos.track import Track
from autos.tracks import TRACKS

CFG = Config()
HALF = CFG.track_width / 2


@pytest.fixture(scope="module")
def stadium():
    return Track.from_points(stadium_points(), CFG)


def car_at(track: Track, sample: int, turn: float = 0.0, sideways: float = 0.0) -> Cars:
    """Un auto parado en una muestra de la pista, mirando para adelante (más `turn` radianes)
    y corrido `sideways` píxeles hacia la izquierda de la línea central."""
    cars = Cars.at_start(1, track)
    x, y = track.center[sample] + track.normal[sample] * sideways
    tangent = track.tangent[sample]
    cars.x[0], cars.y[0] = x, y
    cars.heading[0] = np.arctan2(tangent[1], tangent[0]) + turn
    cars.progress[0] = cars.best_progress[0] = sample
    return cars


def reference_readings(track: Track, origins, angles, cfg: Config) -> np.ndarray:
    """Otra forma de medir, independiente de sensors.py, para comparar: (M,) lecturas.

    Como caminar a oscuras con un bastón que dice a cuánto está la pared más cercana: ese paso
    seguro es libre, así que se da entero y se vuelve a medir. Cerca de la pared los pasos son
    de un quinto de píxel, hasta pisar el pasto. Usa la definición de asfalto de la pista (a
    menos de medio ancho de la línea central), no las paredes ni la ventana de sensors.py.
    """
    origins = np.asarray(origins, dtype=float)
    direction = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    walked = np.zeros(len(origins))
    going = np.ones(len(origins), dtype=bool)
    for _ in range(5000):
        if not going.any():
            break
        points = origins[going] + direction[going] * walked[going, None]
        free = track.width / 2 - track.distance_to_center(points)
        on_asphalt = free > 0
        walked[going] += np.where(on_asphalt, np.maximum(free, 0.2), 0.0)
        going[going] = on_asphalt & (walked[going] < cfg.ray_length)
    return np.minimum(walked, cfg.ray_length) / cfg.ray_length


# --- El abanico de rayos -------------------------------------------------------------------


def test_default_fan_goes_from_left_to_right():
    expected = np.radians([-90, -45, 0, 45, 90])  # negativo = a la izquierda del piloto
    assert ray_angles(CFG) == pytest.approx(expected)


def test_fan_knobs_change_the_rays():
    assert np.degrees(ray_angles(Config(n_rays=3, ray_spread=120))) == pytest.approx([-60, 0, 60])
    assert ray_angles(Config(n_rays=1)) == pytest.approx([0.0])  # un solo rayo: para adelante


def test_full_turn_spreads_the_rays_evenly_without_repeating_one():
    # Con 360° el primero y el último rayo caerían en el mismo lugar (atrás): se reparten parejo.
    degrees = np.degrees(ray_angles(Config(n_rays=5, ray_spread=360)))
    assert degrees == pytest.approx([-144, -72, 0, 72, 144])


def test_spread_wider_than_a_full_turn_is_rejected():
    with pytest.raises(ValueError, match="ray_spread"):
        Config(ray_spread=400)


# --- Qué mide cada rayo --------------------------------------------------------------------


def test_centered_car_sees_both_walls_at_half_width(stadium):
    readings = read_sensors(car_at(stadium, 10), stadium, CFG)[0]
    assert readings.shape == (5,)
    assert readings[0] == pytest.approx(HALF / CFG.ray_length, abs=0.005)  # izquierda
    assert readings[4] == pytest.approx(HALF / CFG.ray_length, abs=0.005)  # derecha
    assert readings[2] == 1.0  # adelante, recta larga: no ve ninguna pared


def test_moving_toward_a_wall_makes_that_reading_smaller(stadium):
    near_left = read_sensors(car_at(stadium, 10, sideways=30), stadium, CFG)[0]
    assert near_left[0] == pytest.approx((HALF - 30) / CFG.ray_length, abs=0.005)
    assert near_left[4] == pytest.approx((HALF + 30) / CFG.ray_length, abs=0.005)


def test_rays_turn_with_the_car(stadium):
    facing_left_wall = car_at(stadium, 10, turn=-np.pi / 2)
    readings = read_sensors(facing_left_wall, stadium, CFG)[0]
    assert readings[2] == pytest.approx(HALF / CFG.ray_length, abs=0.005)  # la pared, de frente
    assert readings[4] == 1.0  # el rayo de la derecha ahora mira a lo largo de la recta


def test_short_rays_do_not_reach_the_walls(stadium):
    cfg = Config(ray_length=30)  # la pared está a 40 px: el rayo no llega
    assert read_sensors(car_at(stadium, 10), stadium, cfg)[0] == pytest.approx(np.ones(5))


def test_ray_ends_land_on_the_wall(stadium):
    cars = car_at(stadium, 10)
    readings = read_sensors(cars, stadium, CFG)
    ends = ray_ends(cars, readings, CFG)[0]  # (5, 2)
    assert ends[0] == pytest.approx(stadium.left[10], abs=0.5)
    assert ends[4] == pytest.approx(stadium.right[10], abs=0.5)
    forward = stadium.center[10] + stadium.tangent[10] * CFG.ray_length
    assert ends[2] == pytest.approx(forward, abs=0.5)  # libre: termina en su largo máximo


KNOBS = [
    [],
    ["ray_length=100"],
    ["ray_length=400", "n_rays=7"],
    ["ray_spread=360", "n_rays=4"],
]


@pytest.mark.parametrize("name", sorted(TRACKS))
@pytest.mark.parametrize("knobs", KNOBS, ids=lambda k: " ".join(k) or "fabrica")
def test_matches_another_way_of_measuring_anywhere_on_the_track(name, knobs):
    # 100 autos en lugares y rumbos al azar, también pegados a la pared y mirando para atrás.
    # El progreso lleva vueltas encima y está corrido hasta 6 muestras (como si estuviera
    # atrasado o adelantado): los sensores tienen que dar lo mismo igual.
    cfg = Config.with_overrides(knobs)
    track = Track.from_name(name, cfg)
    rng = np.random.default_rng(1)
    n = 100
    samples = rng.integers(0, track.n_samples, n)
    cars = Cars.at_start(n, track)
    xy = track.center[samples] + track.normal[samples] * rng.uniform(-HALF + 6, HALF - 6, (n, 1))
    cars.x, cars.y = xy[:, 0].copy(), xy[:, 1].copy()
    cars.heading = rng.uniform(-np.pi, np.pi, n)
    laps = rng.integers(0, 3, n) * track.n_samples
    cars.progress = samples + laps + rng.integers(-6, 7, n)

    readings = read_sensors(cars, track, cfg)
    assert readings.min() >= 0 and readings.max() <= 1
    angles = cars.heading[:, None] + ray_angles(cfg)[None, :]  # (n, R)
    origins = np.repeat(np.stack([cars.x, cars.y], axis=1), cfg.n_rays, axis=0)
    expected = reference_readings(track, origins, angles.ravel(), cfg).reshape(n, cfg.n_rays)
    assert readings == pytest.approx(expected, abs=2 / cfg.ray_length)


# --- Muchos autos a la vez -----------------------------------------------------------------


def test_many_cars_read_the_same_as_one_by_one():
    track = Track.from_name(CFG.track_name, CFG)
    spots = [(0, 0.0, 0.0), (100, 0.4, 20.0), (200, -1.0, -25.0), (300, 2.5, 10.0)]
    alone = [read_sensors(car_at(track, *spot), track, CFG)[0] for spot in spots]
    together = Cars.at_start(len(spots), track)
    for i, spot in enumerate(spots):
        one = car_at(track, *spot)
        together.x[i], together.y[i], together.heading[i] = one.x[0], one.y[0], one.heading[0]
        together.progress[i] = one.progress[0]
    assert read_sensors(together, track, CFG) == pytest.approx(np.array(alone))


def test_crashed_cars_read_zero(stadium):
    cars = car_at(stadium, 10)
    cars.alive[0] = False  # un auto chocado tiene los sensores apagados
    assert read_sensors(cars, stadium, CFG)[0] == pytest.approx(np.zeros(5))
