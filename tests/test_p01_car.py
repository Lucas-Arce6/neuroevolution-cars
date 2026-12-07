"""Tests de los autos: física arcade, choques y progreso, para uno o muchos autos a la vez."""

import time

import numpy as np
import pytest

from autos.car import Cars
from autos.config import Config
from autos.track import Track

CFG = Config()


def stadium_points() -> np.ndarray:
    """Un estadio de prueba: rectas de 2000 px y curvas de radio 200. Largada en (200, 600).

    Las rectas largas dejan acelerar hasta el máximo sin llegar a ninguna curva.
    """
    bottom = [(x, 600) for x in range(200, 2000, 200)]
    right_end = [
        (2000 + 200 * np.cos(a), 400 + 200 * np.sin(a)) for a in np.radians([90, 45, 0, -45])
    ]
    top = [(x, 200) for x in range(2000, 0, -200)]
    left_end = [
        (200 * np.cos(a), 400 + 200 * np.sin(a)) for a in np.radians([-90, -135, 180, 135, 90])
    ]
    return np.array(bottom + right_end + top + left_end, dtype=float)


@pytest.fixture(scope="module")
def stadium():
    return Track.from_points(stadium_points(), CFG)


def drive(cars: Cars, track: Track, steer: float, pedal: float, seconds: float) -> list[float]:
    """Maneja todos los autos igual durante unos segundos. Devuelve la velocidad del primero."""
    speeds = []
    for _ in range(round(seconds / CFG.dt)):
        cars.step(np.full(len(cars), steer), np.full(len(cars), pedal), track, CFG)
        speeds.append(float(cars.speed[0]))
    return speeds


# --- Física --------------------------------------------------------------------------------


def test_full_pedal_reaches_but_never_exceeds_max_speed(stadium):
    cars = Cars.at_start(1, stadium)
    speeds = drive(cars, stadium, steer=0, pedal=1, seconds=4)
    assert max(speeds) <= CFG.max_speed
    assert speeds[-1] == pytest.approx(CFG.max_speed)
    assert cars.alive[0]


def test_releasing_the_pedal_slows_down(stadium):
    cars = Cars.at_start(1, stadium)
    fast = drive(cars, stadium, steer=0, pedal=1, seconds=1.5)[-1]
    coasting = drive(cars, stadium, steer=0, pedal=0, seconds=1)[-1]
    assert 0 < coasting < fast  # pierde velocidad de a poco, no frena en seco


def test_braking_stops_without_going_backwards(stadium):
    cars = Cars.at_start(1, stadium)
    drive(cars, stadium, steer=0, pedal=1, seconds=1.5)
    positions = []
    for _ in range(round(2 / CFG.dt)):
        cars.step(np.array([0.0]), np.array([-1.0]), stadium, CFG)
        positions.append(float(cars.x[0]))
    assert cars.speed[0] == 0
    assert np.all(np.diff(positions) >= 0)  # nunca marcha atrás


def test_stopped_car_cannot_turn_in_place(stadium):
    cars = Cars.at_start(1, stadium)
    heading, x, y = cars.heading[0], cars.x[0], cars.y[0]
    drive(cars, stadium, steer=1, pedal=0, seconds=1)
    assert (cars.heading[0], cars.x[0], cars.y[0]) == (heading, x, y)


def test_positive_steer_turns_right_on_screen(stadium):
    cars = Cars.at_start(1, stadium)
    drive(cars, stadium, steer=0, pedal=1, seconds=1)
    before = cars.heading[0]
    drive(cars, stadium, steer=0.3, pedal=0.5, seconds=0.2)
    assert cars.heading[0] > before  # en pantalla la y crece para abajo: rumbo que crece = derecha


def test_corners_have_car_size(stadium):
    cars = Cars.at_start(1, stadium)  # mirando hacia +x, la izquierda del piloto es -y
    front_left, front_right, rear_right, rear_left = cars.corners(CFG)[0]
    assert np.linalg.norm(front_left - front_right) == pytest.approx(CFG.car_width)
    assert np.linalg.norm(front_right - rear_right) == pytest.approx(CFG.car_length)
    assert front_left[0] > rear_left[0]  # adelante es +x
    assert front_left[1] < front_right[1]  # la izquierda queda arriba en pantalla


# --- Choques -------------------------------------------------------------------------------


def test_car_driving_into_the_wall_dies_and_stays_still(stadium):
    cars = Cars.at_start(1, stadium)
    cars.heading[0] = np.pi / 2  # mirando para abajo, directo a la pared de afuera
    drive(cars, stadium, steer=0, pedal=1, seconds=2)
    assert not cars.alive[0]
    frozen = (cars.x[0], cars.y[0], cars.heading[0], cars.progress[0])
    drive(cars, stadium, steer=1, pedal=1, seconds=1)  # le siguen llegando órdenes
    assert (cars.x[0], cars.y[0], cars.heading[0], cars.progress[0]) == frozen
    assert cars.speed[0] == 0


def test_car_on_the_straight_stays_alive(stadium):
    cars = Cars.at_start(1, stadium)
    drive(cars, stadium, steer=0, pedal=1, seconds=4)
    assert cars.alive[0]


# --- Progreso ------------------------------------------------------------------------------


@pytest.mark.parametrize("spacing", [8.0, 2.0])
@pytest.mark.parametrize("speed_factor", [1, 2, 3])
def test_progress_keeps_up_at_max_speed_for_a_whole_lap(spacing, speed_factor):
    """Recorre la línea central del circuito real a velocidad máxima (y al doble, de margen).

    En cada paso el progreso tiene que coincidir con la muestra más cercana de verdad, también
    en la curva más cerrada. Al terminar la vuelta, el progreso es exactamente una vuelta.
    """
    cfg = Config(sample_spacing=spacing)
    track = Track.from_name("parque", cfg)
    closed = np.vstack([track.center, track.center[:1]])
    walked = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    step = cfg.max_speed * cfg.dt * speed_factor
    progress = np.array([0])
    for distance in np.arange(step, walked[-1], step):
        xy = np.array([[np.interp(distance, walked, closed[:, k]) for k in (0, 1)]])
        progress = track.advance(xy, progress)
        true_nearest = np.linalg.norm(track.center - xy, axis=1).argmin()
        assert progress[0] % track.n_samples == true_nearest
    end = np.array([closed[-1]])
    assert track.advance(end, progress)[0] == track.n_samples


def test_checkpoints_and_laps_count_from_best_progress(stadium):
    cars = Cars.at_start(1, stadium)
    per_lap = stadium.n_samples // CFG.checkpoint_every
    cars.best_progress[0] = stadium.n_samples + 2 * CFG.checkpoint_every + 3
    assert cars.laps(stadium)[0] == 1
    assert cars.checkpoints_passed(CFG)[0] == per_lap + 2


def test_driving_forward_raises_progress_and_best_progress(stadium):
    cars = Cars.at_start(1, stadium)
    drive(cars, stadium, steer=0, pedal=1, seconds=2)
    assert cars.progress[0] > 0
    assert cars.best_progress[0] == cars.progress[0]


# --- Muchos autos a la vez -----------------------------------------------------------------


def test_many_cars_move_like_one_car_each(stadium):
    rng = np.random.default_rng(0)
    steps = 120
    steer = rng.uniform(-0.3, 0.3, size=(steps, 3))
    pedal = rng.uniform(-0.2, 1.0, size=(steps, 3))

    together = Cars.at_start(3, stadium)
    for t in range(steps):
        together.step(steer[t], pedal[t], stadium, CFG)

    for i in range(3):
        alone = Cars.at_start(1, stadium)
        for t in range(steps):
            alone.step(steer[t, [i]], pedal[t, [i]], stadium, CFG)
        assert (alone.x[0], alone.y[0], alone.alive[0]) == pytest.approx(
            (together.x[i], together.y[i], together.alive[i])
        )


def test_two_hundred_cars_step_fast_enough():
    # Un cuadro a 60 por segundo dura 16.7 ms y la física tiene que dejarle lugar a los rayos,
    # al cerebro y al dibujo.
    track = Track.from_name("parque", CFG)
    cars = Cars.at_start(200, track)
    steer, pedal = np.zeros(200), np.ones(200)
    cars.step(steer, pedal, track, CFG)  # el primer paso calienta NumPy
    start = time.perf_counter()
    for _ in range(60):
        cars.step(steer, pedal, track, CFG)
    per_tick_ms = (time.perf_counter() - start) / 60 * 1000
    assert per_tick_ms < 8, f"{per_tick_ms:.1f} ms por tic"
