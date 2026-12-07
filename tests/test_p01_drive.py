"""Tests del programa para manejar: cronómetro, choques, reinicio y captura sin ventana."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pytest

import drive
from autos.config import Config
from autos.track import Track

CFG = Config()


@pytest.fixture
def session():
    return drive.Drive(Track.from_name(CFG.track_name, CFG), CFG, use_autopilot=False)


def test_crash_counts_once(session):
    session.cars.heading[0] += np.pi / 2  # mirando a la pared
    for _ in range(round(3 / CFG.dt)):
        session.tick(steer=0.0, pedal=1.0)
    assert session.crashes == 1
    assert session.hud().crashed


def test_lap_time_is_recorded_after_a_lap(session):
    session.use_autopilot = True
    for _ in range(round(40 / CFG.dt)):
        session.tick(steer=0.0, pedal=0.0)  # con piloto automático se ignoran las teclas
        if session.best_lap is not None:
            break
    assert session.best_lap == pytest.approx(16.2, abs=1.0)  # una vuelta del piloto automático
    assert session.lap_time < 1.0  # el cronómetro volvió a cero
    assert session.hud().lap == 2


def test_reset_returns_to_start_and_keeps_the_record(session):
    session.best_lap = 20.0
    session.crashes = 3
    session.tick(steer=0.0, pedal=1.0)
    session.reset()
    x, y, _ = session.track.start_pose()
    assert (session.cars.x[0], session.cars.y[0], session.cars.speed[0]) == (x, y, 0)
    assert session.lap_time == 0
    assert (session.best_lap, session.crashes) == (20.0, 3)


def test_bad_override_exits_with_a_clear_message():
    with pytest.raises(SystemExit, match="no existe"):
        drive.main(["--set", "nada=1"])


def test_screenshot_writes_an_image(tmp_path):
    out = tmp_path / "captura.png"
    drive.main(["--screenshot", str(out), "--seconds", "1"])
    assert out.exists() and out.stat().st_size > 10_000


def test_hud_shows_what_the_sensors_see(session):
    sensors = session.hud().sensors
    assert sensors.shape == (CFG.n_rays,)
    side = CFG.track_width / 2 / CFG.ray_length  # en la largada, centrado: paredes a medio ancho
    assert sensors[0] == pytest.approx(side, abs=0.01)
    assert sensors[-1] == pytest.approx(side, abs=0.01)


def test_sensors_follow_the_car_and_go_dark_after_a_crash(session):
    session.cars.heading[0] += np.pi / 2  # mirando a la pared de la derecha
    session.tick(steer=0.0, pedal=1.0)
    first = session.hud().sensors[CFG.n_rays // 2]  # el rayo de adelante
    for _ in range(10):
        session.tick(steer=0.0, pedal=1.0)
    assert session.hud().sensors[CFG.n_rays // 2] < first  # la pared se acerca
    for _ in range(round(3 / CFG.dt)):
        session.tick(steer=0.0, pedal=1.0)
    assert session.crashes == 1
    assert not session.hud().sensors.any()  # chocado: sensores apagados
