"""Tests del piloto automático de reglas: prueba que cada pista se puede completar."""

import numpy as np
import pytest

from autos.autopilot import autopilot
from autos.car import Cars
from autos.config import Config
from autos.track import Track
from autos.tracks import TRACKS

CFG = Config()


@pytest.mark.parametrize("name", sorted(TRACKS))
def test_autopilot_completes_two_laps_without_crashing(name):
    track = Track.from_name(name, CFG)
    cars = Cars.at_start(1, track)
    for _ in range(round(120 / CFG.dt)):  # hasta 2 minutos de juego
        steer, pedal = autopilot(cars, track, CFG)
        cars.step(steer, pedal, track, CFG)
        if not cars.alive[0] or cars.laps(track)[0] >= 2:
            break
    assert cars.alive[0], f"chocó en la muestra {cars.progress[0] % track.n_samples}"
    assert cars.laps(track)[0] >= 2


def test_autopilot_gives_one_order_per_car():
    track = Track.from_name("parque", CFG)
    cars = Cars.at_start(5, track)
    steer, pedal = autopilot(cars, track, CFG)
    assert steer.shape == (5,) and pedal.shape == (5,)
    assert np.all(np.abs(steer) <= 1) and np.all(np.abs(pedal) <= 1)
