"""Tests del programa de las tandas de cerebros al azar: tandas seguidas, récord y captura."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pytest

import watch
from autos.config import Config
from autos.track import Track

CFG = Config(n_cars=20)
TRACK = Track.from_name(CFG.track_name, CFG)


def run_until_new_race(session: watch.Watch) -> int:
    """Corre hasta que arranca la tanda siguiente. Devuelve cuántos tics hicieron falta."""
    first = session.race_number
    for tick in range(round((CFG.race_seconds + 10) / CFG.dt)):
        session.tick()
        if session.race_number > first:
            return tick
    raise AssertionError("nunca arrancó otra tanda")


def test_a_new_race_starts_after_the_last_one_ends():
    session = watch.Watch(TRACK, Config(n_cars=20, race_seconds=2.0))
    run_until_new_race(session)
    assert session.race_number == 2
    assert session.race.time == 0 and session.race.cars.alive.all()


def test_new_races_bring_new_brains_and_the_same_seed_brings_the_same_ones():
    a, b = watch.Watch(TRACK, CFG), watch.Watch(TRACK, CFG)
    first = a.race.brains.hidden_w.copy()
    assert np.array_equal(first, b.race.brains.hidden_w)  # misma semilla, misma tanda
    a.new_race()
    assert not np.array_equal(first, a.race.brains.hidden_w)  # otra tanda, otros cerebros


def test_the_record_keeps_the_best_of_all_races():
    session = watch.Watch(TRACK, Config(n_cars=20, race_seconds=3.0))
    run_until_new_race(session)
    first_record = session.record
    assert first_record > 0 and session.record_race == 1
    run_until_new_race(session)
    assert session.record >= first_record


def test_pause_freezes_the_race():
    session = watch.Watch(TRACK, CFG)
    session.tick()
    session.paused = True
    before = session.race.time
    for _ in range(30):
        session.tick()
    assert session.race.time == before
    assert session.hud().paused


def test_hud_counts_add_up():
    session = watch.Watch(TRACK, CFG)
    for _ in range(round(4 / CFG.dt)):
        session.tick()
    hud = session.hud()
    assert hud.alive + hud.crashed + hud.stalled == hud.n_cars == 20
    assert hud.inputs.shape == (CFG.n_rays + 1,)
    assert hud.hidden_w.shape == (CFG.hidden_neurons, CFG.n_rays + 1)


def test_bad_override_exits_with_a_clear_message():
    with pytest.raises(SystemExit, match="pedal_activation"):
        watch.main(["--set", "pedal_activation=freno"])


def test_screenshot_writes_an_image(tmp_path):
    out = tmp_path / "captura.png"
    watch.main(["--screenshot", str(out), "--seconds", "0.5", "--set", "n_cars=20"])
    assert out.exists() and out.stat().st_size > 10_000
