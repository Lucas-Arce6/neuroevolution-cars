"""Tests de la tanda: autos manejados por sus cerebros, el comisario y quién va primero."""

import numpy as np
import pytest

from autos.brain import PEDAL, STEER, Brains
from autos.config import Config
from autos.race import LEADER_MARGIN, Race, RaceResult
from autos.track import Track

CFG = Config()
TRACK = Track.from_name(CFG.track_name, CFG)


def random_race(n: int = 20, cfg: Config = CFG, seed: int = 0) -> Race:
    return Race(Brains.random(n, cfg, np.random.default_rng(seed)), TRACK, cfg)


def fixed_brains(n: int, steer: float, pedal_bias: float) -> Brains:
    """Cerebros que no miran nada: siempre el mismo volante y el mismo pedal."""
    brains = Brains.zeros(n, CFG)
    brains.output_b[:, STEER] = np.arctanh(steer)
    brains.output_b[:, PEDAL] = pedal_bias
    return brains


def test_everyone_starts_alive_at_the_line():
    race = random_race()
    x, y, _ = TRACK.start_pose()
    assert race.cars.alive.all() and not race.done
    assert np.allclose(race.cars.x, x) and np.allclose(race.cars.y, y)
    assert race.time == 0


def test_same_brains_same_race():
    a, b = random_race(seed=7), random_race(seed=7)
    for _ in range(120):
        a.step()
        b.step()
    assert np.array_equal(a.cars.x, b.cars.x) and np.array_equal(a.cars.alive, b.cars.alive)


def test_random_brains_drive_differently():
    race = random_race(50)
    for _ in range(60):
        race.step()
    steer = race.decision[:, STEER]
    assert steer.std() > 0.2  # cada comité decide otra cosa con lo mismo enfrente
    assert len(np.unique(np.round(race.cars.heading, 3))) > 40


def test_cars_out_of_the_race_do_not_ask_their_brain(monkeypatch):
    race = random_race(20)
    race.cars.retire(np.arange(20) < 5)  # los 5 primeros, fuera
    seen = []
    original = Brains.think

    def spy(self, inputs, cfg):
        seen.append(len(inputs))
        return original(self, inputs, cfg)

    monkeypatch.setattr(Brains, "think", spy)
    race.step()
    assert seen == [15]


def test_a_car_that_never_gets_to_a_checkpoint_is_taken_out():
    race = Race(fixed_brains(3, steer=0.0, pedal_bias=-50.0), TRACK, CFG)  # pedal en 0: no arranca
    race.run()
    assert race.stalled.all() and not race.crashed.any()
    assert race.time == pytest.approx(CFG.stall_seconds, abs=2 * CFG.dt)


def test_straight_and_flat_out_crashes_at_the_first_corner():
    race = Race(fixed_brains(1, steer=0.0, pedal_bias=50.0), TRACK, CFG)  # pedal a fondo
    race.run()
    assert race.crashed[0] and not race.stalled[0]
    assert race.cars.checkpoints_passed(CFG)[0] >= 3  # la recta de largada la hizo


def test_the_race_ends_when_time_is_up():
    cfg = Config(race_seconds=1.0)
    race = Race(fixed_brains(4, steer=0.0, pedal_bias=0.0), TRACK, cfg)
    race.run()
    assert race.done and race.cars.alive.all()
    assert race.time == pytest.approx(1.0, abs=CFG.dt)
    race.step()  # una tanda terminada ya no avanza
    assert race.time == pytest.approx(1.0, abs=CFG.dt)


def test_a_hand_made_brain_with_three_numbers_laps_the_track():
    # Un asesor que resta lo que ve la diagonal izquierda y suma la derecha (dobla hacia donde
    # hay más lugar) y un volante que le hace caso. El pedal queda en 50%. Prueba que estos
    # 6 números de entrada alcanzan para manejar: en la etapa 4 la evolución tiene que
    # encontrar algo así sola.
    brains = Brains.zeros(1, CFG)
    brains.hidden_w[0, 0, 1] = -3.0  # rayo -45°
    brains.hidden_w[0, 0, 3] = 3.0  # rayo +45°
    brains.output_w[0, STEER, 0] = 3.0
    race = Race(brains, TRACK, Config(race_seconds=30.0))
    race.run()
    assert race.cars.alive[0]
    assert race.cars.laps(TRACK)[0] >= 2


def test_the_leader_is_the_one_furthest_ahead_and_does_not_flicker():
    race = random_race(3)
    race.cars.progress[:] = [10, 12, 11]
    race.leader = 0
    race._update_leader()
    assert race.leader == 0  # el 1 va adelante, pero por menos del margen
    race.cars.progress[1] = 10 + LEADER_MARGIN + 1
    race._update_leader()
    assert race.leader == 1
    race.cars.retire(np.array([False, True, False]))
    race._update_leader()
    assert race.leader == 2  # el primero chocó: pasa al que sigue


def test_inputs_and_decisions_are_kept_for_the_panel():
    race = random_race(5)
    race.step()
    assert race.inputs.shape == (5, CFG.n_rays + 1)
    assert race.hidden.shape == (5, CFG.hidden_neurons)
    assert (race.inputs >= 0).all() and (race.inputs <= 1).all()  # todo de 0 a 1
    assert (race.decision[:, PEDAL] >= 0).all() and (race.decision[:, PEDAL] <= 1).all()


def test_what_the_panel_shows_is_all_from_the_same_instant():
    race = random_race(20)
    for _ in range(30):
        race.step()
    live = race.cars.alive
    assert live.any()
    # Lo que entró al cerebro son exactamente los rayos de ahora y la velocidad de ahora.
    assert np.array_equal(race.inputs[live, : CFG.n_rays], race.readings[live])
    assert np.allclose(race.inputs[live, -1], race.cars.speed[live] / CFG.max_speed)


def test_the_lap_timer_keeps_each_cars_best_lap():
    # El mismo cerebro hecho a mano: da vueltas parejas. Antes de cruzar la largada no hay
    # tiempo; después, la vuelta lanzada es más rápida que la primera (que larga parado).
    brains = Brains.zeros(1, CFG)
    brains.hidden_w[0, 0, 1] = -3.0
    brains.hidden_w[0, 0, 3] = 3.0
    brains.output_w[0, STEER, 0] = 3.0
    race = Race(brains, TRACK, Config(race_seconds=40.0))
    while race.cars.laps(TRACK)[0] < 1:
        assert race.best_lap[0] == np.inf
        race.step()
    first_lap = race.best_lap[0]
    assert first_lap == pytest.approx(race.time)
    while race.cars.laps(TRACK)[0] < 2:
        race.step()
    assert race.best_lap[0] < first_lap
    assert race.best_lap[0] == pytest.approx(race.time - first_lap)


def test_the_result_is_a_copy_of_how_the_race_ended():
    race = random_race(10)
    race.run()
    result = race.result()
    assert np.array_equal(result.progress, race.cars.best_progress)
    assert np.array_equal(result.crashed, race.crashed)
    assert result.time == race.time
    result.progress[:] = -1  # cambiar el resultado no cambia la tanda
    assert (race.cars.best_progress >= 0).all()


def test_results_of_several_races_join_in_order():
    a, b = random_race(3, seed=1), random_race(4, seed=2)
    a.run()
    b.run()
    both = RaceResult.concat([a.result(), b.result()])
    assert len(both.progress) == 7
    assert np.array_equal(both.progress[3:], b.cars.best_progress)
    assert both.time == max(a.time, b.time)
