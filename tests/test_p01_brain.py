"""Tests del cerebro: la red neuronal de cada auto, calculada para todos los autos a la vez."""

import numpy as np
import pytest

from autos.brain import N_OUTPUTS, Brains, brain_inputs, n_inputs, sigmoid
from autos.config import Config

CFG = Config()


def random_brains(n: int = 200, cfg: Config = CFG, seed: int = 0) -> Brains:
    return Brains.random(n, cfg, np.random.default_rng(seed))


def test_each_car_gets_its_own_tables_of_weights():
    brains = random_brains()
    assert n_inputs(CFG) == 6  # 5 rayos + la velocidad
    assert brains.hidden_w.shape == (200, 8, 6)  # por auto: 8 neuronas × 6 entradas
    assert brains.hidden_b.shape == (200, 8)
    assert brains.output_w.shape == (200, N_OUTPUTS, 8)  # volante y pedal × 8 neuronas
    assert brains.output_b.shape == (200, N_OUTPUTS)
    assert len(brains) == 200
    assert brains.n_weights == 6 * 8 + 8 + 8 * 2 + 2  # 74 números por cerebro


def test_more_rays_or_neurons_change_the_size_of_the_tables():
    cfg = Config(n_rays=9, hidden_neurons=3)
    brains = random_brains(4, cfg)
    assert brains.hidden_w.shape == (4, 3, 10)
    assert brains.output_w.shape == (4, N_OUTPUTS, 3)


def test_same_seed_same_brains_and_different_seed_different_brains():
    a, b, c = random_brains(seed=1), random_brains(seed=1), random_brains(seed=2)
    assert np.array_equal(a.hidden_w, b.hidden_w) and np.array_equal(a.output_b, b.output_b)
    assert not np.array_equal(a.hidden_w, c.hidden_w)


def test_weight_scale_makes_weights_bigger_or_smaller():
    small = random_brains(cfg=Config(weight_scale=0.1))
    big = random_brains(cfg=Config(weight_scale=3.0))
    assert np.abs(small.hidden_w).mean() < 0.1  # casi todos cerca de 0
    assert np.abs(big.hidden_w).mean() > 2.0  # muchos más allá de ±2


def test_inputs_are_the_rays_plus_the_speed_from_0_to_1():
    readings = np.array([[0.2, 0.3, 1.0, 0.3, 0.2], [0.0, 0.0, 0.0, 0.0, 0.0]])
    speed = np.array([CFG.max_speed / 2, 0.0])
    inputs = brain_inputs(readings, speed, CFG)
    assert inputs.shape == (2, 6)
    assert np.allclose(inputs[0], [0.2, 0.3, 1.0, 0.3, 0.2, 0.5])
    assert np.allclose(inputs[1], 0.0)


def one_car_at_a_time(brains: Brains, inputs: np.ndarray, cfg: Config) -> np.ndarray:
    """La cuenta lenta, con la neurona de m01: auto por auto y neurona por neurona."""
    decisions = []
    for car in range(len(brains)):
        hidden = [
            np.tanh(np.dot(brains.hidden_w[car, h], inputs[car]) + brains.hidden_b[car, h])
            for h in range(cfg.hidden_neurons)
        ]
        raw = [
            np.dot(brains.output_w[car, o], hidden) + brains.output_b[car, o]
            for o in range(N_OUTPUTS)
        ]
        pedal = sigmoid(raw[1]) if cfg.pedal_activation == "sigmoid" else np.tanh(raw[1])
        decisions.append([np.tanh(raw[0]), pedal])
    return np.array(decisions)


@pytest.mark.parametrize("pedal", ["sigmoid", "tanh"])
def test_all_cars_at_once_gives_the_same_as_one_by_one(pedal):
    cfg = Config(pedal_activation=pedal)
    brains = random_brains(50, cfg)
    inputs = np.random.default_rng(3).random((50, n_inputs(cfg)))
    hidden, decision = brains.think(inputs, cfg)
    assert hidden.shape == (50, cfg.hidden_neurons)
    assert decision.shape == (50, N_OUTPUTS)
    assert np.allclose(decision, one_car_at_a_time(brains, inputs, cfg))


def test_steering_goes_from_minus_1_to_1_and_the_pedal_from_0_to_1():
    brains = random_brains(cfg=Config(weight_scale=5.0))  # pesos enormes: salidas extremas
    inputs = np.random.default_rng(4).random((200, 6))
    _, decision = brains.think(inputs, CFG)
    steer, pedal = decision[:, 0], decision[:, 1]
    assert steer.min() >= -1 and steer.max() <= 1
    assert (steer < -0.5).any() and (steer > 0.5).any()  # dobla para los dos lados
    assert pedal.min() >= 0 and pedal.max() <= 1  # con sigmoide: acelera o suelta


def test_with_tanh_the_pedal_can_brake():
    cfg = Config(pedal_activation="tanh")
    _, decision = random_brains(cfg=cfg).think(np.random.default_rng(5).random((200, 6)), cfg)
    assert (decision[:, 1] < 0).mean() == pytest.approx(0.5, abs=0.15)  # la mitad frena


def test_a_hand_made_brain_turns_away_from_the_closer_wall():
    brains = Brains.zeros(1, CFG)
    brains.hidden_w[0, 0, 0] = -3.0  # la neurona 0 resta lo que ve el rayo de la izquierda
    brains.hidden_w[0, 0, 4] = 3.0  # y suma lo que ve el de la derecha
    brains.output_w[0, 0, 0] = 3.0  # el volante hace caso a la neurona 0
    wall_on_the_left = np.array([[0.05, 0.3, 1.0, 0.6, 0.4, 0.5]])
    wall_on_the_right = wall_on_the_left[:, [4, 3, 2, 1, 0, 5]]
    assert brains.think(wall_on_the_left, CFG)[1][0, 0] > 0.5  # dobla a la derecha
    assert brains.think(wall_on_the_right, CFG)[1][0, 0] < -0.5  # dobla a la izquierda


def test_select_copies_so_changing_the_copy_never_changes_the_original():
    brains = random_brains(10)
    before = brains.hidden_w.copy()
    chosen = brains.select(np.arange(3))  # con un rango, sin copiar sería la misma memoria
    chosen.hidden_w += 1.0
    assert np.array_equal(brains.hidden_w, before)
    assert len(chosen) == 3


def test_concat_joins_groups_in_order_as_new_arrays():
    a, b = random_brains(3, seed=1), random_brains(2, seed=2)
    both = Brains.concat([a, b])
    assert len(both) == 5
    assert np.array_equal(both.hidden_w[:3], a.hidden_w)
    assert np.array_equal(both.output_b[3:], b.output_b)
    assert not np.shares_memory(both.hidden_w, a.hidden_w)
