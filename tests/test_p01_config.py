"""Tests de Config: las perillas del proyecto y cómo cambiarlas desde la línea de comandos."""

import pytest

from autos.config import Config


def test_overrides_parse_each_field_type():
    cfg = Config.with_overrides(["track_width=60", "track_name=otra", "fps=30"])
    assert cfg.track_width == 60.0
    assert isinstance(cfg.track_width, float)
    assert cfg.track_name == "otra"
    assert cfg.fps == 30
    assert isinstance(cfg.fps, int)
    assert Config().track_width == 80.0  # el original no cambia


def test_override_unknown_field_says_which():
    with pytest.raises(ValueError, match="no existe"):
        Config.with_overrides(["track_widht=60"])


def test_override_bad_value_says_which():
    with pytest.raises(ValueError, match="track_width"):
        Config.with_overrides(["track_width=ancho"])


def test_override_without_equals_sign_explains_format():
    with pytest.raises(ValueError, match="campo=valor"):
        Config.with_overrides(["track_width"])


@pytest.mark.parametrize(
    "pair", ["turn_speed_ref=0", "max_speed=-5", "dt=nan", "track_width=inf", "checkpoint_every=0"]
)
def test_override_rejects_zero_negative_or_infinite(pair):
    # Un 0 o un negativo en una perilla de medida rompe la física sin avisar (divisiones por 0).
    name = pair.split("=")[0]
    with pytest.raises(ValueError, match=name):
        Config.with_overrides([pair])


def test_seed_zero_is_fine():
    assert Config.with_overrides(["seed=0"]).seed == 0


def test_pedal_activation_only_accepts_known_names():
    assert Config.with_overrides(["pedal_activation=tanh"]).pedal_activation == "tanh"
    with pytest.raises(ValueError, match="pedal_activation"):
        Config.with_overrides(["pedal_activation=relu"])


def test_elite_and_mutation_can_be_turned_off():
    cfg = Config.with_overrides(["elite=0", "mutation_rate=0"])
    assert cfg.elite == 0 and cfg.mutation_rate == 0


def test_elite_must_leave_room_for_children():
    with pytest.raises(ValueError, match="elite"):
        Config(n_cars=20, elite=20)


def test_mutation_rate_is_a_share_from_0_to_1():
    with pytest.raises(ValueError, match="mutation_rate"):
        Config(mutation_rate=1.5)
    with pytest.raises(ValueError, match="mutation_rate"):
        Config(mutation_rate=-0.1)


def test_overrides_can_start_from_another_config():
    # Etapa 5: tocar una perilla del campeón guardado sin perder las demás.
    base = Config(pedal_activation="tanh", hidden_neurons=4)
    cfg = Config.with_overrides(["max_speed=450"], base=base)
    assert cfg.max_speed == 450.0
    assert cfg.pedal_activation == "tanh" and cfg.hidden_neurons == 4
