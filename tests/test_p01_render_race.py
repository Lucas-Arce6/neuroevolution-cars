"""Tests del dibujo de la tanda: los autos, la red del primero y que el panel no se desborde."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # dibujar sin abrir ventana

import numpy as np
import pygame
import pytest

from autos import theme
from autos.brain import PEDAL, STEER, Brains
from autos.config import Config
from autos.race import Race
from autos.render import PAD
from autos.render_race import (
    BrainDiagram,
    RaceHud,
    RaceRenderer,
    draw_race_panel,
    format_pedal,
    format_progress,
    format_steer,
    race_keys_top,
)
from autos.track import Track

CFG = Config()


@pytest.fixture(scope="module", autouse=True)
def pygame_running():
    pygame.init()
    yield
    pygame.quit()


def hud_for(race: Race, **changes) -> RaceHud:
    i = race.leader
    values = {
        "race_number": 1,
        "n_cars": len(race.cars),
        "alive": int(race.cars.alive.sum()),
        "crashed": int(race.crashed.sum()),
        "stalled": int(race.stalled.sum()),
        "time": race.time,
        "n_checkpoints": len(race.track.checkpoints),
        "leader_checkpoints": 0,
        "record": 0,
        "record_race": 1,
        "finished": False,
        "paused": False,
        "leader": i,
        "sensors": race.readings[i],
        "hidden_w": race.brains.hidden_w[i],
        "output_w": race.brains.output_w[i],
        "inputs": race.inputs[i],
        "hidden": race.hidden[i],
        "decision": race.decision[i],
    }
    values.update(changes)
    return RaceHud(**values)


def new_race(cfg: Config = CFG, n: int = 30) -> Race:
    track = Track.from_name(cfg.track_name, cfg)
    return Race(Brains.random(n, cfg, np.random.default_rng(0)), track, cfg)


def surface_for(cfg: Config = CFG) -> pygame.Surface:
    return pygame.Surface((cfg.window_width, cfg.window_height))


def test_words_for_the_numbers():
    assert format_progress(7, 30) == "7 de 30"
    assert format_progress(37, 30) == "1 vuelta y 7"
    assert format_progress(60, 30) == "2 vueltas y 0"
    assert format_steer(-0.42) == "izq. 0.42"
    assert format_steer(0.9) == "der. 0.90"
    assert format_steer(0.001) == "recto"
    assert format_pedal(0.71) == "71%"
    assert format_pedal(-0.4) == "frena 40%"


def test_the_leader_is_drawn_in_blue_on_top_of_the_others():
    race = new_race()
    surface = surface_for()
    RaceRenderer(surface, race.track, CFG).draw(race.cars, hud_for(race), show_sensors=False)
    x, y = round(race.cars.x[0]), round(race.cars.y[0])  # todos en la largada, apilados
    colors = {
        tuple(surface.get_at((x + dx, y + dy)))[:3] for dx in range(-4, 5) for dy in (-1, 0, 1)
    }
    assert theme.LEADER in colors


@pytest.mark.parametrize(
    "knobs",
    [[], ["n_rays=9"], ["n_rays=1"], ["hidden_neurons=32"], ["hidden_neurons=1"], ["n_rays=25"]],
)
def test_the_panel_never_runs_into_the_keys_or_off_the_edge(knobs):
    cfg = Config.with_overrides(knobs)
    race = new_race(cfg)
    surface = surface_for(cfg)
    surface.fill(theme.PANEL)
    # Los números más largos que pueden aparecer.
    hud = hud_for(
        race,
        race_number=999,
        n_cars=1000,
        alive=1000,
        crashed=1000,
        stalled=1000,
        leader_checkpoints=99 * 30 + 29,  # "99 vueltas y 29"
        record=99 * 30 + 29,
        record_race=999,
        decision=np.array([-0.99, -1.0]),
        time=cfg.race_seconds,
    )
    diagram = BrainDiagram(cfg, cfg.panel_width - 2 * PAD, 228)
    for finished, paused in [(False, False), (True, False), (False, True)]:
        hud.finished, hud.paused = finished, paused
        bottom = draw_race_panel(surface, hud, cfg, diagram)
        assert bottom < race_keys_top(cfg)
        # El margen derecho del panel queda limpio: ningún texto se pasa del borde.
        right = surface.subsurface((cfg.window_width - PAD + 6, 0, PAD - 6, cfg.window_height))
        assert pygame.transform.average_color(right)[:3] == pytest.approx(theme.PANEL, abs=1)


def middle_color(surface, diagram: BrainDiagram, start, end) -> tuple[int, int, int]:
    """El color en el medio de una línea de la red (corrido un poco de las otras)."""
    x = round((start[0] + end[0]) / 2)
    y = round((start[1] + end[1]) / 2)
    return tuple(surface.get_at((x, y)))[:3]


def test_positive_weights_are_blue_and_negative_ones_orange():
    cfg = Config(n_rays=1, hidden_neurons=1)  # una entrada, un asesor: pocas líneas
    brains = Brains.zeros(2, cfg)
    brains.hidden_w[0, 0, 0] = 3.0  # suma
    brains.hidden_w[1, 0, 0] = -3.0  # resta
    diagram = BrainDiagram(cfg, 284, 228)
    for car, expected in ((0, theme.POSITIVE), (1, theme.NEGATIVE)):
        surface = pygame.Surface((284, 228))
        surface.fill(theme.PANEL)
        layer = diagram.edges(brains.hidden_w[car], brains.output_w[car])
        surface.blit(layer, (0, 0))
        start = (diagram.x_in, diagram.y_in[0])
        end = (diagram.x_hidden, diagram.y_hidden[0])
        color = middle_color(surface, diagram, start, end)
        assert color == pytest.approx(expected, abs=40)


def test_stronger_weights_are_drawn_thicker():
    cfg = Config(n_rays=1, hidden_neurons=1)
    diagram = BrainDiagram(cfg, 284, 228)
    widths = []
    for weight in (0.3, 2.5):
        brains = Brains.zeros(1, cfg)
        brains.hidden_w[0, 0, 0] = weight
        layer = diagram.edges(brains.hidden_w[0], brains.output_w[0])
        x = round((diagram.x_in + diagram.x_hidden) / 2)
        column = [layer.get_at((x, y)).a for y in range(diagram.height)]
        widths.append(sum(alpha > 20 for alpha in column))
    assert widths[1] > widths[0]


def test_neurons_fill_with_the_color_of_their_sign():
    diagram = BrainDiagram(CFG, 284, 228)

    def center(dot):
        return tuple(dot.get_at((dot.get_width() // 2, dot.get_height() // 2)))[:3]

    assert center(diagram.node(1.0)) == pytest.approx(theme.POSITIVE, abs=8)
    assert center(diagram.node(-1.0)) == pytest.approx(theme.NEGATIVE, abs=8)
    assert center(diagram.node(0.0)) == pytest.approx(theme.PANEL, abs=8)  # apagada


def test_the_panel_shows_what_the_leader_decides():
    race = new_race()
    race.decision[race.leader] = [0.5, 0.25]
    hud = hud_for(race)
    assert (hud.decision[STEER], hud.decision[PEDAL]) == (0.5, 0.25)
    surface = surface_for()
    RaceRenderer(surface, race.track, CFG).draw(race.cars, hud)  # dibuja sin romperse
