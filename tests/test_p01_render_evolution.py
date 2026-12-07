"""Tests del dibujo de la evolución: el gráfico de las generaciones y que el panel entre."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # dibujar sin abrir ventana

import math

import numpy as np
import pygame
import pytest

from autos import theme
from autos.brain import Brains
from autos.config import Config
from autos.evolution import GenerationStats
from autos.race import Race
from autos.render import PAD
from autos.render_evolution import (
    BETWEEN,
    CHART_HEIGHT,
    DIAGRAM_HEIGHT,
    LEAVING_TURBO,
    PAUSED,
    RACING,
    TURBO,
    EvolutionHud,
    EvolutionRenderer,
    ScoreChart,
    draw_evolution_panel,
    evolution_keys_top,
    format_laps,
    notice_for,
)
from autos.render_race import BrainDiagram
from autos.track import Track

CFG = Config()
WIDTH = CFG.panel_width - 2 * PAD


@pytest.fixture(scope="module", autouse=True)
def pygame_running():
    pygame.init()
    yield
    pygame.quit()


def history_of(best: list[float], mean: list[float] | None = None) -> list[GenerationStats]:
    mean = mean if mean is not None else [b / 3 for b in best]
    return [
        GenerationStats(
            generation=g + 1,
            best=b,
            mean=m,
            best_lap=9.0 if b >= 1 else math.inf,
            lapped=10,
            crashed=5,
            stalled=1,
            seconds=45.0,
        )
        for g, (b, m) in enumerate(zip(best, mean, strict=True))
    ]


def hud_for(race: Race, **changes) -> EvolutionHud:
    i = race.leader
    values = {
        "generation": 1,
        "n_cars": len(race.cars),
        "alive": int(race.cars.alive.sum()),
        "crashed": 0,
        "stalled": 0,
        "time": race.time,
        "history": [],
        "state": RACING,
        "workers": 6,
        "leader": i,
        "sensors": race.readings[i],
        "hidden_w": race.brains.hidden_w[i],
        "output_w": race.brains.output_w[i],
        "inputs": race.inputs[i],
        "hidden": race.hidden[i],
        "decision": race.decision[i],
    }
    values.update(changes)
    return EvolutionHud(**values)


def new_race(cfg: Config = CFG, n: int = 20) -> Race:
    track = Track.from_name(cfg.track_name, cfg)
    return Race(Brains.random(n, cfg, np.random.default_rng(0)), track, cfg)


def has_color_near(image: pygame.Surface, x: float, y: float, color, reach: int = 2) -> bool:
    """¿Hay un píxel de este color (con 3 de tolerancia, por el suavizado) cerca de (x, y)?"""
    return any(
        np.abs(np.subtract(tuple(image.get_at((round(x) + dx, round(y) + dy)))[:3], color)).max()
        <= 3
        for dx in range(-reach, reach + 1)
        for dy in range(-reach, reach + 1)
    )


def test_laps_in_words():
    assert format_laps(2.44) == "2.4 vueltas"
    assert format_laps(1.0) == "1 vuelta"
    assert format_laps(0.04) == "0 vueltas"


def test_the_axis_reaches_past_the_best_with_few_gridlines():
    chart = ScoreChart(WIDTH, CHART_HEIGHT)
    assert chart.scale([]) == (1, 1)  # sin historial: de 0 a 1 vuelta
    assert chart.scale(history_of([0.4, 0.8])) == (1, 1)
    assert chart.scale(history_of([3.2])) == (4, 1)
    assert chart.scale(history_of([5.18])) == (6, 2)  # 0, 2, 4, 6
    assert chart.scale(history_of([11.0])) == (12, 3)


def test_the_best_is_a_blue_line_above_the_gray_average():
    chart = ScoreChart(WIDTH, CHART_HEIGHT)
    history = history_of([0.8, 4.9, 5.0, 5.1], [0.04, 0.3, 1.1, 2.4])
    image = chart.image(history)
    best = chart.points(history, [s.best for s in history])
    mean = chart.points(history, [s.mean for s in history])
    assert (best[:, 1] < mean[:, 1]).all()  # más arriba en la pantalla = más vueltas
    middle = (best[1] + best[2]) / 2
    assert has_color_near(image, *middle, theme.LEADER)
    middle = (mean[1] + mean[2]) / 2
    assert has_color_near(image, *middle, theme.AVERAGE)
    # Las curvas llegan del primer al último lugar del eje.
    assert best[0, 0] == chart.plot_left and best[-1, 0] == chart.plot_right


def test_the_chart_is_redrawn_only_when_a_generation_ends():
    chart = ScoreChart(WIDTH, CHART_HEIGHT)
    history = history_of([1.0, 2.0])
    first = chart.image(history)
    assert chart.image(list(history)) is first
    assert chart.image(history_of([1.0, 2.0, 3.0])) is not first


def test_the_chart_works_with_zero_one_or_many_generations():
    chart = ScoreChart(WIDTH, CHART_HEIGHT)
    for history in ([], history_of([0.5]), history_of(list(np.linspace(0.1, 9.0, 300)))):
        assert chart.image(history).get_size() == (WIDTH, CHART_HEIGHT)


@pytest.mark.parametrize(
    "knobs", [[], ["n_rays=9"], ["hidden_neurons=32"], ["hidden_neurons=1"], ["n_rays=25"]]
)
def test_the_panel_never_runs_into_the_keys_or_off_the_edge(knobs):
    cfg = Config.with_overrides(knobs)
    race = new_race(cfg)
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    diagram = BrainDiagram(cfg, WIDTH, DIAGRAM_HEIGHT)
    chart = ScoreChart(WIDTH, CHART_HEIGHT)
    # Los números más largos que pueden aparecer.
    long_history = history_of([99.9] * 999)
    for state in (RACING, BETWEEN, PAUSED, TURBO, LEAVING_TURBO):
        hud = hud_for(
            race,
            generation=1000,
            n_cars=1000,
            alive=1000,
            crashed=1000,
            stalled=1000,
            time=cfg.race_seconds,
            history=long_history,
            state=state,
            workers=12,
            decision=np.array([-0.99, -1.0]),
            new_champion=True,
        )
        bottom = draw_evolution_panel(surface, hud, cfg, diagram, chart)
        assert bottom < evolution_keys_top(cfg)
        right = surface.subsurface((cfg.window_width - PAD + 6, 0, PAD - 6, cfg.window_height))
        assert pygame.transform.average_color(right)[:3] == pytest.approx(theme.PANEL, abs=1)


def test_in_turbo_the_track_is_covered():
    race = new_race()
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    renderer = EvolutionRenderer(surface, race.track, CFG)
    renderer.draw(race.cars, hud_for(race))
    grass = pygame.transform.average_color(surface, (0, 0, 60, 60))[:3]
    renderer.draw(race.cars, hud_for(race, state=TURBO))
    veiled = pygame.transform.average_color(surface, (0, 0, 60, 60))[:3]
    assert sum(veiled) > sum(grass) + 150  # el pasto queda tapado por un velo claro


def test_between_generations_the_notice_says_if_a_new_champion_was_saved():
    race = new_race()
    same = notice_for(hud_for(race, state=BETWEEN, generation=7))
    new = notice_for(hud_for(race, state=BETWEEN, generation=7, new_champion=True))
    assert same == ("Terminó la generación 7.", "Ya largan sus hijos.")
    assert new == ("Terminó la generación 7.", "Nuevo campeón: quedó guardado.")
