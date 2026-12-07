"""Tests del dibujo del examen: la trazada sobre el asfalto y que el panel entre siempre."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # dibujar sin abrir ventana

import numpy as np
import pygame
import pytest

import champion as program
from autos import theme
from autos.brain import Brains
from autos.config import Config
from autos.render import PAD
from autos.render_exam import (
    CRASH_RING,
    CRASHED,
    DIAGRAM_HEIGHT,
    FINISHED,
    PAUSED,
    RUNNING,
    STALLED,
    ExamRenderer,
    draw_exam_panel,
    exam_keys_top,
    pedal_in_words,
)
from autos.render_race import BrainDiagram
from autos.storage import Champion

CFG = Config()


@pytest.fixture(scope="module", autouse=True)
def pygame_running():
    pygame.init()
    yield
    pygame.quit()


def an_exam(cfg: Config = CFG) -> program.Exam:
    brains = Brains.random(1, cfg, np.random.default_rng(0))
    champion = Champion(brains, cfg, generation=3, score=2.5, best_lap=9.1)
    return program.Exam(champion, cfg, "costanera")


def near(image: pygame.Surface, xy, color, reach: int = 2) -> bool:
    """¿Hay un píxel de este color (con tolerancia, por el suavizado) cerca de xy?"""
    x0, y0 = round(xy[0]), round(xy[1])
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            pixel = image.get_at((x0 + dx, y0 + dy))[:3]
            if all(abs(a - b) <= 6 for a, b in zip(pixel, color, strict=True)):
                return True
    return False


def test_pedals_in_words():
    assert pedal_in_words("tanh") == "con freno (tanh)"
    assert pedal_in_words("sigmoid") == "sin freno (sigmoide)"


def test_the_trail_is_painted_where_the_car_went_and_cleared_when_it_starts_again():
    exam = an_exam()
    trail = program.Trail()
    start = np.array(exam.track.start_pose()[:2])
    forward = exam.track.tangent[0]
    gas = [start + forward * d for d in (10, 20, 30)]
    brake = [start + forward * d for d in (40, 50, 60)]
    for point in gas:
        trail.add(*point, braking=False)
    for point in brake:
        trail.add(*point, braking=True)
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    renderer = ExamRenderer(surface, exam.track, CFG)
    renderer.paint_trail(trail)
    assert near(renderer.background, start + forward * 15, theme.TRAIL_GAS)
    assert near(renderer.background, start + forward * 55, theme.TRAIL_BRAKE)

    renderer.paint_trail(program.Trail())  # largó de nuevo: la pista vuelve a estar limpia
    assert not near(renderer.background, start + forward * 15, theme.TRAIL_GAS)


@pytest.mark.parametrize(
    "knobs", [[], ["n_rays=9"], ["hidden_neurons=32"], ["hidden_neurons=1"], ["n_rays=25"]]
)
def test_the_panel_never_runs_into_the_keys_or_off_the_edge(knobs):
    cfg = Config.with_overrides(knobs)
    exam = an_exam(cfg)
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    diagram = BrainDiagram(cfg, cfg.panel_width - 2 * PAD, DIAGRAM_HEIGHT)
    for state in (RUNNING, PAUSED, CRASHED, STALLED, FINISHED):
        hud = exam.hud()
        # Los textos más largos que pueden aparecer.
        hud.state, hud.generation, hud.laps, hud.home_score = state, 1000, 99.9, 99.9
        hud.time, hud.best_lap, hud.speed_kmh = 599.9, 599.9, 999
        hud.pedal_activation = "sigmoid"
        bottom = draw_exam_panel(surface, hud, cfg, diagram)
        assert bottom < exam_keys_top(cfg)
        right = surface.subsurface((cfg.window_width - PAD + 6, 0, PAD - 6, cfg.window_height))
        assert pygame.transform.average_color(right)[:3] == pytest.approx(theme.PANEL, abs=1)


def test_a_red_ring_marks_where_it_crashed():
    exam = an_exam()
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    renderer = ExamRenderer(surface, exam.track, CFG)
    cars = exam.race.cars
    ring_edge = (cars.x[0] + CRASH_RING + 1, cars.y[0])
    hud = exam.hud()
    renderer.draw(cars, hud, exam.trail)
    assert not near(surface, ring_edge, theme.ALERT)
    hud.state = CRASHED
    renderer.draw(cars, hud, exam.trail)
    assert near(surface, ring_edge, theme.ALERT)
