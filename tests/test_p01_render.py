"""Tests del dibujo: un cuadro sin ventana, y que la lógica no dependa de Pygame."""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # dibujar sin abrir ventana

import numpy as np
import pygame
import pytest

from autos import theme
from autos.car import Cars
from autos.config import Config
from autos.render import CarSprites, DriveHud, RayMarkers, Renderer, SensorFan, format_lap_time
from autos.sensors import ray_ends, read_sensors
from autos.track import Track

CFG = Config()
PROJECT = Path(__file__).resolve().parents[1]


def make_hud(cars: Cars, track: Track) -> DriveHud:
    return DriveHud(
        speed_kmh=0.0,
        speed_fraction=0.0,
        lap=0,
        checkpoint=0,
        n_checkpoints=len(track.checkpoints),
        crashes=0,
        lap_time=0.0,
        best_lap=None,
        crashed=not cars.alive[0],
        autopilot=False,
        sensors=read_sensors(cars, track, CFG)[0],
    )


@pytest.fixture(scope="module")
def frame():
    pygame.init()
    surface = pygame.Surface((CFG.window_width, CFG.window_height))
    track = Track.from_name(CFG.track_name, CFG)
    cars = Cars.at_start(1, track)
    Renderer(surface, track, CFG).draw(cars, make_hud(cars, track), show_checkpoints=True)
    yield surface, track
    pygame.quit()


def car_between_gates(track: Track) -> Cars:
    """Un auto entre la largada y el primer checkpoint: asfalto liso a los costados."""
    cars = Cars.at_start(1, track)
    sample = CFG.checkpoint_every // 2
    cars.x[0], cars.y[0] = track.center[sample]
    cars.progress[0] = sample
    return cars


def ray_pixels(surface, point, color) -> int:
    """Cuántos píxeles de un color hay en un cuadrado de 7 × 7 alrededor de un punto."""
    x, y = round(point[0]), round(point[1])
    return sum(
        tuple(surface.get_at((x + dx, y + dy)))[:3] == color
        for dx in range(-3, 4)
        for dy in range(-3, 4)
    )


def color_at(surface, point) -> tuple[int, int, int]:
    return tuple(surface.get_at((round(point[0]), round(point[1]))))[:3]


def test_frame_draws_grass_asphalt_and_panel(frame):
    surface, track = frame
    assert color_at(surface, (4, 4)) in (theme.GRASS, theme.GRASS_STRIPE)
    # Entre la largada y el primer checkpoint, corrido 20 px de la línea central (por el medio
    # pasa el rayo de adelante): asfalto sin auto, rayos ni líneas encima.
    sample = CFG.checkpoint_every // 2
    clear = track.center[sample] + track.normal[sample] * 20
    assert color_at(surface, clear) == theme.ASPHALT
    corner = (CFG.window_width - 4, CFG.window_height - 4)
    assert color_at(surface, corner) == theme.PANEL


def test_lap_time_format():
    assert format_lap_time(83.44) == "1:23.4"
    assert format_lap_time(5.0) == "0:05.0"
    assert format_lap_time(None) == "todavía no"


def test_logic_modules_do_not_import_pygame():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import autos.config, autos.track, autos.tracks, autos.car, autos.autopilot,"
        " autos.sensors, autos.brain, autos.race, autos.evolution;"
        "assert 'pygame' not in sys.modules, 'la lógica importó pygame'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(PROJECT)], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_fonts_are_reloaded_after_pygame_restarts():
    # Una fuente cargada antes de pygame.quit() queda inservible: usarla cuelga el programa.
    pygame.init()
    before = theme.font(16)
    pygame.quit()
    pygame.init()
    after = theme.font(16)
    assert after is not before
    after.render("ok", True, theme.INK)  # se puede usar sin colgarse


def test_rays_are_drawn_from_the_car_to_the_wall_and_can_be_hidden(frame):
    surface, track = frame
    renderer = Renderer(surface, track, CFG)
    cars = car_between_gates(track)
    hud = make_hud(cars, track)
    end = ray_ends(cars, hud.sensors[None, :], CFG)[0, 0]  # el rayo de la izquierda
    middle = (np.array([cars.x[0], cars.y[0]]) + end) / 2

    renderer.draw(cars, hud, show_checkpoints=False, show_sensors=True)
    assert ray_pixels(surface, middle, theme.RAY) > 0
    renderer.draw(cars, hud, show_checkpoints=False, show_sensors=False)
    assert ray_pixels(surface, middle, theme.RAY) == 0


def test_crashed_car_shows_no_rays(frame):
    surface, track = frame
    cars = car_between_gates(track)
    cars.alive[0] = False
    hud = make_hud(cars, track)
    Renderer(surface, track, CFG).draw(cars, hud, show_checkpoints=False, show_sensors=True)
    end = track.left[CFG.checkpoint_every // 2]
    middle = (np.array([cars.x[0], cars.y[0]]) + end) / 2
    assert ray_pixels(surface, middle, theme.RAY) == 0


def fan_for(cfg: Config) -> SensorFan:
    return SensorFan(
        cfg, CarSprites(cfg, theme.LEADER), CarSprites(cfg, theme.CAR_CRASHED), RayMarkers()
    )


@pytest.mark.parametrize(
    "knobs", [["n_rays=9"], ["ray_spread=270"], ["ray_spread=360"], ["n_rays=1"], ["n_rays=25"]]
)
def test_sensor_fan_keeps_its_place_in_the_panel_with_any_knobs(frame, knobs):
    # Con abanicos que miran para atrás, el dibujo se achica en vez de pisar la lista de teclas.
    surface, _ = frame
    cfg = Config.with_overrides(knobs)
    fan = fan_for(cfg)
    assert fan.height <= fan_for(CFG).height
    fan.draw(surface, 0, 0, np.full(cfg.n_rays, 0.5), crashed=False)  # dibuja sin romperse


def test_sensor_fan_hides_numbers_that_would_overlap():
    assert fan_for(CFG).show_numbers
    assert not fan_for(Config(n_rays=25)).show_numbers  # 25 números en medio círculo se pisan
