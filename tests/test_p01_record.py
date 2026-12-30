"""Tests del grabador de GIF y video: las tomas usan el mismo dibujo y la misma simulación."""

import os
import shutil

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pygame
import pytest

import record
from autos import theme
from autos.config import Config
from champion import SHIPPED_CHAMPION

# Tandas cortas y pocos autos, todo en un núcleo: los tests corren rápido.
CFG = Config(n_cars=20, elite=2, race_seconds=3.0, workers=1)
TRACK_WIDTH = CFG.window_width - CFG.panel_width


@pytest.fixture(autouse=True)
def pygame_on():
    pygame.init()
    yield
    pygame.quit()


def test_the_hero_take_puts_both_tracks_side_by_side_without_the_panel():
    frames = list(record.hero_frames(CFG, late=2, seconds=0.5, fps=10))
    assert len(frames) == 5  # medio segundo a 10 cuadros por segundo
    assert frames[0].get_size() == (2 * TRACK_WIDTH + record.GAP, CFG.window_height)
    # La franja del medio es del color del panel, y arriba a la izquierda está la etiqueta.
    assert frames[0].get_at((TRACK_WIDTH + record.GAP // 2, 400))[:3] == theme.PANEL
    assert frames[0].get_at((record.CHIP_MARGIN + 2, record.CHIP_MARGIN + 2))[:3] == theme.PANEL


def test_the_hero_cars_move_between_frames():
    first, _, last = (pygame.image.tobytes(f, "RGB") for f in record.hero_frames(CFG, 2, 0.3, 10))
    assert first != last


def test_the_training_take_is_the_whole_window_and_jumps_generations():
    live = ((1, 0.2), (3, 0.2))
    frames = [f.copy() for f in record.training_frames(CFG, live=live, fps=10)]
    assert len(frames) == 4
    assert frames[0].get_size() == (CFG.window_width, CFG.window_height)


def test_the_champions_take_starts_both_at_the_same_time():
    pair = (SHIPPED_CHAMPION, SHIPPED_CHAMPION.with_name("parque-gen17.npz"))
    frames = list(record.champions_frames(*pair, seconds=0.5, fps=10))
    assert len(frames) == 6  # el cuadro de la largada y uno cada décima
    assert frames[0].get_width() == 2 * TRACK_WIDTH + record.GAP


def test_sizes_shrink_to_the_take_width_and_stay_even():
    assert record.scaled_size((1892, 800), 1100) == (1100, 464)
    assert record.scaled_size((1281, 801), 2000) == (1280, 800)


def test_the_ffmpeg_command_depends_on_the_file_kind(tmp_path):
    gif = record.ffmpeg_command(tmp_path / "a.gif", (100, 50), 20)
    mp4 = record.ffmpeg_command(tmp_path / "a.mp4", (100, 50), 30)
    assert "palettegen" in " ".join(gif) and "libx264" in mp4
    with pytest.raises(ValueError, match="gif"):
        record.ffmpeg_command(tmp_path / "a.webm", (100, 50), 30)


def test_an_unknown_take_says_which_ones_there_are():
    with pytest.raises(SystemExit, match="hero, training, champions"):
        record.main(["heroe"])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="hace falta ffmpeg")
@pytest.mark.parametrize("name", ["a.gif", "a.mp4"])
def test_frames_go_through_ffmpeg_into_a_file(tmp_path, name):
    take = record.Take(name, fps=10, width=200)
    frames = record.hero_frames(CFG, late=2, seconds=0.3, fps=10)
    count = record.write(frames, tmp_path / name, take, record.find_ffmpeg())
    assert count == 3 and (tmp_path / name).stat().st_size > 1_000


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="hace falta ffmpeg")
def test_if_ffmpeg_fails_it_says_so_instead_of_hanging(tmp_path):
    path = tmp_path / "a.gif"
    path.mkdir()  # una carpeta con el nombre del archivo: ffmpeg no puede escribirlo
    take = record.Take("a.gif", fps=10, width=200)
    frames = record.hero_frames(CFG, late=2, seconds=0.5, fps=10)
    with pytest.raises(RuntimeError, match="ffmpeg falló"):
        record.write(frames, path, take, record.find_ffmpeg())


def test_a_take_without_frames_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="ningún cuadro"):
        record.write(iter([]), tmp_path / "a.gif", record.HERO, "ffmpeg")


def test_the_preview_has_the_size_link_previews_ask_for_and_its_text_fits():
    image = record.preview_image(CFG, generation=2, seconds=0.2)
    assert image.get_size() == record.PREVIEW_SIZE == (1200, 630)
    # Contra el borde derecho solo hay pasto: ningún renglón se sale de la imagen.
    edge = np.array([image.get_at((1190, y))[:3] for y in range(630)])
    assert np.abs(edge - record.LAWN[0]).max() <= 1  # al achicarla, un tono puede correrse en uno
    assert theme.GRASS not in record.LAWN  # el pasto de la ventana de train.py quedó como estaba
