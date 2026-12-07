"""Tests de la tipografía: Barlow viene con el proyecto y ocupa el renglón de siempre."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pygame
import pytest

from autos import theme


@pytest.fixture(autouse=True)
def pygame_on():
    pygame.init()
    yield
    pygame.quit()


def test_the_font_comes_with_the_project_and_its_license():
    assert theme.FONT_FILE.exists()
    assert (theme.FONT_FILE.parent / "OFL.txt").exists()


@pytest.mark.parametrize("size", [14, 16, 26, 44])
def test_a_line_is_as_tall_as_the_font_size(size):
    """El panel está medido con renglones del alto del tamaño de la letra (como Bahnschrift)."""
    font = theme.font(size)
    assert font.get_height() == size
    assert font.size("Generación 13")[1] == size
    assert font.render("Generación 13", True, theme.INK).get_height() == size
    assert font.render("vel. 1.00", True, theme.INK, theme.PANEL).get_height() == size
    assert 0.75 * size <= font.get_ascent() <= 0.85 * size  # la base, a 0.8 del renglón


def test_nothing_of_the_letters_is_cut():
    """Lo que se recorta es aire: la mayúscula más alta y la g más baja siguen enteras."""
    font = theme.font(44)
    image = font.render("Hg", True, theme.INK)
    box = image.get_bounding_rect()
    assert box.top > 0 and box.bottom <= image.get_height()


def test_an_accented_capital_keeps_its_accent():
    font = theme.font(44)
    plain = font.render("A", True, theme.INK)
    accented = font.render("Á", True, theme.INK)
    assert accented.get_height() > plain.get_height()  # no se recortó el aire de la tilde
    assert accented.get_bounding_rect().top >= 0


def test_an_empty_text_does_not_break():
    assert theme.font(16).render("", True, theme.INK).get_width() <= 1


def test_fonts_are_loaded_again_after_pygame_quits():
    first = theme.font(16)
    pygame.quit()
    pygame.init()
    assert theme.font(16) is not first
    assert theme.font(16).render("ok", True, theme.INK).get_width() > 0


def test_the_same_text_is_drawn_once_and_reused():
    font = theme.font(16)
    first = font.render("En carrera", True, theme.INK, theme.PANEL)
    assert font.render("En carrera", True, theme.INK, theme.PANEL) is first
    # Otro color u otro fondo es otro dibujo.
    assert font.render("En carrera", True, theme.INK_SOFT, theme.PANEL) is not first
    assert font.render("En carrera", True, theme.INK) is not first


def test_the_memory_of_texts_does_not_grow_forever():
    font = theme.font(16)
    for number in range(theme.TEXT_MEMORY * 3):
        font.render(f"{number}", True, theme.INK, theme.PANEL)
    assert len(font._images) <= theme.TEXT_MEMORY
