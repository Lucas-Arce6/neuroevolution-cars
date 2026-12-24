"""Tests del idioma de la ventana: en inglés no queda ningún cartel en castellano."""

import os
import string

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pygame
import pytest

from autos import lang, theme
from autos.config import Config
from autos.render_evolution import BETWEEN, LEAVING_TURBO, PAUSED, RACING, TURBO, EvolutionRenderer
from autos.track import Track
from train import Train

SAME = {"T", "V", "C", "Esc", "turbo", "checkpoints"}  # se escriben igual en los dos idiomas


@pytest.fixture(autouse=True)
def window():
    pygame.init()
    pygame.display.set_mode((64, 64))
    yield
    lang.use("es")
    pygame.quit()


def texts_on_screen(language: str, monkeypatch) -> list[str]:
    """Todo lo que escribe la ventana de la evolución, en todos sus estados."""
    lang.use(language)
    written = []
    original = theme.Font.render

    def spy(self, text, *args, **kwargs):
        written.append(text)
        return original(self, text, *args, **kwargs)

    monkeypatch.setattr(theme.Font, "render", spy)
    cfg = Config(n_cars=6, elite=1, race_seconds=1.0, workers=1)
    track = Track.from_name(cfg.track_name, cfg)
    session = Train(track, cfg)
    renderer = EvolutionRenderer(pygame.Surface((cfg.window_width, cfg.window_height)), track, cfg)
    renderer.draw(session.race.cars, session.hud())  # sin historia: el gráfico vacío
    session.train(2, report_each=False)
    for state in (RACING, BETWEEN, PAUSED, TURBO, LEAVING_TURBO):
        for champion in (True, False):
            for workers in (1, 6):
                hud = session.hud()
                hud.state, hud.new_champion, hud.workers = state, champion, workers
                for steer, pedal in ((-0.4, -0.3), (0.0, 0.5), (0.4, 1.0)):
                    hud.decision = hud.decision * 0 + [steer, pedal]
                    renderer.draw(session.race.cars, hud)
    monkeypatch.setattr(theme.Font, "render", original)
    return written


def words(text: str) -> bool:
    return any(c in string.ascii_letters for c in text)


def test_in_english_nothing_stays_in_spanish(monkeypatch):
    spanish = {t for t in texts_on_screen("es", monkeypatch) if words(t)}
    english = {t for t in texts_on_screen("en", monkeypatch) if words(t)}
    assert english & spanish <= SAME


def test_spanish_is_the_default_and_numbers_fill_in():
    assert lang.current() == "es"
    assert lang.tr("Generación {n}", n=7) == "Generación 7"
    lang.use("en")
    assert lang.tr("Generación {n}", n=7) == "Generation 7"
    assert lang.tr("un cartel nuevo sin traducir") == "un cartel nuevo sin traducir"


def test_an_unknown_language_is_rejected():
    with pytest.raises(ValueError, match="no es un idioma"):
        lang.use("fr")
    assert lang.current() == "es"


def test_both_versions_of_a_phrase_take_the_same_numbers():
    def holes(text: str) -> set[str]:
        return {name for _, name, _, _ in string.Formatter().parse(text) if name}

    for spanish, english in lang.EN.items():
        assert holes(spanish) == holes(english), spanish
