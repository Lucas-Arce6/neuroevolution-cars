"""Tests de la demo web: el reloj de la carrera y lo que se empaqueta para el navegador."""

import importlib.util
import os
import re
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pygame
import pytest

from autos.config import Config
from autos.storage import load_champion
from autos.track import Track
from train import Train

WEB = Path(__file__).resolve().parent.parent / "web"


def load(name: str):
    """Importa web/<name>.py (web/ no es un paquete: son programas sueltos)."""
    spec = importlib.util.spec_from_file_location(f"web_{name}", WEB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


main = load("main")
build = load("build")
DT = 1 / 60


def test_at_60_frames_per_second_each_frame_is_one_step():
    clock = main.SimClock(DT)
    assert [clock.steps(DT) for _ in range(120)] == [1] * 120


def test_a_slow_frame_catches_up_with_more_steps():
    clock = main.SimClock(DT)
    assert clock.steps(2 * DT) == 2  # la pantalla a 30 cuadros: dos pasos por cuadro
    assert clock.steps(1.5 * DT) == 1  # sobra medio paso...
    assert clock.steps(1.5 * DT) == 2  # ...que se suma al siguiente


def test_the_race_keeps_real_time_when_frames_are_slow():
    clock = main.SimClock(DT)
    steps = sum(clock.steps(1 / 25) for _ in range(25 * 45))  # 45 s a 25 cuadros por segundo
    assert steps == pytest.approx(45 * 60, abs=1)


def test_a_fast_screen_gets_frames_without_steps():
    clock = main.SimClock(DT)
    steps = [clock.steps(1 / 144) for _ in range(144)]  # un segundo en una pantalla de 144 Hz
    assert 0 in steps and sum(steps) == pytest.approx(60, abs=1)


def test_a_long_freeze_does_not_pile_up_steps_forever():
    clock = main.SimClock(DT, max_steps=3)
    assert clock.steps(5.0) == 3  # la pestaña estuvo 5 s en segundo plano
    assert clock.owed <= DT  # no quedan 297 pasos debidos para después
    assert clock.steps(DT) <= 2


def test_the_web_package_has_only_what_the_browser_runs(tmp_path):
    copied = build.stage(tmp_path / "app")
    assert "main.py" in copied and "train.py" in copied
    assert "autos/fonts/Barlow-Medium.ttf" in copied and "autos/brain.py" in copied
    assert [n for n in copied if n.startswith("champions/")] == ["champions/parque-gen17.npz"]
    assert not any(name.startswith(("tests/", "docs/", "web/")) for name in copied)
    assert not any("__pycache__" in name for name in copied)


def test_staging_again_keeps_pygbag_cache_and_drops_old_files(tmp_path):
    app = tmp_path / "app"
    (app / "build" / "web-cache").mkdir(parents=True)
    (app / "main.py").write_text("# la demo armada la vez anterior\n")
    (app / "viejo.py").write_text("ya no está en el proyecto\n")
    build.stage(app)
    assert (app / "build" / "web-cache").is_dir()
    assert not (app / "viejo.py").exists()


def test_the_web_panel_does_not_offer_esc():
    assert ["Esc"] not in [caps for caps, _ in main.WEB_KEYS]
    assert len(main.WEB_KEYS) == len(main.KEYS) - 1


def test_staging_never_empties_a_folder_that_is_not_a_demo(tmp_path):
    other = tmp_path / "mis-cosas"
    other.mkdir()
    (other / "importante.txt").write_text("no borrar\n")
    with pytest.raises(ValueError, match="no es una demo armada"):
        build.stage(other)
    assert (other / "importante.txt").exists()


# --- El auto ya entrenado ---------------------------------------------------------------------


def small_demo(**knobs):
    cfg = Config(n_cars=8, elite=2, workers=1, **knobs)
    track = Track.from_name(cfg.track_name, cfg)
    return Train(track, cfg), main.PaceCar(load_champion(main.PACE_BRAIN), track, cfg)


def test_the_trained_car_keeps_lapping_when_the_random_ones_are_out():
    session, pace = small_demo()
    while not session.race.done:
        session.tick()
        pace.follow(session.race)
        assert not pace.behind(session.race)
    assert not session.race.cars.alive.any()  # la generación 1 no llega a ningún lado
    assert pace.race.cars.alive[0]
    fresh = main.PaceCar(pace.champion, pace.track, pace.cfg)
    fresh.race.run()
    assert fresh.race.result().progress[0] / pace.track.n_samples > 4  # y él sigue los 45 s


def test_the_trained_car_starts_again_with_each_generation():
    session, pace = small_demo(race_seconds=0.5)
    first = session.race
    while session.race is first:
        session.tick()
        pace.follow(session.race)
    pace.follow(session.race)
    assert pace.race.time == pytest.approx(session.race.time)


def test_the_trained_car_catches_up_after_turbo():
    session, pace = small_demo()
    for _ in range(35):
        session.evolution.step()
    pace.follow(session.race)
    assert pace.behind(session.race)  # va de a pedazos: la pantalla no se congela
    for _ in range(4):
        pace.follow(session.race)
    assert not pace.behind(session.race)


def test_the_trained_car_does_not_change_the_evolution():
    alone, _ = small_demo(race_seconds=1.0)
    escorted, pace = small_demo(race_seconds=1.0)
    for _ in range(400):
        alone.tick()
        escorted.tick()
        pace.follow(escorted.race)
    assert len(alone.evolution.history) >= 2
    assert np.array_equal(alone.race.brains.hidden_w, escorted.race.brains.hidden_w)


def test_the_label_never_covers_the_panel():
    _, pace = small_demo()
    surface = pygame.Surface((pace.cfg.window_width, pace.cfg.window_height))
    edge = pace.cfg.window_width - pace.cfg.panel_width
    pace.race.cars.x[0], pace.race.cars.y[0] = edge - 12, 6
    pace.draw(surface)
    painted = pygame.surfarray.array3d(surface)[edge + 4 :, :, :]
    assert not painted.any()


def test_without_a_page_the_demo_speaks_english_and_nobody_presses_buttons():
    page = main.Page()
    assert page.language() == "en" and page.actions() == ""
    page.ready()  # no hay página a quién avisarle: no hace nada


# --- La página que rodea la carrera ------------------------------------------------------------


def test_the_page_and_the_race_end_up_in_one_folder(tmp_path):
    play = tmp_path / "pygbag"
    play.mkdir()
    (play / "index.html").write_text("la carrera")
    files = build.assemble(play, tmp_path / "site")
    assert {"index.html", "page.css", "page.js", "preview.png", "play/index.html"} <= set(files)
    assert "Barlow-Medium.ttf" in files
    assert build.assemble(play, tmp_path / "site") == files  # se rearma sin quejarse


def test_the_page_is_not_assembled_over_a_foreign_folder_or_without_a_race(tmp_path):
    mine = tmp_path / "mis-cosas"
    mine.mkdir()
    (mine / "index.html").write_text("no borrar")
    with pytest.raises(ValueError, match="no es una demo armada"):
        build.assemble(mine, mine)
    with pytest.raises(FileNotFoundError, match="no dejó la carrera"):
        build.assemble(tmp_path / "vacia", tmp_path / "site")
    assert (mine / "index.html").read_text() == "no borrar"


def test_the_page_says_who_made_it_and_where_the_code_is():
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in html and "Lucas Arce" in html
    assert "https://github.com/Lucas-Arce6/neuroevolution-cars" in html
    assert "https://www.linkedin.com/in/arce-lucas" in html
    for tag in ("og:title", "og:description", "og:image", "og:url"):
        assert f'property="{tag}"' in html


def test_every_button_of_the_page_does_something_in_the_demo():
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    buttons = set(re.findall(r'data-action="(.)"', html))
    assert buttons and buttons <= set(main.KEY_ACTIONS.values())


def test_the_page_fixes_the_shape_of_the_race_once_it_is_drawn():
    # pygbag mide la carrera una sola vez al arrancar. Si el juego todavía no abrió su ventana, la
    # deja cuadrada (franjas grises a los costados) hasta que alguien agranda el navegador.
    script = (build.PAGE / "page.js").read_text(encoding="utf-8")
    fit = script[script.index("function fitRace") :].split("\n}\n")[0]
    assert 'dispatchEvent(new Event("resize"))' in fit
    assert "fitRace(inside);" in script[script.index("function everyFrame") :]


def test_online_the_page_wears_the_frame_of_the_portfolio():
    # /frame.js lo publica el portfolio, en el mismo dominio: la barra de arriba y la espera. Va
    # primero, para que la barra aparezca con la página. Si no está (en la compu, o en la copia de
    # otro), queda el encabezado de siempre.
    html = (build.PAGE / "index.html").read_text(encoding="utf-8")
    project = re.search(r'property="og:url" content="https://[^/]+/([^/]+)/"', html)[1]
    body = html[html.index("<body") :]
    frame = f'<script src="/frame.js" data-project="{project}"></script>'
    assert body.splitlines()[1].strip() == frame
    script = (build.PAGE / "page.js").read_text(encoding="utf-8")
    assert 'demoFrame?.wait($("stage"), "python")' in script
    assert 'addEventListener("demo:lang", (event) => chooseLanguage(event.detail));' in script
    css = (build.PAGE / "page.css").read_text(encoding="utf-8")
    assert "[data-framed] .links," in css and "[data-framed] .loading" in css


def test_the_language_button_speaks_to_the_demo():
    script = (build.PAGE / "page.js").read_text(encoding="utf-8")
    sent = re.search(r'press\(next === "es" \? "(.)" : "(.)"\)', script)
    assert [main.LANGUAGE_ACTIONS[letter] for letter in sent.groups()] == ["es", "en"]
    assert not set(main.LANGUAGE_ACTIONS) & set(main.KEY_ACTIONS.values())
