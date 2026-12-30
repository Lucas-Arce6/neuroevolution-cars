"""Tests de la demo web: el reloj de la carrera, elegir una generación, lo que Python le cuenta a la
página y lo que se empaqueta para el navegador. La página, en test_p01_page.py."""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pygame
import pytest

from autos import theme
from autos.config import Config
from autos.race import Race
from autos.render import STRIPE_WIDTH
from autos.storage import load_champion
from autos.track import Track
from train import Train

WEB = Path(__file__).resolve().parent.parent / "web"
sys.path.insert(0, str(WEB))  # main.py importa a su vecino, tape.py

import tape

import record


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
    assert {"main.py", "train.py", "tape.py", "training.json"} <= set(copied)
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


# --- El cuaderno del entrenamiento ------------------------------------------------------------


@pytest.fixture(scope="module")
def notes():
    return tape.read()


@pytest.fixture(scope="module")
def course():
    cfg = Config(workers=1)
    return Track.from_name(cfg.track_name, cfg), cfg


def test_the_tape_tells_the_numbers_of_the_readme(notes, course):
    track, cfg = course
    assert notes.shape == (cfg.generations, cfg.n_cars)
    lapped = (notes >= track.n_samples).sum(axis=1)
    assert lapped[0] == 0 and lapped[19] == 155
    assert json.loads(tape.TAPE.read_text(encoding="utf-8"))["lap"] == track.n_samples


@pytest.mark.parametrize("generation", [1, 20])
def test_a_generation_from_the_tape_drives_like_it_did_in_the_training(notes, course, generation):
    # Solo con los puntajes anotados nacen los mismos cerebros: corren igual. Con los 30 primeros
    # alcanza. Se perdona alguno: en otra compu, la última cifra de una cuenta puede cambiar un choque.
    track, cfg = course
    brains = tape.evolution_at(generation, notes, track, cfg).race.brains
    race = Race(brains.select(np.arange(30)), track, cfg)
    race.run()
    same = race.result().progress == notes[generation - 1][:30]
    assert same.sum() >= 27


def test_the_tape_follows_the_same_evolution(notes, course):
    # Armar la 3 es lo mismo que armar la 2 y cerrarla con sus puntajes: el sorteo sigue donde estaba.
    track, cfg = course
    second, third = (tape.evolution_at(g, notes, track, cfg) for g in (2, 3))
    result = second.race.result()
    result.progress = notes[1]
    second.close_generation(result)
    assert second.generation == third.generation == 3
    assert np.array_equal(second.race.brains.output_w, third.race.brains.output_w)


@pytest.mark.parametrize("generation", [0, 32])
def test_there_is_no_generation_outside_the_tape(notes, course, generation):
    with pytest.raises(ValueError, match="no hay generación"):
        tape.evolution_at(generation, notes, *course)


# --- La demo y la página, por teléfono ----------------------------------------------------------


@pytest.fixture
def play():
    """La demo con una página de mentira. `play(segundos, "pedidos")` devuelve esa página."""
    cfg = Config(workers=1)
    window = SimpleNamespace()
    screen = pygame.Surface((cfg.window_width - cfg.panel_width, cfg.window_height))
    pygame.display.init()
    pygame.display.set_mode(screen.get_size())
    demo = main.Demo(pygame.display.get_surface(), cfg, main.Page(window))

    def run(seconds: float = 0.0, actions: str = ""):
        window.demoActions = actions
        for _ in range(max(1, round(seconds / DT))):
            demo.frame(DT)
        told = {name: json.loads(getattr(window, name)) for name in main_told}
        return SimpleNamespace(demo=demo, window=window, **told)

    main_told = ("demoState", "demoBrain", "demoProgress")
    yield run
    theme.GRASS, theme.GRASS_STRIPE = GRASS


GRASS = theme.GRASS, theme.GRASS_STRIPE


def test_the_demo_tells_the_page_how_the_race_goes(play):
    seen = play(1.0)
    state = seen.demoState
    assert seen.window.demoReady is True and seen.window.demoActions == ""
    assert (state["generation"], state["time"], state["over"]) == (1, 1.0, False)
    assert state["alive"] == int(seen.demo.session.race.cars.alive.sum())
    assert [len(state[name]) for name in ("inputs", "hidden", "decision", "pace")] == [6, 8, 2, 2]
    assert np.array(seen.demoBrain["hidden"]).shape == (8, 6)
    assert np.array(seen.demoBrain["output"]).shape == (2, 8)
    assert len(seen.demoProgress["progress"]) == 200


def test_the_page_can_ask_for_any_generation(play):
    seen = play(0.5, "20")
    assert seen.demoState["generation"] == seen.demoProgress["generation"] == 20
    assert seen.demoState["time"] == 0.5 and seen.demoState["alive"] > 150
    assert play(0.1, "1").demoState["generation"] == 1
    assert play(0.1, "0 99 -3 hola").demoState["generation"] == 1  # lo que no existe, no hace nada


def test_a_generation_born_in_this_visit_can_be_seen_again(play, notes):
    # Después de la última anotada, la evolución sigue: de esas se guardan los cerebros.
    demo = play(0.1, "30").demo
    last = len(notes)
    for generation in (last + 1, last + 2):
        result = demo.session.race.result()
        result.progress = notes[-1]
        demo.session.close_generation(result)
        assert play(0.1).demoState["generation"] == generation
    born = demo.session.race.brains
    assert play(0.1, "5").demoState["generation"] == 5
    assert play(0.1, str(last + 2)).demoState["generation"] == last + 2
    assert demo.session.race.brains is born


def test_the_children_of_a_generation_born_here_are_always_the_same(play, notes):
    # Con los cerebros solos no alcanza: el sorteo también tiene que volver a donde estaba.
    demo = play(0.1, "30").demo
    last = len(notes)

    def close():
        result = demo.session.race.result()
        result.progress = notes[-1]
        demo.session.close_generation(result)
        play(0.1)
        return demo.session.race.brains.output_w

    close()
    close()
    children = close()  # la 33
    assert play(0.1, str(last + 2)).demoState["generation"] == last + 2
    assert np.array_equal(close(), children)


def test_after_a_generation_of_the_tape_comes_the_next_one_of_the_tape(play, notes, course):
    # Aunque en esta compu algún auto llegue a otro lado (acá, todos: recién largan).
    demo = play(0.1, "20").demo
    stats = demo.session.close_generation()
    assert stats.lapped == 155
    expected = tape.evolution_at(21, notes, *course).race.brains
    assert np.array_equal(demo.session.race.brains.output_w, expected.output_w)


def test_pause_stops_the_clock_and_sensors_come_and_go(play):
    before = play(0.5)
    paused = play(0.5, "pause").demoState
    assert paused["paused"] and paused["time"] == before.demoState["time"] and paused["sensors"]
    assert not play(0.1, "pause sensors").demoState["sensors"]


def test_when_everybody_is_out_the_page_gets_the_last_word(play):
    # El último aviso trae hasta dónde llegó cada uno: con eso la página cambia la columna anotada.
    seen = play(0.1)
    race = seen.demo.session.race
    while not race.done:
        race.step()
    seen = play(DT)
    assert seen.demoState["over"] and seen.demoProgress["over"]
    assert seen.demoProgress["progress"] == race.result().progress.tolist()
    assert seen.demoState["generation"] == 1  # hasta que larguen los hijos, sigue siendo la 1
    assert play(DT, "pause").demoState["generation"] == 1  # y en pausa también


def test_the_track_is_painted_on_the_color_of_the_page(play):
    css = (build.PAGE / "page.css").read_text(encoding="utf-8")
    assert record.LAWN == (main.LAWN, main.LAWN_STRIPE)  # la imagen que se comparte, igual
    for name, color in {"--room": main.LAWN, "--stripe": main.LAWN_STRIPE}.items():
        assert f"{name}: #{bytes(color).hex()};" in css
    screen = play(DT).demo.screen
    assert tuple(screen.get_at((10, 10)))[:3] == main.LAWN
    assert tuple(screen.get_at((STRIPE_WIDTH + 10, 10)))[:3] == main.LAWN_STRIPE


def test_without_a_page_nobody_presses_buttons():
    page = main.Page()
    assert page.actions() == []
    page.tell("demoState", {})  # no hay página a quién contarle: no hace nada
    page.ready()


# --- La página que rodea la carrera ------------------------------------------------------------


def test_the_page_and_the_race_end_up_in_one_folder(tmp_path):
    play = tmp_path / "pygbag"
    play.mkdir()
    (play / "index.html").write_text("la carrera")
    files = build.assemble(play, tmp_path / "site")
    assert {"index.html", "page.css", "page.js", "preview.png", "play/index.html"} <= set(files)
    assert {"fonts/Barlow-Medium.ttf", "fonts/Archivo.woff2", "training.json"} <= set(files)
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
