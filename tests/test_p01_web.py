"""Tests de la demo web: el reloj de la carrera y lo que se empaqueta para el navegador."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pytest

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
    assert not any(name.startswith(("tests/", "docs/", "champions/")) for name in copied)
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
