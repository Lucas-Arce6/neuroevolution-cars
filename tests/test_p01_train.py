"""Tests del programa de la evolución: generaciones seguidas, pausa, turbo y modo sin ventana."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pytest

import train
from autos.config import Config
from autos.evolution import PendingRace
from autos.render_evolution import BETWEEN, LEAVING_TURBO, PAUSED, RACING, TURBO, notice_for
from autos.storage import load_champion
from autos.track import Track

# Tandas cortas y pocos autos, todo en un núcleo: los tests corren rápido.
CFG = Config(n_cars=20, elite=2, race_seconds=2.0, workers=1)
TRACK = Track.from_name(CFG.track_name, CFG)
SMALL = ["--set", "n_cars=20", "--set", "elite=2", "--set", "race_seconds=2", "--set", "workers=1"]


def tick_until(session: train.Train, done, limit_seconds: float = 30.0) -> None:
    for _ in range(round(limit_seconds / CFG.dt)):
        if done():
            return
        session.tick()
    raise AssertionError("nunca pasó")


def test_when_a_generation_ends_it_stays_on_screen_and_then_its_children_start():
    session = train.Train(TRACK, CFG)
    assert session.hud().state == RACING and session.hud().generation == 1
    tick_until(session, lambda: session.evolution.history)
    hud = session.hud()
    assert hud.state == BETWEEN and hud.generation == 1  # todavía se ve la que terminó
    assert notice_for(hud)[0] == "Terminó la generación 1."
    assert session.race.done and len(hud.history) == 1
    tick_until(session, lambda: session.hud().state == RACING)
    assert session.hud().generation == 2
    assert session.race.time == 0 and session.race.cars.alive.all()


def test_pause_freezes_everything():
    session = train.Train(TRACK, CFG)
    session.tick()
    session.paused = True
    before = session.race.time
    for _ in range(30):
        session.tick()
    assert session.race.time == before
    assert session.hud().state == PAUSED


def test_turbo_runs_whole_generations_and_gives_the_same_as_watching():
    watched, quick = train.Train(TRACK, CFG), train.Train(TRACK, CFG)
    tick_until(watched, lambda: len(watched.evolution.history) == 3, limit_seconds=60)
    quick.turbo = True
    tick_until(quick, lambda: len(quick.evolution.history) == 3)
    assert quick.hud().state == TURBO
    assert quick.evolution.history == watched.evolution.history


def test_turbo_in_the_middle_of_a_race_finishes_it_first():
    session = train.Train(TRACK, CFG)
    for _ in range(30):
        session.tick()
    session.turbo = True
    tick_until(session, lambda: session.evolution.history)
    assert session.evolution.history[0].seconds == pytest.approx(CFG.race_seconds, abs=CFG.dt)
    session.turbo = False
    tick_until(session, lambda: session.hud().state == RACING)


def test_the_headless_report_lines_up_with_its_header():
    session = train.Train(TRACK, CFG)
    (stats,) = session.train(1, report_each=False)
    row = train.format_row(stats, CFG, 3.2)
    assert len(row) <= len(train.HEADER) + 2
    assert row.split()[0] == "1" and row.endswith("3.2 s")


def test_headless_writes_the_table_and_the_chart(tmp_path, capsys):
    train.main(["--headless", "--set", "generations=2", "--out", str(tmp_path), *SMALL])
    out = capsys.readouterr().out
    assert train.HEADER in out
    table = (tmp_path / "evolucion.csv").read_text(encoding="utf-8").splitlines()
    assert len(table) == 3 and table[0].startswith("generacion,")
    assert (tmp_path / "evolucion.png").stat().st_size > 10_000


def test_bad_override_exits_with_a_clear_message():
    with pytest.raises(SystemExit, match="mutation_rate"):
        train.main(["--set", "mutation_rate=mucha"])


def test_screenshot_writes_an_image(tmp_path):
    out = tmp_path / "captura.png"
    train.main(["--screenshot", str(out), "--skip", "1", "--seconds", "0.5", *SMALL])
    assert out.exists() and out.stat().st_size > 10_000


def test_if_a_core_fails_turbo_turns_off_and_the_race_goes_on(capsys):
    session = train.Train(TRACK, Config(n_cars=20, elite=2, race_seconds=2.0, workers=2))

    class Broken:
        def ready(self):
            return True

        def get(self):
            raise RuntimeError("se cayó")

    session.runner.submit = lambda brains: PendingRace([Broken()])
    session.turbo = True
    session.tick()  # larga la generación en "otros núcleos"
    session.tick()  # vuelve con el error
    assert not session.turbo and session.pending is None
    assert "se cayó" in capsys.readouterr().out
    session.tick()  # y sigue en vivo
    assert session.race.time > 0 and session.hud().state == RACING


def test_turning_turbo_off_waits_for_the_generation_running_elsewhere():
    session = train.Train(TRACK, Config(n_cars=20, elite=2, race_seconds=2.0, workers=2))
    result = train.ParallelRaces(CFG).run(session.evolution.race.brains)  # la cuenta de verdad

    class Slow:
        finished = False

        def ready(self):
            return self.finished

        def get(self):
            return result

    part = Slow()
    session.runner.submit = lambda brains: PendingRace([part])
    session.turbo = True
    session.tick()  # larga la generación 1 en "otros núcleos"
    session.turbo = False
    session.tick()
    assert session.hud().state == LEAVING_TURBO and not session.evolution.history
    part.finished = True
    session.tick()  # vuelve: se cierra la generación 1 y la 2 se ve en vivo
    assert len(session.evolution.history) == 1
    assert session.hud().state == RACING and session.hud().generation == 2


# --- Guardar el campeón (etapa 5) ----------------------------------------------------------


def test_headless_saves_the_champion(tmp_path, capsys):
    path = tmp_path / "campeon.npz"
    train.main(
        ["--headless", "--set", "generations=2", "--out", str(tmp_path), "--save", str(path)]
        + SMALL
    )
    champion = load_champion(path)
    assert champion.generation in (1, 2) and champion.cfg.n_cars == 20
    assert "Campeón" in capsys.readouterr().out


def test_each_new_champion_is_saved_and_the_panel_says_so(tmp_path):
    path = tmp_path / "campeon.npz"
    session = train.Train(TRACK, CFG, save_path=path)
    tick_until(session, lambda: session.evolution.history)
    # El mejor de la generación 1 siempre es un campeón nuevo: no había ninguno.
    assert session.hud().state == BETWEEN
    assert notice_for(session.hud())[1] == "Nuevo campeón: quedó guardado."
    assert load_champion(path).generation == 1

    session.train(3, report_each=False)  # y cada vez que aparece uno mejor, lo pisa
    assert load_champion(path).score == session.evolution.champion.score


def test_without_save_the_champion_goes_where_the_program_runs(tmp_path):
    # Corre parado en una carpeta temporal (conftest.py): el campeón de verdad no se toca.
    train.main(["--headless", "--set", "generations=1", "--out", str(tmp_path), *SMALL])
    assert load_champion(tmp_path / train.CHAMPION_PATH).cfg.race_seconds == 2.0


def test_without_a_place_to_save_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # si escribiera en checkpoints/, sería acá
    session = train.Train(TRACK, CFG)
    session.train(1, report_each=False)
    assert not any(tmp_path.iterdir())
