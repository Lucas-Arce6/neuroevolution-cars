"""Tests del examen del campeón: cargarlo, largarlo solo en cualquier pista y contar cómo le fue."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import numpy as np
import pytest

import champion as program
from autos.brain import PEDAL, STEER, Brains
from autos.config import Config
from autos.race import Race
from autos.render_exam import CRASHED, FINISHED, PAUSED, RUNNING, STALLED, notice_for
from autos.storage import Champion, load_champion, save_champion
from autos.track import Track
from autos.tracks import TRACKS

CFG = Config(race_seconds=12.0)


def hand_made(cfg: Config = CFG, pedal_bias: float = 0.0) -> Brains:
    """El cerebro de 3 números de la etapa 3: dobla hacia donde hay más lugar, pedal al 50%."""
    brains = Brains.zeros(1, cfg)
    brains.hidden_w[0, 0, 1] = -3.0  # rayo -45°
    brains.hidden_w[0, 0, 3] = 3.0  # rayo +45°
    brains.output_w[0, STEER, 0] = 3.0
    brains.output_b[0, PEDAL] = pedal_bias
    return brains


def a_champion(brains: Brains | None = None, cfg: Config = CFG) -> Champion:
    """Un campeón "entrenado" en el Parque: su puntaje es el que hace ahí."""
    brains = brains if brains is not None else hand_made(cfg)
    race = Race(brains, Track.from_name("parque", cfg), cfg)
    race.run()
    result = race.result()
    laps = float(result.progress[0] / race.track.n_samples)
    return Champion(brains, cfg, generation=7, score=laps, best_lap=float(result.best_lap[0]))


@pytest.fixture
def saved(tmp_path):
    path = tmp_path / "campeon.npz"
    save_champion(path, a_champion())
    return path


def tick_until(exam: program.Exam, done, limit_seconds: float = 60.0) -> None:
    for _ in range(round(limit_seconds / CFG.dt)):
        if done():
            return
        exam.tick()
    raise AssertionError("nunca pasó")


# --- El examen sin ventana -----------------------------------------------------------------


def test_on_its_own_track_the_champion_repeats_its_score_exactly():
    champion = a_champion()
    result = program.run_exam(champion, champion.cfg, "parque")
    assert result.laps == champion.score
    assert not result.crashed and not result.stalled


def test_the_exam_works_on_every_track():
    champion = a_champion()
    for name in TRACKS:
        result = program.run_exam(champion, champion.cfg, name)
        assert result.track_name == name and result.laps > 0


def test_how_it_ended_in_words():
    ended = program.ExamResult
    assert program.how_it_ended(ended("parque", 4.8, 9.2, False, False, 45.0)) == "llegó al final"
    assert (
        program.how_it_ended(ended("parque", 1.3, 9.6, True, False, 11.7)) == "chocó a los 11.7 s"
    )
    assert (
        program.how_it_ended(ended("parque", 0.0, np.inf, False, True, 5.0))
        == "lo sacó el comisario a los 5.0 s"
    )


def test_headless_prints_the_exam_on_every_track(saved, capsys):
    program.main(["--brain", str(saved), "--headless"])
    out = capsys.readouterr().out
    assert program.HEADER in out
    assert "generación 7" in out
    for name in TRACKS:
        assert name.capitalize() in out
    assert "donde aprendió" in out


def test_knobs_on_top_of_the_champions_own(saved, capsys):
    program.main(["--brain", str(saved), "--headless", "--set", "race_seconds=3"])
    assert "3 s" in capsys.readouterr().out  # la tanda del examen duró 3 segundos


def test_without_a_saved_champion_it_says_how_to_make_one(tmp_path):
    with pytest.raises(SystemExit, match="train.py --headless"):
        program.main(["--brain", str(tmp_path / "no_hay.npz"), "--headless"])


def test_without_training_first_it_uses_the_champion_that_comes_with_the_repo(capsys):
    """Recién clonado el repo no hay checkpoints/: el examen usa el campeón que viene incluido."""
    assert not program.CHAMPION_PATH.exists()  # cada test corre en una carpeta vacía
    program.main(["--headless", "--set", "race_seconds=3"])
    out = capsys.readouterr().out
    assert "parque-gen29.npz" in out and "generación 29" in out


def test_the_champions_that_come_with_the_repo_load_and_are_the_documented_ones():
    for name, generation in (("parque-gen29.npz", 29), ("parque-gen17.npz", 17)):
        champion = load_champion(program.SHIPPED_CHAMPION.parent / name)
        assert champion.generation == generation
        assert champion.cfg.track_name == "parque" and champion.cfg.seed == 0


def test_a_brain_cannot_get_more_eyes_than_it_learned_with(saved):
    with pytest.raises(SystemExit, match="n_rays"):
        program.main(["--brain", str(saved), "--headless", "--set", "n_rays=7"])


def test_an_unknown_track_lists_the_options(saved):
    with pytest.raises(SystemExit, match="costanera"):
        program.main(["--brain", str(saved), "--track", "monza"])


# --- El examen en la ventana ---------------------------------------------------------------


def test_the_window_exam_ends_like_the_headless_one():
    champion = a_champion()
    exam = program.Exam(champion, champion.cfg, "costanera")
    assert exam.hud().state == RUNNING and exam.hud().track_name == "costanera"
    tick_until(exam, lambda: exam.race.done)
    quick = program.run_exam(champion, champion.cfg, "costanera")
    assert exam.hud().laps == quick.laps and exam.race.time == quick.time
    assert exam.hud().best_lap == quick.best_lap
    assert exam.hud().state == (CRASHED if quick.crashed else FINISHED)
    # Y terminó exactamente en el mismo lugar que una tanda corrida de una.
    alone = Race(champion.brains, Track.from_name("costanera", CFG), CFG)
    alone.run()
    assert (exam.race.cars.x[0], exam.race.cars.y[0]) == (alone.cars.x[0], alone.cars.y[0])


def test_a_saved_and_loaded_champion_passes_the_exam_exactly_the_same(tmp_path):
    original = a_champion()
    path = tmp_path / "campeon.npz"
    save_champion(path, original)
    loaded = load_champion(path)
    for name in TRACKS:
        assert program.run_exam(loaded, loaded.cfg, name) == program.run_exam(
            original, original.cfg, name
        )


def test_the_brain_cannot_change_its_pedal_and_the_track_goes_with_track(saved):
    with pytest.raises(SystemExit, match="pedal_activation"):
        program.main(["--brain", str(saved), "--headless", "--set", "pedal_activation=tanh"])
    with pytest.raises(SystemExit, match="--track"):
        program.main(["--brain", str(saved), "--headless", "--set", "track_name=costanera"])


def test_a_knob_different_from_the_champions_is_pointed_out(saved, capsys):
    program.main(["--brain", str(saved), "--headless", "--set", "max_speed=400"])
    assert "aprendió con max_speed=320.0; en este examen, 400.0" in capsys.readouterr().out


def test_r_starts_again_and_p_changes_track():
    champion = a_champion()
    exam = program.Exam(champion, champion.cfg, "costanera")
    for _ in range(60):
        exam.tick()
    exam.start()  # R
    assert exam.race.time == 0 and len(exam.trail) == 0 and exam.track_name == "costanera"
    exam.next_track()  # P
    assert exam.track_name == "parque" and exam.hud().home
    exam.next_track()
    assert exam.track_name == "costanera" and not exam.hud().home


def test_pause_freezes_the_exam():
    exam = program.Exam(a_champion(), CFG, "parque")
    exam.paused = True
    exam.tick()
    assert exam.race.time == 0 and exam.hud().state == PAUSED


def test_each_point_of_the_trail_carries_the_pedal_used_to_get_there():
    # Un cerebro al azar con tanh, que a veces frena y a veces no: cada punto de la trazada
    # tiene que llevar el pedal de ese mismo tic (el que decidió en el tic anterior).
    tanh = Config(race_seconds=12.0, pedal_activation="tanh")
    brains = Brains.random(1, tanh, np.random.default_rng(6))
    exam = program.Exam(a_champion(brains, tanh), tanh, "parque")
    twin = Race(brains, Track.from_name("parque", tanh), tanh)
    used = []
    for _ in range(240):
        exam.tick()
        if twin.done:
            break
        used.append(twin.decision[0, PEDAL] < 0)
        twin.step()
    assert list(exam.trail.braking) == used
    assert 0 < sum(used) < len(used)  # este cerebro frena a ratos: el test dice algo


def test_the_trail_marks_where_it_brakes():
    tanh = Config(race_seconds=12.0, pedal_activation="tanh")
    # Pedal con tanh y un sesgo bien negativo: frena siempre (y nunca arranca).
    braker = a_champion(hand_made(tanh, pedal_bias=-5.0), tanh)
    exam = program.Exam(braker, tanh, "parque")
    for _ in range(30):
        exam.tick()
    assert len(exam.trail) == 30 and exam.trail.braking.all()
    # Con el pedal positivo, nunca.
    driver = program.Exam(a_champion(), CFG, "parque")
    for _ in range(30):
        driver.tick()
    assert not driver.trail.braking.any()


def test_a_car_that_never_moves_is_taken_out_by_the_marshal():
    tanh = Config(race_seconds=12.0, pedal_activation="tanh")
    exam = program.Exam(a_champion(hand_made(tanh, pedal_bias=-5.0), tanh), tanh, "parque")
    tick_until(exam, lambda: exam.race.done)
    hud = exam.hud()
    assert hud.state == STALLED
    assert notice_for(hud)[0] == "Se quedó sin avanzar."


def test_screenshot_writes_an_image(saved, tmp_path):
    out = tmp_path / "examen.png"
    program.main(["--brain", str(saved), "--screenshot", str(out), "--seconds", "1"])
    assert out.exists() and out.stat().st_size > 10_000
