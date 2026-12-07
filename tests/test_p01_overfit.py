"""Tests del experimento del sobreajuste: cada campeón nuevo, examinado en la pista que no vio."""

import csv
import math
import os
from itertools import pairwise

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # nunca abrir ventana en los tests

import pytest

import overfit
from autos import report
from autos.config import Config
from autos.evolution import Evolution, ParallelRaces
from autos.track import Track
from champion import ExamResult

# Tandas cortas y pocos autos, todo en un núcleo: los tests corren rápido.
CFG = Config(n_cars=20, elite=2, race_seconds=6.0, workers=1, generations=4)
TRACK = Track.from_name(CFG.track_name, CFG)
SMALL = [
    "--set",
    "n_cars=20",
    "--set",
    "elite=2",
    "--set",
    "race_seconds=6",
    "--set",
    "workers=1",
    "--set",
    "generations=3",
]


@pytest.fixture(scope="module")
def exams():
    return overfit.exam_each_champion(TRACK, CFG, report_each=False)


def test_there_is_one_exam_per_new_champion_and_each_one_beats_the_last(exams):
    generations = [e.generation for e in exams]
    assert generations[0] == 1  # el primero siempre es campeón
    assert generations == sorted(set(generations))
    assert all(g <= CFG.generations for g in generations)
    scores = [e.home_laps for e in exams]
    assert all(b > a for a, b in pairwise(scores))


def test_the_exam_is_on_the_track_it_never_saw(exams):
    assert CFG.track_name == "parque"
    assert {e.away.track_name for e in exams} == {"costanera"}


def test_the_evolution_is_the_same_as_train_py(exams):
    """Examinar a los campeones no cambia la evolución: mismos campeones que sin examen."""
    evolution = Evolution(TRACK, CFG)
    runner = ParallelRaces(CFG)
    crowned = []
    for _ in range(CFG.generations):
        stats = evolution.close_generation(runner.run(evolution.race.brains))
        if evolution.champion.generation == stats.generation:
            crowned.append((stats.generation, evolution.champion.score))
    runner.close()
    assert crowned == [(e.generation, e.home_laps) for e in exams]


def test_the_table_has_a_row_per_champion(exams, tmp_path):
    path = tmp_path / "sobreajuste.csv"
    overfit.save_csv(exams, path)
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == overfit.COLUMNS
    assert [int(r["generacion"]) for r in rows] == [e.generation for e in exams]
    assert {r["choco"] for r in rows} <= {"0", "1"}


def test_the_row_reads_like_the_header(exams):
    row = overfit.format_row(exams[0])
    assert row.split()[0] == str(exams[0].generation)
    assert ("chocó" in row) == exams[0].away.crashed


def fake_exam(generation, home, away, crashed=False, time=45.0):
    result = ExamResult("costanera", away, math.inf, crashed, False, time)
    return overfit.ChampionExam(generation, home, 8.5, result)


@pytest.mark.parametrize("lang", report.LANGUAGES)
def test_the_chart_is_saved_in_both_languages(tmp_path, lang):
    exams = [
        fake_exam(1, 0.7, 0.3, crashed=True, time=3.4),
        fake_exam(2, 4.9, 4.3),
        fake_exam(5, 5.0, 4.8),
        fake_exam(29, 5.25, 0.6, crashed=True, time=6.5),
    ]
    path = tmp_path / f"sobreajuste-{lang}.png"
    report.save_overfit_chart(exams, path, Config(generations=40), lang)
    assert path.stat().st_size > 10_000


def test_with_no_champion_that_completes_a_lap_there_is_nothing_to_chart(tmp_path):
    with pytest.raises(ValueError, match="no hay nada que graficar"):
        report.save_overfit_chart([fake_exam(1, 0.7, 0.3)], tmp_path / "x.png", CFG)


def test_the_program_saves_the_table_and_the_chart(tmp_path, capsys):
    exams = overfit.main([*SMALL, "--out", str(tmp_path)])
    assert (tmp_path / "sobreajuste.csv").exists()
    out = capsys.readouterr().out
    assert "semilla 0" in out and "Listo en" in out
    if any(e.home_laps >= 1 for e in exams):
        assert (tmp_path / "sobreajuste.png").exists()


def test_a_wrong_knob_says_why(capsys):
    with pytest.raises(SystemExit, match="No pude arrancar"):
        overfit.main(["--set", "seeds=3"])


def test_the_chart_points_at_the_first_crash_after_the_longest_streak_of_passes():
    exams = [
        fake_exam(2, 4.9, 4.3),
        fake_exam(3, 4.93, 1.2, crashed=True, time=13.1),  # después de una racha de 1
        *(fake_exam(g, 5.0 + g / 100, 4.8) for g in (5, 6, 8, 10)),  # racha de 4
        fake_exam(29, 5.25, 0.6, crashed=True, time=6.5),
        fake_exam(32, 5.26, 0.3, crashed=True, time=3.6),
    ]
    assert report.first_crash_after_streak(exams).generation == 29
    assert report.first_crash_after_streak(exams[:2]).generation == 3
    assert report.first_crash_after_streak([fake_exam(2, 4.9, 4.3)]) is None
