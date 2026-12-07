"""Tests de la evolución: puntaje, torneo, cruce, mutación, élite y generación tras generación."""

from dataclasses import replace

import numpy as np
import pytest

from autos.brain import PEDAL, STEER, Brains
from autos.config import Config
from autos.evolution import (
    Evolution,
    ParallelRaces,
    crossover,
    fitness,
    mutate,
    next_generation,
    run_race,
    tournament,
)
from autos.race import Race
from autos.track import Track

CFG = Config()
TRACK = Track.from_name(CFG.track_name, CFG)
# Generaciones chicas y cortas, para que los tests corran rápido.
SMALL = Config(n_cars=30, elite=3, race_seconds=6.0, workers=1)


def random_brains(n: int = 50, cfg: Config = CFG, seed: int = 0) -> Brains:
    return Brains.random(n, cfg, np.random.default_rng(seed))


def all_arrays(brains: Brains) -> list[np.ndarray]:
    return [brains.hidden_w, brains.hidden_b, brains.output_w, brains.output_b]


def same_brain(a: Brains, i: int, b: Brains, j: int) -> bool:
    return all(np.array_equal(x[i], y[j]) for x, y in zip(all_arrays(a), all_arrays(b)))


def shares_memory(a: Brains, b: Brains) -> bool:
    return any(np.shares_memory(x, y) for x in all_arrays(a) for y in all_arrays(b))


# --- El puntaje ----------------------------------------------------------------------------


def test_the_score_is_how_far_along_the_track_in_laps():
    race = Race(random_brains(3), TRACK, CFG)
    race.cars.best_progress[:] = [0, TRACK.n_samples // 2, 2 * TRACK.n_samples]
    assert np.allclose(fitness(race.result(), TRACK), [0.0, 0.5, 2.0])


def test_who_drives_further_scores_more():
    # El cerebro hecho a mano de la etapa 3 (dobla hacia donde hay más lugar) contra uno que va
    # derecho a fondo y se estrella en la primera curva.
    brains = Brains.zeros(2, CFG)
    brains.hidden_w[0, 0, 1] = -3.0  # rayo -45°
    brains.hidden_w[0, 0, 3] = 3.0  # rayo +45°
    brains.output_w[0, STEER, 0] = 3.0
    brains.output_b[1, PEDAL] = 50.0
    race = Race(brains, TRACK, Config(race_seconds=20.0))
    race.run()
    lapper, crasher = fitness(race.result(), TRACK)
    assert lapper > 1.0  # más de una vuelta
    assert crasher < 0.2 and race.crashed[1]


# --- Torneo, cruce y mutación ---------------------------------------------------------------


def test_each_tournament_is_won_by_the_best_of_the_ones_drawn():
    scores = np.random.default_rng(1).random(40)
    cfg = Config(tournament_size=4)
    winners = tournament(scores, 500, cfg, np.random.default_rng(2))
    drawn = np.random.default_rng(2).integers(0, 40, size=(500, 4))  # el mismo sorteo
    assert np.array_equal(scores[winners], scores[drawn].max(axis=1))


def test_bigger_tournaments_pick_better_parents():
    scores = np.arange(100.0)
    mild = tournament(scores, 2000, Config(tournament_size=2), np.random.default_rng(0))
    harsh = tournament(scores, 2000, Config(tournament_size=8), np.random.default_rng(0))
    assert scores[harsh].mean() > scores[mild].mean() + 10
    assert len(np.unique(mild)) > 80  # con torneos chicos, casi todos son padre alguna vez


def test_a_child_takes_each_whole_neuron_from_one_parent():
    mothers, fathers = random_brains(30, seed=1), random_brains(30, seed=2)
    child = crossover(mothers, fathers, np.random.default_rng(3))
    for i in range(30):
        for h in range(CFG.hidden_neurons):
            # Todo lo de un asesor viene del mismo lado: lo que mira, su sesgo y cuánto
            # lo escuchan el volante y el pedal.
            parts = [
                (x.hidden_w[i, h], x.hidden_b[i, h], x.output_w[i, :, h])
                for x in (
                    child,
                    mothers,
                    fathers,
                )
            ]
            from_mother = all(np.array_equal(c, m) for c, m in zip(parts[0], parts[1]))
            from_father = all(np.array_equal(c, f) for c, f in zip(parts[0], parts[2]))
            assert from_mother or from_father
    # Y en promedio mitad y mitad.
    took_father = np.isclose(child.hidden_b, fathers.hidden_b).mean()
    assert 0.35 < took_father < 0.65


def test_children_never_share_memory_with_their_parents():
    mothers, fathers = random_brains(10, seed=1), random_brains(10, seed=2)
    child = crossover(mothers, fathers, np.random.default_rng(0))
    mutated = mutate(child, CFG, np.random.default_rng(0))
    assert not shares_memory(child, mothers) and not shares_memory(child, fathers)
    assert not shares_memory(mutated, child)


@pytest.mark.parametrize("rate", [0.0, 0.1, 0.5, 1.0])
def test_mutation_rate_is_the_share_of_numbers_that_change(rate):
    brains = random_brains(200)
    mutated = mutate(brains, Config(mutation_rate=rate), np.random.default_rng(0))
    changed = np.mean([(a != b).mean() for a, b in zip(all_arrays(mutated), all_arrays(brains))])
    assert changed == pytest.approx(rate, abs=0.02)


def test_mutation_strength_is_how_big_the_nudges_are():
    brains = random_brains(200)
    soft = mutate(
        brains, Config(mutation_rate=1.0, mutation_strength=0.1), np.random.default_rng(0)
    )
    hard = mutate(
        brains, Config(mutation_rate=1.0, mutation_strength=1.0), np.random.default_rng(0)
    )
    assert np.std(soft.hidden_w - brains.hidden_w) == pytest.approx(0.1, rel=0.1)
    assert np.std(hard.hidden_w - brains.hidden_w) == pytest.approx(1.0, rel=0.1)


# --- La generación siguiente -----------------------------------------------------------------


def test_the_elite_passes_untouched_and_in_order():
    brains = random_brains(50)
    scores = np.random.default_rng(5).random(50)
    cfg = Config(n_cars=50, elite=5, mutation_rate=1.0)  # todos los hijos mutan
    new = next_generation(brains, scores, cfg, np.random.default_rng(0))
    assert len(new) == 50
    best_first = np.argsort(-scores)
    for place in range(5):
        assert same_brain(new, place, brains, best_first[place])
    # Ningún hijo es copia exacta de nadie: con mutation_rate=1 todos cambiaron.
    assert not any(same_brain(new, i, brains, j) for i in range(5, 50) for j in range(50))
    assert not shares_memory(new, brains)


def test_without_elite_everyone_is_a_child():
    brains = random_brains(20)
    cfg = Config(n_cars=20, elite=0, mutation_rate=1.0)
    new = next_generation(brains, np.arange(20.0), cfg, np.random.default_rng(0))
    assert not any(same_brain(new, i, brains, j) for i in range(20) for j in range(20))


def test_good_drivers_have_more_children():
    # Sin mutación, cada asesor de un hijo es copia de uno de algún padre: se puede rastrear.
    brains = random_brains(200)
    scores = np.zeros(200)
    scores[:20] = 10.0  # los 20 primeros son, de lejos, los mejores; los demás empatan
    cfg = Config(n_cars=200, elite=0, mutation_rate=0.0, tournament_size=3)
    new = next_generation(brains, scores, cfg, np.random.default_rng(0))
    with_a_good_parent = np.isin(new.hidden_b, brains.hidden_b[:20]).any(axis=1).sum()
    # Si todos fueran iguales, 1 de cada 5 hijos tendría un padre de esos 20. Con torneos de
    # 3, uno de esos 20 gana más de 1 de cada 4 torneos: casi la mitad de los hijos.
    assert with_a_good_parent > 200 * 0.35


# --- Generación tras generación ------------------------------------------------------------


def test_the_same_seed_gives_the_same_evolution():
    runner = ParallelRaces(SMALL)
    a, b = Evolution(TRACK, SMALL), Evolution(TRACK, SMALL)
    assert a.run_generations(3, runner) == b.run_generations(3, runner)
    assert np.array_equal(a.race.brains.hidden_w, b.race.brains.hidden_w)


def test_with_elite_the_best_never_gets_worse():
    # La tanda siempre arranca igual: el mejor, que pasa intacto, vuelve a hacer lo mismo.
    evolution = Evolution(TRACK, SMALL)
    history = evolution.run_generations(5, ParallelRaces(SMALL))
    best = [s.best for s in history]
    assert best == sorted(best)
    assert evolution.record.best == best[-1]


def test_the_population_learns():
    cfg = Config(n_cars=60, elite=4, race_seconds=8.0, workers=1)
    evolution = Evolution(TRACK, cfg)
    history = evolution.run_generations(6, ParallelRaces(cfg))
    assert history[-1].mean > 2 * history[0].mean
    assert history[-1].best > history[0].best


def test_watching_a_generation_gives_the_same_result_as_running_it_without_drawing():
    live, quick = Evolution(TRACK, SMALL), Evolution(TRACK, SMALL)
    while not live.race.done:
        live.step()
    assert live.close_generation() == quick.close_generation(
        ParallelRaces(SMALL).run(quick.race.brains)
    )


def test_several_cores_give_exactly_the_same_result_as_one():
    brains = random_brains(30)
    one = run_race(brains, SMALL)
    runner = ParallelRaces(Config(n_cars=30, race_seconds=6.0, workers=3))
    try:
        many = runner.run(brains)
    finally:
        runner.close()
    assert np.array_equal(one.progress, many.progress)
    assert np.array_equal(one.crashed, many.crashed) and np.array_equal(one.stalled, many.stalled)


def test_stats_add_up():
    evolution = Evolution(TRACK, SMALL)
    (stats,) = evolution.run_generations(1, ParallelRaces(SMALL))
    assert stats.generation == 1 and evolution.generation == 2
    assert stats.crashed + stats.stalled <= SMALL.n_cars
    assert 0 <= stats.mean <= stats.best
    assert evolution.race.time == 0  # la generación 2 está lista para largar


# --- El campeón (etapa 5) ------------------------------------------------------------------


def test_there_is_no_champion_until_a_generation_ends():
    assert Evolution(TRACK, SMALL).champion is None


def test_the_champion_is_the_best_brain_so_far_and_repeats_its_score():
    evolution = Evolution(TRACK, SMALL)
    history = evolution.run_generations(3, ParallelRaces(SMALL))
    champion = evolution.champion
    assert champion.score == max(s.best for s in history)
    assert champion.generation == evolution.record.generation
    assert champion.cfg == SMALL
    # Corriendo solo, hace exactamente lo mismo que en su tanda: los autos no se molestan.
    alone = run_race(champion.brains, SMALL)
    assert fitness(alone, TRACK)[0] == champion.score
    assert alone.best_lap[0] == champion.best_lap


def test_without_elite_the_champion_is_kept_even_if_the_population_loses_it():
    cfg = replace(SMALL, elite=0)
    evolution = Evolution(TRACK, cfg)
    history = evolution.run_generations(4, ParallelRaces(cfg))
    assert evolution.champion.score == max(s.best for s in history)


def test_the_champion_is_a_copy_that_the_evolution_never_touches():
    evolution = Evolution(TRACK, SMALL)
    evolution.run_generations(2, ParallelRaces(SMALL))
    assert not shares_memory(evolution.champion.brains, evolution.race.brains)


def test_changing_the_population_in_place_leaves_the_champion_intact():
    evolution = Evolution(TRACK, SMALL)
    evolution.run_generations(2, ParallelRaces(SMALL))
    before = evolution.champion.brains.select(np.array([0]))
    for weights in all_arrays(evolution.race.brains):
        weights += 1.0  # como si alguien mutara la población sin copiar
    assert same_brain(evolution.champion.brains, 0, before, 0)
