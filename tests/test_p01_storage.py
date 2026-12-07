"""Tests de guardar y cargar el campeón: que vuelva igual, con sus perillas, y sin sorpresas."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from autos.brain import Brains
from autos.config import Config
from autos.storage import Champion, fits, load_champion, save_champion

CFG = Config(pedal_activation="tanh", hidden_neurons=6, n_rays=7, seed=3)


def a_champion(cfg: Config = CFG, best_lap: float = 8.43) -> Champion:
    brains = Brains.random(1, cfg, np.random.default_rng(0))
    return Champion(brains=brains, cfg=cfg, generation=12, score=5.12, best_lap=best_lap)


def test_a_saved_champion_comes_back_exactly_the_same(tmp_path):
    path = tmp_path / "campeon.npz"
    original = a_champion()
    save_champion(path, original)
    loaded = load_champion(path)
    for name in ("hidden_w", "hidden_b", "output_w", "output_b"):
        assert np.array_equal(getattr(loaded.brains, name), getattr(original.brains, name))
    assert loaded.cfg == original.cfg  # las perillas con las que se entrenó, todas
    assert (loaded.generation, loaded.score, loaded.best_lap) == (12, 5.12, 8.43)


def test_a_champion_that_never_finished_a_lap_keeps_its_infinite_lap(tmp_path):
    path = tmp_path / "campeon.npz"
    save_champion(path, a_champion(best_lap=math.inf))
    assert load_champion(path).best_lap == math.inf


def test_saving_creates_the_folder(tmp_path):
    path = tmp_path / "checkpoints" / "p01" / "campeon.npz"
    save_champion(path, a_champion())
    assert path.exists()


def test_the_loaded_brain_drives_exactly_like_the_saved_one(tmp_path):
    path = tmp_path / "campeon.npz"
    original = a_champion()
    save_champion(path, original)
    loaded = load_champion(path)
    inputs = np.random.default_rng(1).random((1, CFG.n_rays + 1))
    assert np.array_equal(
        original.brains.think(inputs, CFG)[1], loaded.brains.think(inputs, CFG)[1]
    )


def test_the_file_opens_without_pickle(tmp_path):
    # Un .npz con pickle puede ejecutar código al abrirlo: el del campeón no lo necesita.
    path = tmp_path / "campeon.npz"
    save_champion(path, a_champion())
    with np.load(path, allow_pickle=False) as data:
        assert {"hidden_w", "hidden_b", "output_w", "output_b", "info"} <= set(data.files)


def test_a_missing_file_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py --headless"):
        load_champion(tmp_path / "no_existe.npz")


def test_knobs_added_after_saving_take_their_default(tmp_path):
    # Si Config suma una perilla nueva, los campeones viejos se siguen pudiendo abrir.
    path = tmp_path / "campeon.npz"
    save_champion(path, a_champion())
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    info = json.loads(str(arrays["info"]))
    del info["config"]["n_cars"]  # como si n_cars no hubiera existido al guardarlo
    arrays["info"] = np.array(json.dumps(info))
    np.savez(path, **arrays)
    assert load_champion(path).cfg.n_cars == Config().n_cars


def test_a_brain_only_fits_knobs_with_its_sensors_and_neurons():
    champion = a_champion()
    assert fits(champion.brains, CFG)
    assert fits(champion.brains, replace(CFG, max_speed=400, track_name="costanera"))
    assert not fits(champion.brains, replace(CFG, n_rays=5))
    assert not fits(champion.brains, replace(CFG, hidden_neurons=8))


def test_only_one_brain_per_champion():
    brains = Brains.random(2, CFG, np.random.default_rng(0))
    with pytest.raises(ValueError, match="un solo cerebro"):
        Champion(brains=brains, cfg=CFG, generation=1, score=1.0, best_lap=9.0)


@pytest.mark.parametrize("name", ["campeon", "campeon.bin", "campeon.npz"])
def test_the_file_gets_exactly_the_name_asked_for(tmp_path, name):
    # np.savez le agrega ".npz" al nombre si no lo trae: así no se encontraría al cargarlo.
    path = tmp_path / name
    save_champion(path, a_champion())
    assert load_champion(path).generation == 12
    assert sorted(p.name for p in tmp_path.iterdir()) == [name]  # ni copias ni .tmp sueltos


def test_a_brain_with_a_broken_output_does_not_fit():
    brains = a_champion().brains
    broken = Brains(brains.hidden_w, brains.hidden_b, brains.output_w[:, :, :3], brains.output_b)
    assert not fits(broken, CFG)
