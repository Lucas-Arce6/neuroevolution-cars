"""Guardar y cargar el campeón: el mejor cerebro de una evolución, en un archivo.

Analogía: la libreta del piloto. Además del cerebro (sus 74 números), anota con qué auto y qué
sensores aprendió (todas las perillas de `Config`), en qué generación ganó y cómo le fue. Así,
al cargarlo, maneja exactamente igual que el día que se guardó.

Formato: un `.npz` de NumPy (varios arrays en un zip) con los 4 arrays del cerebro y una
ficha en texto JSON. Se abre sin pickle (`allow_pickle=False`): un `.npz` ajeno no puede
ejecutar código al abrirlo, y el del campeón no lo necesita.

Sin Pygame: se puede guardar y cargar entrenando sin ventana.
"""

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from autos.brain import N_OUTPUTS, Brains, n_inputs
from autos.config import Config

ARRAYS = ("hidden_w", "hidden_b", "output_w", "output_b")


@dataclass(frozen=True)
class Champion:
    """El mejor cerebro de una evolución, con sus perillas y cómo le fue.

    brains: un solo cerebro (Brains con N = 1), listo para correr una tanda.
    cfg: las perillas con las que aprendió (pista, física, sensores, neuronas, pedal).
    generation: en qué generación hizo su mejor tanda.
    score: hasta dónde llegó en esa tanda, en vueltas (el puntaje de la evolución).
    best_lap: su vuelta más rápida en esa tanda, en segundos (infinito si no dio ninguna).
    """

    brains: Brains
    cfg: Config
    generation: int
    score: float
    best_lap: float

    def __post_init__(self) -> None:
        if len(self.brains) != 1:
            raise ValueError(f"un campeón es un solo cerebro, y llegaron {len(self.brains)}")


def fits(brains: Brains, cfg: Config) -> bool:
    """¿Este cerebro se puede enchufar a un auto con estas perillas?

    Lo que no puede cambiar es lo que define su forma: cuántos rayos mira (y por eso cuántas
    entradas tiene) y cuántas neuronas tiene en el medio. Todo lo demás (otra pista, otra
    velocidad máxima, rayos más largos) se puede probar.
    """
    hidden, inputs = cfg.hidden_neurons, n_inputs(cfg)
    return (
        brains.hidden_w.shape[1:] == (hidden, inputs)
        and brains.hidden_b.shape[1:] == (hidden,)
        and brains.output_w.shape[1:] == (N_OUTPUTS, hidden)
        and brains.output_b.shape[1:] == (N_OUTPUTS,)
    )


def save_champion(path: Path, champion: Champion) -> None:
    """Guarda el campeón en `path`, con ese nombre exacto (crea la carpeta si no existe).

    Escribe primero en un archivo aparte y recién al final lo pone en su lugar: si el programa
    se corta a mitad de camino, el campeón anterior queda sano.
    """
    info = {
        "generation": champion.generation,
        "score": champion.score,
        # JSON no tiene "infinito": sin vuelta completa se guarda null.
        "best_lap": champion.best_lap if math.isfinite(champion.best_lap) else None,
        "config": asdict(champion.cfg),
    }
    arrays = {name: getattr(champion.brains, name) for name in ARRAYS}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    # Con el archivo ya abierto, np.savez no le agrega ".npz" al nombre: queda el que se pidió.
    with temporary.open("wb") as file:
        np.savez(file, info=np.array(json.dumps(info, ensure_ascii=False)), **arrays)
    temporary.replace(path)


def load_champion(path: Path) -> Champion:
    """Carga un campeón guardado con `save_champion`."""
    if not path.exists():
        raise FileNotFoundError(
            f"no hay ningún campeón en {path}. Entrená uno primero: "
            "python proyectos/p01_autos/train.py --headless"
        )
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in ARRAYS}
        info = json.loads(str(data["info"]))

    # Solo las perillas que Config conoce hoy: si después se suma una, toma su valor de fábrica.
    known = {f.name for f in fields(Config)}
    cfg = Config(**{k: v for k, v in info["config"].items() if k in known})
    brains = Brains(**arrays)
    if not fits(brains, cfg):
        raise ValueError(f"{path}: los pesos no coinciden con las perillas guardadas")
    best_lap = info["best_lap"]
    return Champion(
        brains=brains,
        cfg=cfg,
        generation=int(info["generation"]),
        score=float(info["score"]),
        best_lap=math.inf if best_lap is None else float(best_lap),
    )
