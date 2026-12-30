r"""El cuaderno del entrenamiento: hasta dónde llegó cada auto de cada generación.

Analogía: el cuaderno de un criadero. No guarda a los pilotos (200 cerebros por 30 generaciones
pesan 3,5 MB): guarda la tabla de posiciones de cada tanda. Con eso alcanza para volver a armar
cualquier generación, porque todo el azar sale de la misma semilla: si se repiten los mismos cruces
con los mismos puntajes, nacen exactamente los mismos hijos (hay un test). Son 12 KB.

Lo usan los dos lados de la demo web: la página dibuja con él las 30 generaciones, sin esperar a que
cargue Python, y la carrera arma la generación que elija quien mira (`evolution_at`).

Volver a escribirlo (desde la carpeta del repo, con .venv; tarda unos minutos):
    python web/tape.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "autos").is_dir() else HERE.parent  # como en main.py: armada, todo va junto
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autos.config import Config
from autos.evolution import Evolution, ParallelRaces, next_generation
from autos.race import Race
from autos.track import Track

NAME = "training.json"
TAPE = HERE / NAME if (HERE / NAME).is_file() else HERE / "page" / NAME


def read(path: Path = TAPE) -> np.ndarray:
    """(G, N): hasta qué muestra de la pista llegó cada auto (en orden y sumando vueltas)."""
    return np.array(json.loads(path.read_text(encoding="utf-8"))["progress"], dtype=np.int64)


def evolution_at(generation: int, tape: np.ndarray, track: Track, cfg: Config) -> Evolution:
    """La evolución con la generación `generation` lista en la largada.

    Repite los cruces del entrenamiento sin correr ninguna tanda: los puntajes ya están anotados.
    Llega hasta una más que las del cuaderno (los hijos de la última). Como el sorteo también queda
    donde estaba, lo que sigue es la misma evolución que siguió en el entrenamiento.
    """
    if not 1 <= generation <= len(tape) + 1:
        raise ValueError(f"no hay generación {generation}: el cuaderno tiene {len(tape)}")
    evolution = Evolution(track, cfg)
    brains = evolution.race.brains
    for progress in tape[: generation - 1]:
        brains = next_generation(brains, progress / track.n_samples, cfg, evolution.rng)
    evolution.generation = generation
    if generation > 1:
        evolution.race = Race(brains, track, cfg)
    return evolution


def record(cfg: Config, track: Track) -> list[list[int]]:
    """Entrena `cfg.generations` generaciones y anota los puntajes de cada una."""
    evolution, runner = Evolution(track, cfg), ParallelRaces(cfg)
    pages = []
    try:
        for _ in range(cfg.generations):
            result = runner.run(evolution.race.brains)
            pages.append(result.progress.tolist())
            stats = evolution.close_generation(result)
            print(f"Generación {stats.generation}: {stats.lapped} dieron la vuelta", flush=True)
    finally:
        runner.close()
    return pages


def main() -> None:
    cfg = Config()
    track = Track.from_name(cfg.track_name, cfg)
    pages = record(cfg, track)
    lines = ",\n".join(json.dumps(page, separators=(",", ":")) for page in pages)
    text = f'{{"lap":{track.n_samples},"progress":[\n{lines}\n]}}\n'
    TAPE.write_text(text, encoding="utf-8", newline="\n")
    print(f"Listo: {TAPE} ({len(text) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
