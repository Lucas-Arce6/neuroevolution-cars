r"""Etapa 5: el examen del campeón. Carga el mejor cerebro guardado y lo larga solo en una pista.

De fábrica lo larga en una pista que nunca vio mientras aprendía (si aprendió en el Parque, en
la Costanera). Si da vueltas igual, aprendió a manejar; si choca, se había memorizado su pista.
Sobre el asfalto queda su trazada: azul donde va con el acelerador y naranja donde frena (solo
puede frenar si aprendió con el pedal `tanh`).

Primero hay que entrenar uno: `train.py` guarda solo cada campeón nuevo en
checkpoints/p01/campeon.npz.

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Autos: el campeón en la pista nueva". En PowerShell:
    .venv\Scripts\python.exe proyectos\p01_autos\champion.py
En Git Bash, con el entorno activado:
    python proyectos/p01_autos/champion.py                     # en la pista nueva
    python proyectos/p01_autos/champion.py --track parque      # en la que aprendió
    python proyectos/p01_autos/champion.py --headless          # el examen en todas, sin ventana
    python proyectos/p01_autos/champion.py --brain checkpoints/p01/campeon-tanh.npz

Guardar una captura sin abrir ventana:
    SDL_VIDEODRIVER=dummy python proyectos/p01_autos/champion.py --screenshot runs/p01/etapa5.png
"""

import argparse
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pygame

from autos.brain import PEDAL
from autos.config import Config
from autos.race import Race
from autos.render import format_lap_time
from autos.render_exam import (
    CRASHED,
    FINISHED,
    PAUSED,
    RUNNING,
    STALLED,
    ExamHud,
    ExamRenderer,
    pedal_in_words,
)
from autos.storage import Champion, fits, load_champion
from autos.track import Track
from autos.tracks import TRACKS

CHAMPION_PATH = Path("checkpoints/p01/campeon.npz")  # donde lo deja train.py
# El que viene con el repo (etapa 6): el campeón oficial, para probarlo sin entrenar antes.
SHIPPED_CHAMPION = Path(__file__).parent / "champions" / "parque-gen29.npz"


# --- El examen sin ventana -----------------------------------------------------------------


@dataclass(frozen=True)
class ExamResult:
    """Cómo le fue al campeón en una pista: lo mismo que mide la evolución, para un solo auto."""

    track_name: str
    laps: float  # hasta dónde llegó, en vueltas (el puntaje de la evolución)
    best_lap: float  # su vuelta más rápida, en segundos (infinito si no dio ninguna)
    crashed: bool
    stalled: bool  # lo sacó el comisario por no avanzar
    time: float  # cuánto duró la tanda


def run_exam(champion: Champion, cfg: Config, track_name: str) -> ExamResult:
    """Larga al campeón solo en una pista, corre la tanda entera sin dibujar y dice cómo le fue."""
    track = Track.from_name(track_name, cfg)
    race = Race(champion.brains, track, replace(cfg, track_name=track_name))
    race.run()
    result = race.result()
    return ExamResult(
        track_name=track_name,
        laps=float(result.progress[0] / track.n_samples),
        best_lap=float(result.best_lap[0]),
        crashed=bool(result.crashed[0]),
        stalled=bool(result.stalled[0]),
        time=result.time,
    )


def how_it_ended(result: ExamResult) -> str:
    """En palabras: "llegó al final", "chocó a los 11.7 s" o "lo sacó el comisario a los 5.0 s"."""
    if result.crashed:
        return f"chocó a los {result.time:.1f} s"
    if result.stalled:
        return f"lo sacó el comisario a los {result.time:.1f} s"
    return "llegó al final"


def exam_config(champion: Champion, overrides: list[str]) -> Config:
    """Las perillas del examen: las del campeón, con las que se cambien por --set encima.

    Se puede probar otra velocidad, otro rozamiento o rayos más largos (es darle otro auto,
    a propósito). No se puede cambiar lo que es parte del cerebro: cuántos rayos y neuronas
    tiene (su forma) ni cómo lee el pedal (los mismos pesos significarían otra cosa).
    """
    cfg = Config.with_overrides(overrides, base=champion.cfg)
    if cfg.track_name != champion.cfg.track_name:
        raise ValueError("la pista del examen se elige con --track, no con --set track_name")
    if not fits(champion.brains, cfg):
        raise ValueError(
            f"este campeón aprendió con n_rays={champion.cfg.n_rays} y "
            f"hidden_neurons={champion.cfg.hidden_neurons}: esas dos perillas no se pueden "
            "cambiar, porque su cerebro tiene esa forma"
        )
    if cfg.pedal_activation != champion.cfg.pedal_activation:
        raise ValueError(
            f"este campeón aprendió con pedal_activation={champion.cfg.pedal_activation}: con "
            "otro pedal sus mismos pesos significarían otra cosa. Entrená uno con ese pedal"
        )
    return cfg


def changed_knobs(champion: Champion, cfg: Config) -> list[str]:
    """Las perillas del examen que no son las del campeón, en palabras (una por renglón)."""
    return [
        f"Ojo: aprendió con {f.name}={getattr(champion.cfg, f.name)}; en este examen, "
        f"{getattr(cfg, f.name)}."
        for f in fields(Config)
        if getattr(cfg, f.name) != getattr(champion.cfg, f.name)
    ]


def pick_brain(path: Path) -> Path:
    """El campeón a cargar: el pedido o, si todavía no entrenaste ninguno, el que viene con el repo.

    Solo cambia el de fábrica: si se pidió un archivo con --brain y no existe, se avisa.
    """
    if path == CHAMPION_PATH and not path.exists() and SHIPPED_CHAMPION.exists():
        print(
            f"Todavía no hay un campeón tuyo en {CHAMPION_PATH}: uso el que viene con el repo "
            f"({SHIPPED_CHAMPION.name}). Entrená el tuyo con train.py."
        )
        return SHIPPED_CHAMPION
    return path


def default_track(champion: Champion) -> str:
    """La primera pista que el campeón no conoce (o la suya, si no hay otra)."""
    others = [name for name in sorted(TRACKS) if name != champion.cfg.track_name]
    return others[0] if others else champion.cfg.track_name


HEADER = "Pista         Vueltas   Mejor vuelta   Cómo terminó"


def print_exam(champion: Champion, cfg: Config, path: Path) -> list[ExamResult]:
    """El examen en todas las pistas, una línea por pista. Primero la pista donde aprendió."""
    home = champion.cfg.track_name
    print(
        f"El campeón de {path}: generación {champion.generation} en {home.capitalize()}, "
        f"pedal {pedal_in_words(cfg.pedal_activation)}."
    )
    print(f"Examen de {cfg.race_seconds:g} s en cada pista, solo contra la pista.")
    print(HEADER)
    results = []
    for name in sorted(TRACKS, key=lambda n: (n != home, n)):
        result = run_exam(champion, cfg, name)
        results.append(result)
        lap = format_lap_time(result.best_lap) if math.isfinite(result.best_lap) else "-"
        note = "   (donde aprendió)" if name == home else ""
        print(f"{name.capitalize():<12}{result.laps:>9.2f}{lap:>15}   {how_it_ended(result)}{note}")
    return results


# --- El examen en la ventana ---------------------------------------------------------------


class Trail:
    """El recorrido del campeón, tic por tic: dónde quedó y si venía frenando.

    Es lo que se pinta sobre el asfalto: la "trazada", como en la telemetría de un auto de
    carrera. Se borra cada vez que larga de nuevo.
    """

    def __init__(self):
        self.points: list[tuple[float, float]] = []
        self.flags: list[bool] = []

    def add(self, x: float, y: float, braking: bool) -> None:
        self.points.append((x, y))
        self.flags.append(braking)

    def __len__(self) -> int:
        return len(self.points)

    @property
    def braking(self) -> np.ndarray:
        """(T,) True en los tics en que iba frenando."""
        return np.array(self.flags, dtype=bool)


class Exam:
    """El campeón solo en una pista, tic por tic, para mirarlo. P cambia de pista; R lo larga
    de nuevo. Da exactamente lo mismo que `run_exam` (hay un test)."""

    def __init__(self, champion: Champion, cfg: Config, track_name: str):
        self.champion = champion
        self.cfg = cfg
        self.paused = False
        self._tracks: dict[str, Track] = {}
        self.start(track_name)

    def start(self, track_name: str | None = None) -> None:
        """A la largada, en esta pista (o en la misma de antes), con la trazada en blanco."""
        self.track_name = track_name or self.track_name
        if self.track_name not in self._tracks:
            self._tracks[self.track_name] = Track.from_name(self.track_name, self.cfg)
        self.track = self._tracks[self.track_name]
        cfg = replace(self.cfg, track_name=self.track_name)
        self.race = Race(self.champion.brains, self.track, cfg)
        self.trail = Trail()

    def next_track(self) -> None:
        """La pista siguiente de TRACKS, en orden alfabético (después de la última, la primera)."""
        names = sorted(TRACKS)
        self.start(names[(names.index(self.track_name) + 1) % len(names)])

    def tick(self) -> None:
        """Un tic de reloj: el campeón maneja y la trazada suma un punto."""
        if self.paused or self.race.done:
            return
        braking = bool(self.race.decision[0, PEDAL] < 0)  # el pedal que usa en este tic
        self.race.step()
        self.trail.add(float(self.race.cars.x[0]), float(self.race.cars.y[0]), braking)

    def state(self) -> str:
        race = self.race
        if race.done:
            if race.crashed[0]:
                return CRASHED
            return STALLED if race.stalled[0] else FINISHED
        return PAUSED if self.paused else RUNNING

    def hud(self) -> ExamHud:
        """Lo que tiene que mostrar el panel ahora."""
        race, cfg = self.race, self.cfg
        speed = float(race.cars.speed[0])
        return ExamHud(
            track_name=self.track_name,
            home_track=self.champion.cfg.track_name,
            generation=self.champion.generation,
            pedal_activation=cfg.pedal_activation,
            home_score=self.champion.score,
            laps=float(race.cars.best_progress[0] / self.track.n_samples),
            time=race.time,
            race_seconds=cfg.race_seconds,
            best_lap=float(race.best_lap[0]),
            speed_kmh=speed * cfg.meters_per_pixel * 3.6,
            speed_fraction=speed / cfg.max_speed,
            state=self.state(),
            sensors=race.readings[0],
            hidden_w=race.brains.hidden_w[0],
            output_w=race.brains.output_w[0],
            inputs=race.inputs[0],
            hidden=race.hidden[0],
            decision=race.decision[0],
        )


# --- El programa ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="El examen del campeón: el mejor cerebro, solo en cualquier pista (etapa 5)."
    )
    parser.add_argument(
        "--brain", type=Path, default=CHAMPION_PATH, help="el campeón guardado (un .npz)"
    )
    parser.add_argument(
        "--track",
        help=f"en qué pista largarlo ({', '.join(sorted(TRACKS))}); de fábrica, una que no vio",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla del examen, por ejemplo --set max_speed=400",
    )
    parser.add_argument(
        "--headless", action="store_true", help="el examen en todas las pistas, sin ventana"
    )
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=8.0, help="segundos de examen antes de la captura"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    brain = pick_brain(args.brain)
    try:
        champion = load_champion(brain)
        cfg = exam_config(champion, args.set)
        track_name = args.track or default_track(champion)
        Track.from_name(track_name, cfg)  # si la pista no existe, avisa cuáles hay
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"No pude arrancar: {error}") from None
    for line in changed_knobs(champion, cfg):
        print(line)

    if args.headless:
        print_exam(champion, cfg, brain)
        return

    pygame.init()
    try:
        if args.screenshot:
            save_screenshot(champion, cfg, track_name, args.screenshot, args.seconds)
        else:
            watch_exam(champion, cfg, track_name)
    finally:
        pygame.quit()


def watch_exam(champion: Champion, cfg: Config, track_name: str) -> None:
    """La ventana: el campeón solo en la pista, con su trazada y su cerebro en vivo."""
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Autos que aprenden a manejar: el examen del campeón")
    exam = Exam(champion, cfg, track_name)
    renderers: dict[str, ExamRenderer] = {}  # uno por pista: cada uno dibuja su fondo una vez
    clock = pygame.time.Clock()
    show_checkpoints = False  # en el examen se mira la trazada: los checkpoints, con C
    show_sensors = True

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_p:
                    exam.next_track()
                elif event.key == pygame.K_r:
                    exam.start()
                elif event.key == pygame.K_SPACE:
                    exam.paused = not exam.paused
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        exam.tick()
        if exam.track_name not in renderers:
            track_cfg = replace(cfg, track_name=exam.track_name)
            renderers[exam.track_name] = ExamRenderer(screen, exam.track, track_cfg)
        renderer = renderers[exam.track_name]
        renderer.draw(exam.race.cars, exam.hud(), exam.trail, show_checkpoints, show_sensors)
        pygame.display.flip()
        clock.tick(cfg.fps)


def save_screenshot(
    champion: Champion, cfg: Config, track_name: str, path: Path, seconds: float
) -> None:
    """Corre unos segundos de examen sin ventana y guarda el último cuadro."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    exam = Exam(champion, cfg, track_name)
    renderer = ExamRenderer(surface, exam.track, replace(cfg, track_name=track_name))
    for _ in range(round(seconds / cfg.dt)):
        exam.tick()
    renderer.draw(exam.race.cars, exam.hud(), exam.trail, show_checkpoints=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


if __name__ == "__main__":
    main()
