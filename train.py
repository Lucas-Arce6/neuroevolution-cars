r"""Etapa 4: los autos aprenden a manejar con la evolución, generación tras generación.

La generación 1 son 200 cerebros al azar (como en la etapa 3). Cuando termina su tanda, los
que llegaron más lejos tienen hijos (evolution.py) y largan de nuevo. En el panel: la
generación en curso, el gráfico de todas las anteriores y la red del que va primero.

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Autos: evolución". En PowerShell:
    .venv\Scripts\python.exe proyectos\p01_autos\train.py
En Git Bash, con el entorno activado:
    python proyectos/p01_autos/train.py                          # mirarla en vivo
    python proyectos/p01_autos/train.py --headless               # 30 generaciones sin ventana
    python proyectos/p01_autos/train.py --set mutation_rate=0.3  # tocar perillas
    python proyectos/p01_autos/train.py --skip 10                # entrenar 10 y después mirar
    python proyectos/p01_autos/train.py --lang en                # la ventana en inglés

Sin ventana imprime una línea por generación y guarda la tabla y el gráfico en runs/p01/.
Con o sin ventana, cada vez que aparece un campeón nuevo (el mejor cerebro hasta ahora) lo
guarda en checkpoints/p01/campeon.npz (etapa 5): probalo en otra pista con champion.py.

Guardar una captura sin abrir ventana (después de entrenar 12 generaciones):
    SDL_VIDEODRIVER=dummy python proyectos/p01_autos/train.py --screenshot runs/p01/etapa4.png --skip 12
"""

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # sin el saludo de Pygame en cada núcleo

import pygame

from autos import lang, report
from autos.config import Config
from autos.evolution import Evolution, GenerationStats, ParallelRaces, PendingRace
from autos.race import Race, RaceResult
from autos.render import format_lap_time
from autos.render_evolution import (
    BETWEEN,
    LEAVING_TURBO,
    PAUSED,
    RACING,
    TURBO,
    EvolutionHud,
    EvolutionRenderer,
)
from autos.storage import save_champion
from autos.track import Track

BETWEEN_GENERATIONS = 1.5  # segundos que queda quieta la tanda terminada antes de la siguiente
OUT_DIR = Path("runs/p01")  # dónde guarda la tabla y el gráfico (fuera de git)
CHAMPION_PATH = Path("checkpoints/p01/campeon.npz")  # dónde guarda el campeón (fuera de git)


class Train:
    """La evolución en pantalla: la generación en curso, la pausa entre una y otra, y el turbo.

    Turbo: la generación corre entera en varios núcleos, sin dibujarse (ver ParallelRaces).
    Da exactamente lo mismo que mirarla: la pantalla solo se saltea el dibujo.
    """

    def __init__(self, track: Track, cfg: Config, save_path: Path | None = None):
        self.cfg = cfg
        self.save_path = save_path  # dónde guardar cada campeón nuevo (None = no guardar)
        self.evolution = Evolution(track, cfg)
        self.runner = ParallelRaces(cfg)
        self.paused = False
        self.turbo = False
        self.pending: PendingRace | None = None  # la generación que corre en turbo
        self.finished: Race | None = None  # la tanda que terminó, en pantalla un ratito
        self.waiting = 0.0
        self.new_champion = False  # la última generación que terminó dio un campeón nuevo

    @property
    def race(self) -> Race:
        """La tanda que se ve: la que terminó (durante la pausa) o la que está corriendo."""
        return self.finished if self.finished is not None else self.evolution.race

    def tick(self) -> None:
        """Un tic de reloj (un cuadro de la pantalla)."""
        if self.paused:
            return
        if self.turbo or self.pending is not None:
            self._turbo_tick()
        elif self.finished is not None:  # pausa entre generaciones
            self.waiting += self.cfg.dt
            if self.waiting >= BETWEEN_GENERATIONS:
                self.finished = None
        else:
            self.evolution.step()
            if self.evolution.race.done:
                self.finished = self.evolution.race
                self.close_generation()
                self.waiting = 0.0

    def _turbo_tick(self) -> None:
        """Turbo: larga la generación en los otros núcleos y, cuando vuelve, arma la siguiente.

        Si se apretó T con una tanda a medio correr (o hay un solo núcleo), la corre acá, de a
        pedazos de 40 milésimas por cuadro: así la ventana nunca se congela.
        """
        self.finished = None
        race = self.evolution.race
        if self.pending is None and (race.time > 0 or self.runner.workers == 1):
            deadline = time.perf_counter() + 0.04
            while not race.done and time.perf_counter() < deadline:
                race.step()
            if race.done:
                self.close_generation()
        elif self.pending is None:
            if self.turbo:
                self.pending = self.runner.submit(race.brains)
        elif self.pending.done():
            pending, self.pending = self.pending, None
            # Si un núcleo falló (cualquier error de la tanda), avisa y sigue en vivo.
            try:
                result = pending.result()
            except Exception as error:  # noqa: BLE001
                print(f"El turbo se apagó porque un núcleo falló: {error!r}")
                self.turbo = False
                return
            self.close_generation(result)

    def close_generation(self, result: RaceResult | None = None) -> GenerationStats:
        """Cierra la generación en curso y, si dio un campeón nuevo, lo guarda en `save_path`.

        Se guarda en cada mejora, no al final: si cerrás la ventana a mitad de camino, el mejor
        hasta ese momento ya quedó guardado.
        """
        stats = self.evolution.close_generation(result)
        champion = self.evolution.champion
        self.new_champion = champion.generation == stats.generation
        if self.new_champion and self.save_path is not None:
            save_champion(self.save_path, champion)
        return stats

    def train(self, generations: int, report_each: bool = True) -> list[GenerationStats]:
        """Corre varias generaciones enteras sin dibujar, imprimiendo cómo le fue a cada una."""
        history = []
        if report_each:
            print(HEADER)
        for _ in range(generations):
            start = time.perf_counter()
            stats = self.close_generation(self.runner.run(self.evolution.race.brains))
            history.append(stats)
            if report_each:
                print(format_row(stats, self.cfg, time.perf_counter() - start), flush=True)
        return history

    def hud(self) -> EvolutionHud:
        """Lo que tiene que mostrar el panel ahora."""
        race = self.race
        leader = race.leader
        if self.paused:
            state = PAUSED
        elif self.turbo:
            state = TURBO
        elif self.pending is not None:
            state = LEAVING_TURBO
        elif self.finished is not None:
            state = BETWEEN
        else:
            state = RACING
        generation = self.evolution.generation - (1 if state == BETWEEN else 0)
        return EvolutionHud(
            generation=generation,
            n_cars=len(race.cars),
            alive=int(race.cars.alive.sum()),
            crashed=int(race.crashed.sum()),
            stalled=int(race.stalled.sum()),
            time=race.time,
            history=self.evolution.history,
            state=state,
            workers=self.runner.workers,
            leader=leader,
            sensors=race.readings[leader],
            hidden_w=race.brains.hidden_w[leader],
            output_w=race.brains.output_w[leader],
            inputs=race.inputs[leader],
            hidden=race.hidden[leader],
            decision=race.decision[leader],
            new_champion=self.new_champion,
        )

    def close(self) -> None:
        self.runner.close()


# --- Sin ventana: una línea por generación -------------------------------------------------

HEADER = "Generación   Mejor   Promedio   Dieron la vuelta   Mejor vuelta   Tardó"


def format_row(stats: GenerationStats, cfg: Config, seconds: float) -> str:
    """Cómo le fue a una generación, en una línea alineada con HEADER."""
    lap = format_lap_time(stats.best_lap) if math.isfinite(stats.best_lap) else "-"
    return (
        f"{stats.generation:>10}   {stats.best:5.2f}   {stats.mean:8.2f}   "
        f"{stats.lapped:>9} de {cfg.n_cars:<3}   {lap:>12}   {seconds:4.1f} s"
    )


def train_headless(
    track: Track, cfg: Config, out_dir: Path, save_path: Path = CHAMPION_PATH, lang: str = "es"
) -> list[GenerationStats]:
    """Entrena `generations` generaciones sin ventana y guarda la tabla, el gráfico y el campeón."""
    session = Train(track, cfg, save_path)
    print(
        f"Entrenando {cfg.generations} generaciones de {cfg.n_cars} autos sin ventana, "
        f"en {session.runner.workers} núcleos. Puntajes en vueltas."
    )
    start = time.perf_counter()
    try:
        history = session.train(cfg.generations)
    finally:
        session.close()
    minutes, seconds = divmod(round(time.perf_counter() - start), 60)
    report.save_csv(history, out_dir / "evolucion.csv")
    track_name = cfg.track_name.capitalize()
    title = {
        "es": f"Circuito {track_name}: {cfg.n_cars} autos por generación",
        "en": f"{track_name} circuit: {cfg.n_cars} cars per generation",
    }[lang]
    report.save_chart(history, out_dir / "evolucion.png", title, lang)
    print(f"Listo en {minutes} min {seconds} s. Tabla y gráfico en {out_dir}")
    champion = session.evolution.champion
    print(
        f"Campeón: el mejor de la generación {champion.generation}, con "
        f"{champion.score:.2f} vueltas. Guardado en {save_path}"
    )
    return history


# --- El programa ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autos que aprenden a manejar con la evolución (etapa 4)."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla de Config, por ejemplo --set mutation_rate=0.3",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="entrenar sin ventana las generaciones de la perilla generations",
    )
    parser.add_argument(
        "--skip", type=int, default=0, metavar="N", help="entrenar N generaciones antes de mirar"
    )
    parser.add_argument(
        "--out", type=Path, default=OUT_DIR, help="carpeta de la tabla y el gráfico"
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=CHAMPION_PATH,
        help="dónde guardar el campeón (cada vez que aparece uno nuevo)",
    )
    parser.add_argument(
        "--lang", choices=report.LANGUAGES, default="es", help="idioma de la ventana y del gráfico"
    )
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=6.0, help="segundos de tanda antes de la captura"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        cfg = Config.with_overrides(args.set)
        track = Track.from_name(cfg.track_name, cfg)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None

    if args.headless:
        train_headless(track, cfg, args.out, args.save, args.lang)
        return

    lang.use(args.lang)
    pygame.init()
    if args.screenshot:
        save_screenshot(track, cfg, args.screenshot, args.skip, args.seconds)
        pygame.quit()
        return

    session = Train(track, cfg, args.save)
    try:
        if args.skip:
            print(f"Entrenando {args.skip} generaciones antes de abrir la ventana...")
            session.train(args.skip)
        watch_live(session, track, cfg)
    finally:
        session.close()
        pygame.quit()


def watch_live(session: Train, track: Track, cfg: Config) -> None:
    """La ventana: la evolución en vivo, con pausa, turbo y lo que se ve en la pista."""
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Autos que aprenden a manejar: evolución")
    renderer = EvolutionRenderer(screen, track, cfg)
    clock = pygame.time.Clock()
    show_checkpoints = True
    show_sensors = True

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    session.paused = not session.paused
                elif event.key == pygame.K_t:
                    session.turbo = not session.turbo
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        session.tick()
        renderer.draw(session.race.cars, session.hud(), show_checkpoints, show_sensors)
        pygame.display.flip()
        clock.tick(cfg.fps)


def save_screenshot(track: Track, cfg: Config, path: Path, skip: int, seconds: float) -> None:
    """Entrena `skip` generaciones sin dibujar, corre unos segundos de la siguiente y la guarda."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = EvolutionRenderer(surface, track, cfg)
    session = Train(track, cfg)
    try:
        session.train(skip, report_each=False)
        for _ in range(round(seconds / cfg.dt)):
            session.tick()
        renderer.draw(session.race.cars, session.hud())
    finally:
        session.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


if __name__ == "__main__":
    main()
