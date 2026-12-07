r"""Etapa 3: mirar tandas de 200 autos, cada uno con un cerebro al azar.

Cada tanda arranca con cerebros nuevos, sorteados. Nadie aprende nada todavía: es pura suerte.
En el panel, la red del que va primero, en vivo.

Correr (desde la carpeta neural_networks, con el entorno .venv). En VS Code: "Ejecutar y
depurar" → "Autos: cerebros al azar". En PowerShell:
    .venv\Scripts\python.exe proyectos\p01_autos\watch.py
En Git Bash, con el entorno activado:
    python proyectos/p01_autos/watch.py
    python proyectos/p01_autos/watch.py --set n_cars=20 --set weight_scale=3

Guardar una captura sin abrir ventana:
    SDL_VIDEODRIVER=dummy python proyectos/p01_autos/watch.py --screenshot runs/p01/etapa3.png
"""

import argparse
from pathlib import Path

import numpy as np
import pygame

from autos.brain import Brains
from autos.config import Config
from autos.race import Race
from autos.render_race import RaceHud, RaceRenderer
from autos.track import Track

BETWEEN_RACES = 2.0  # segundos que queda quieta la tanda terminada antes de la siguiente


class Watch:
    """Tandas de cerebros al azar, una atrás de otra, y el récord de todas.

    Los cerebros salen de un único sorteo que arranca con `seed`: la misma semilla da siempre
    las mismas tandas, en el mismo orden.
    """

    def __init__(self, track: Track, cfg: Config):
        self.track = track
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.race_number = 0
        self.record = 0
        self.record_race = 1
        self.paused = False
        self.new_race()

    def new_race(self) -> None:
        """Otra tanda: todos a la largada, con cerebros nuevos sorteados."""
        self.race_number += 1
        brains = Brains.random(self.cfg.n_cars, self.cfg, self.rng)
        self.race = Race(brains, self.track, self.cfg)
        self.waiting = 0.0

    def tick(self) -> None:
        """Un tic de reloj: avanza la tanda o, si terminó, espera un poco y arranca otra."""
        if self.paused:
            return
        if not self.race.done:
            self.race.step()
            best = int(self.race.cars.checkpoints_passed(self.cfg).max())
            if best > self.record:
                self.record, self.record_race = best, self.race_number
        else:
            self.waiting += self.cfg.dt
            if self.waiting >= BETWEEN_RACES:
                self.new_race()

    def hud(self) -> RaceHud:
        """Lo que tiene que mostrar el panel ahora."""
        race = self.race
        leader = race.leader
        alive = int(race.cars.alive.sum())
        return RaceHud(
            race_number=self.race_number,
            n_cars=len(race.cars),
            alive=alive,
            crashed=int(race.crashed.sum()),
            stalled=int(race.stalled.sum()),
            time=race.time,
            n_checkpoints=len(self.track.checkpoints),
            leader_checkpoints=int(race.cars.checkpoints_passed(self.cfg)[leader]),
            record=self.record,
            record_race=self.record_race,
            finished=race.done,
            paused=self.paused,
            leader=leader,
            sensors=race.readings[leader],
            hidden_w=race.brains.hidden_w[leader],
            output_w=race.brains.output_w[leader],
            inputs=race.inputs[leader],
            hidden=race.hidden[leader],
            decision=race.decision[leader],
        )


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mirar tandas de autos con cerebros al azar (etapa 3)."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla de Config, por ejemplo --set n_cars=20",
    )
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=3.0, help="segundos de tanda antes de la captura"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        cfg = Config.with_overrides(args.set)
        track = Track.from_name(cfg.track_name, cfg)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None

    pygame.init()
    if args.screenshot:
        save_screenshot(track, cfg, args.screenshot, args.seconds)
        pygame.quit()
        return

    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Autos que aprenden a manejar: cerebros al azar")
    renderer = RaceRenderer(screen, track, cfg)
    session = Watch(track, cfg)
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
                elif event.key == pygame.K_r:
                    session.new_race()
                elif event.key == pygame.K_SPACE:
                    session.paused = not session.paused
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        session.tick()
        renderer.draw(session.race.cars, session.hud(), show_checkpoints, show_sensors)
        pygame.display.flip()
        clock.tick(cfg.fps)

    pygame.quit()


def save_screenshot(track: Track, cfg: Config, path: Path, seconds: float) -> None:
    """Corre la primera tanda unos segundos sin ventana y guarda el último cuadro."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = RaceRenderer(surface, track, cfg)
    session = Watch(track, cfg)
    for _ in range(round(seconds / cfg.dt)):
        session.tick()
    renderer.draw(session.race.cars, session.hud())
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


if __name__ == "__main__":
    main()
