r"""Etapas 1 y 2: manejar un auto con el teclado (o mirar al piloto automático) y ver sus sensores.

Correr (desde la carpeta neural_networks, con el entorno .venv: el Python 3.15 de Windows no
tiene numpy ni pygame). En VS Code: "Ejecutar y depurar" → "Autos: manejar con el teclado".
En PowerShell:
    .venv\Scripts\python.exe proyectos\p01_autos\drive.py
En Git Bash, con el entorno activado:
    python proyectos/p01_autos/drive.py
    python proyectos/p01_autos/drive.py --autopilot
    python proyectos/p01_autos/drive.py --set track_width=60 --set max_speed=400

Guardar una captura sin abrir ventana (con el piloto automático):
    SDL_VIDEODRIVER=dummy python proyectos/p01_autos/drive.py --screenshot runs/p01/etapa1.png
"""

import argparse
from pathlib import Path

import numpy as np
import pygame

from autos.autopilot import autopilot
from autos.car import Cars
from autos.config import Config
from autos.render import DriveHud, Renderer
from autos.sensors import read_sensors
from autos.track import Track


class Drive:
    """Una sesión de manejo con un solo auto: el auto, sus sensores, el cronómetro y los choques.

    La física está en Cars y los rayos en sensors.py; acá solo se lleva la cuenta de lo que
    muestra el panel.
    """

    def __init__(self, track: Track, cfg: Config, use_autopilot: bool):
        self.track = track
        self.cfg = cfg
        self.use_autopilot = use_autopilot
        self.crashes = 0
        self.best_lap: float | None = None
        self.reset()

    def reset(self) -> None:
        """Vuelve a la largada. Los choques y la mejor vuelta se conservan."""
        self.cars = Cars.at_start(1, self.track)
        self.readings = read_sensors(self.cars, self.track, self.cfg)  # (1, R)
        self.lap_time = 0.0
        self.laps_done = 0

    def tick(self, steer: float, pedal: float) -> None:
        """Un tic de reloj. Con el piloto automático encendido, las teclas se ignoran."""
        if self.use_autopilot:
            steer_arr, pedal_arr = autopilot(self.cars, self.track, self.cfg)
        else:
            steer_arr, pedal_arr = np.array([steer]), np.array([pedal])
        was_alive = bool(self.cars.alive[0])
        self.cars.step(steer_arr, pedal_arr, self.track, self.cfg)
        self.readings = read_sensors(self.cars, self.track, self.cfg)

        if was_alive and not self.cars.alive[0]:
            self.crashes += 1
        if self.cars.alive[0]:
            self.lap_time += self.cfg.dt

        laps = int(self.cars.laps(self.track)[0])
        if laps > self.laps_done:  # cruzó la largada: vuelta nueva
            if self.best_lap is None or self.lap_time < self.best_lap:
                self.best_lap = self.lap_time
            self.lap_time = 0.0
            self.laps_done = laps

    def hud(self) -> DriveHud:
        """Lo que tiene que mostrar el panel ahora."""
        speed = float(self.cars.speed[0])
        n_checkpoints = len(self.track.checkpoints)
        return DriveHud(
            speed_kmh=speed * self.cfg.meters_per_pixel * 3.6,  # px/s -> m/s -> km/h
            speed_fraction=speed / self.cfg.max_speed,
            lap=self.laps_done + 1,
            checkpoint=int(self.cars.checkpoints_passed(self.cfg)[0]) % n_checkpoints,
            n_checkpoints=n_checkpoints,
            crashes=self.crashes,
            lap_time=self.lap_time,
            best_lap=self.best_lap,
            crashed=not self.cars.alive[0],
            autopilot=self.use_autopilot,
            sensors=self.readings[0],
        )


def keyboard_controls() -> tuple[float, float]:
    """Lee las flechas (o WASD): devuelve (volante, pedal), cada uno -1, 0 o 1."""
    keys = pygame.key.get_pressed()
    steer = float(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - float(
        keys[pygame.K_LEFT] or keys[pygame.K_a]
    )
    pedal = float(keys[pygame.K_UP] or keys[pygame.K_w]) - float(
        keys[pygame.K_DOWN] or keys[pygame.K_s]
    )
    return steer, pedal


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manejar un auto con el teclado y ver sus sensores (etapas 1 y 2)."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla de Config, por ejemplo --set max_speed=400",
    )
    parser.add_argument(
        "--autopilot", action="store_true", help="arrancar con el piloto automático"
    )
    parser.add_argument("--screenshot", type=Path, help="guardar una captura en este PNG y salir")
    parser.add_argument(
        "--seconds", type=float, default=8.0, help="segundos de juego antes de la captura"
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
    pygame.display.set_caption("Autos que aprenden a manejar")
    renderer = Renderer(screen, track, cfg)
    session = Drive(track, cfg, use_autopilot=args.autopilot)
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
                    session.reset()
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors
                elif event.key == pygame.K_p:
                    session.use_autopilot = not session.use_autopilot

        session.tick(*keyboard_controls())
        renderer.draw(session.cars, session.hud(), show_checkpoints, show_sensors)
        pygame.display.flip()
        clock.tick(cfg.fps)  # como mucho 60 cuadros por segundo: la física va a tiempo real

    pygame.quit()


def save_screenshot(track: Track, cfg: Config, path: Path, seconds: float) -> None:
    """Corre el piloto automático unos segundos sin ventana y guarda el último cuadro."""
    surface = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = Renderer(surface, track, cfg)
    session = Drive(track, cfg, use_autopilot=True)
    for _ in range(round(seconds / cfg.dt)):
        session.tick(0.0, 0.0)
    renderer.draw(session.cars, session.hud(), show_checkpoints=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(surface, str(path))
    print(f"Captura guardada en {path}")


if __name__ == "__main__":
    main()
