# /// script
# dependencies = ["numpy"]
# ///
r"""La demo web: la evolución en vivo en el navegador, con pygbag (Python en WebAssembly).

Es la ventana de train.py con lo que el navegador no tiene: un solo núcleo (no hay procesos),
nada de archivos (no guarda campeones) y sin Esc (la pestaña se cierra sola). El bucle es
`async` porque el navegador necesita que le devuelvan el control en cada cuadro: el
`await asyncio.sleep(0)` es "dibujá esto y avisame cuando toque el próximo cuadro".

En el navegador, dibujar costaba el triple que en la compu (antes del telón y de los textos
memorizados), y en una compu lenta puede no llegar a 60 cuadros por segundo. Para que la carrera no vaya en cámara lenta, el reloj de la carrera va
separado del de la pantalla (SimClock): si un cuadro tardó el doble, se simulan dos pasos y
se dibuja una vez. La carrera da exactamente lo mismo (cada paso dura siempre 1/60 s); solo
cambia cuántos de sus momentos se llegan a ver.

Armarla y probarla (desde neural_networks, con .venv):
    python proyectos/p01_autos/web/build.py           # arma build/web (lo que se sube)
    python proyectos/p01_autos/web/build.py --serve   # y la sirve en http://localhost:8000
En la compu, sin navegador (para comparar):
    python proyectos/p01_autos/web/main.py
"""

import asyncio
import sys
import time
from pathlib import Path

import numpy as np  # noqa: F401  # primero numpy: pygbag baja cada paquete al ver su import
import pygame

HERE = Path(__file__).resolve().parent
if not (HERE / "autos").is_dir():  # en el repo, main.py vive en web/ y el paquete está arriba
    sys.path.insert(0, str(HERE.parent))

from autos.config import Config
from autos.render_evolution import KEYS, EvolutionRenderer
from autos.track import Track
from train import Train

MAX_STEPS = 3  # como mucho, pasos de carrera por cuadro dibujado (ver SimClock)
TURBO_REDRAW = 0.25  # en turbo, cada cuántos segundos se redibuja la pantalla
WEB_KEYS = [(caps, action) for caps, action in KEYS if caps != ["Esc"]]  # la pestaña no se cierra
REPORT_EVERY = 5.0  # cada cuántos segundos escribe en la consola cómo viene la velocidad
# En el navegador, sleep(0) espera al próximo cuadro de la pantalla. En la compu no espera nada:
# sin una pausa chiquita, el bucle giraría al 100% del procesador.
PAUSE = 0 if sys.platform == "emscripten" else 0.001


class SimClock:
    """Cuántos pasos de carrera tocan en cada cuadro, para que la carrera vaya a velocidad real.

    Analogía: un relator de radio que se atrasó no relata más lento; resume dos jugadas en una
    frase y sigue al ritmo del partido. Acá, si un cuadro tardó el doble de 1/60 s, tocan dos
    pasos de carrera antes de dibujar. Lo que no alcanza a hacerse queda "debido" para el
    cuadro siguiente.

    Perilla: `max_steps`. Si la compu no da ni para la carrera sola, no se le sigue debiendo
    para siempre: como mucho se ponen al día `max_steps` pasos por cuadro y la carrera va más
    lenta (si no, cada cuadro tardaría más que el anterior y la página se congelaría).
    """

    def __init__(self, dt: float, max_steps: int = MAX_STEPS):
        self.dt = dt
        self.max_steps = max_steps
        self.owed = 0.0  # tiempo de carrera que todavía no se simuló, en segundos

    def steps(self, elapsed: float) -> int:
        """Pasa `elapsed` segundos de reloj: ¿cuántos pasos de carrera hay que dar ahora?"""
        self.owed += elapsed
        due = int(self.owed / self.dt + 1e-6)  # el 1e-6: 1/60 + 1/60 tiene que dar 2, no 1.9999
        steps = min(due, self.max_steps)
        self.owed -= steps * self.dt
        if steps == self.max_steps:
            self.owed = min(self.owed, self.dt)  # lo que no se alcanzó, se pierde
        return steps


class SpeedMeter:
    """El cronómetro de la demo: a qué velocidad va la carrera y cuánto tarda cada parte.

    Escribe una línea en la consola cada REPORT_EVERY segundos (en el navegador: F12,
    Consola). "Carrera al 100%" es tiempo real: 45 segundos de tanda en 45 segundos de reloj.
    """

    def __init__(self, dt: float):
        self.dt = dt
        self.reset()

    def reset(self) -> None:
        self.frames = self.steps = 0
        self.step_time = self.draw_time = 0.0
        self.start = time.perf_counter()

    def add(self, steps: int, step_time: float, draw_time: float, alive: int) -> None:
        self.frames += 1
        self.steps += steps
        self.step_time += step_time
        self.draw_time += draw_time
        wall = time.perf_counter() - self.start
        if wall >= REPORT_EVERY:
            say(
                f"[demo] carrera al {100 * self.steps * self.dt / wall:3.0f}%   "
                f"{self.frames / wall:4.1f} cuadros/s   "
                f"paso {1000 * self.step_time / max(self.steps, 1):4.1f} ms   "
                f"dibujo {1000 * self.draw_time / self.frames:4.1f} ms   "
                f"{alive} autos en carrera"
            )
            self.reset()


def say(text: str) -> None:
    """Escribe en la terminal y, en el navegador, también en su consola (F12)."""
    print(text, flush=True)
    if sys.platform == "emscripten":  # adentro de pygbag
        import platform

        platform.window.console.log(text)


async def main() -> None:
    cfg = Config(workers=1)
    track = Track.from_name(cfg.track_name, cfg)
    pygame.init()
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Autos que aprenden a manejar")
    renderer = EvolutionRenderer(screen, track, cfg, WEB_KEYS)
    session = Train(track, cfg)  # sin save_path: en el navegador no se guarda nada
    clock = SimClock(cfg.dt)
    meter = SpeedMeter(cfg.dt)
    show_checkpoints = True
    show_sensors = True

    last = drawn = time.perf_counter()
    while True:
        changed = False  # si se tocó una tecla, hay que dibujar aunque no toque ningún paso
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                changed = True
                if event.key == pygame.K_SPACE:
                    session.paused = not session.paused
                elif event.key == pygame.K_t:
                    session.turbo = not session.turbo
                elif event.key == pygame.K_c:
                    show_checkpoints = not show_checkpoints
                elif event.key == pygame.K_v:
                    show_sensors = not show_sensors

        now = time.perf_counter()
        steps = clock.steps(now - last)
        last = now
        turbo = session.turbo or session.pending is not None
        if turbo:
            steps = 1  # el turbo ya se toma su tiempo en cada tic (ver Train._turbo_tick)

        a = time.perf_counter()
        for _ in range(steps):
            session.tick()
        b = time.perf_counter()
        # En vivo se dibuja cada cuadro que trajo pasos (con una pantalla de 144 Hz, algunos no
        # traen ninguno). En turbo la pista está tapada: redibujar de vez en cuando alcanza, y
        # el navegador usa ese tiempo para la carrera (dibujar cuesta más que un tic de turbo).
        if changed or (b - drawn >= TURBO_REDRAW if turbo else steps):
            renderer.draw(session.race.cars, session.hud(), show_checkpoints, show_sensors)
            pygame.display.flip()
            drawn = time.perf_counter()
        c = time.perf_counter()
        meter.add(steps, b - a, c - b, int(session.race.cars.alive.sum()))
        await asyncio.sleep(PAUSE)  # le devuelve el control al navegador hasta el próximo cuadro


if __name__ == "__main__":
    asyncio.run(main())
