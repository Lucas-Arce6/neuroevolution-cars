# /// script
# dependencies = ["numpy"]
# ///
r"""La demo web: la evolución en vivo en el navegador, con pygbag (Python en WebAssembly).

Es la ventana de train.py con lo que el navegador no tiene: un solo núcleo (no hay procesos),
nada de archivos (no guarda campeones) y sin Esc (la pestaña se cierra sola). Acá Python corre la
carrera y dibuja la pista; los números y la red del que va primero los dibuja la página que la rodea
(web/page/), que así se leen bien en cualquier pantalla. Y suma tres cosas:
- **Elegir la generación** (tape.py): el entrenamiento está anotado, así que se puede ver correr la 1 o
  la 20 sin esperar a que se entrene. Desde la que se elige, la evolución sigue en vivo.
- **El auto ya entrenado** (PaceCar): los 200 de la generación 1 chocan enseguida, y quien mira
  medio minuto se iría sin ver a nadie manejar. El campeón de la generación 17 larga con ellos,
  en amarillo, para que se vea desde el primer segundo adónde van a llegar.
- **El teléfono con la página** (Page): por ahí la página manda los pedidos (pausa, sensores, una
  generación) y la demo le cuenta cómo viene la carrera.

El bucle es `async` porque el navegador necesita que le devuelvan el control en cada cuadro: el
`await asyncio.sleep(0)` es "dibujá esto y avisame cuando toque el próximo cuadro".

En el navegador, dibujar costaba el triple que en la compu, y en una compu lenta puede no llegar a 60
cuadros por segundo. Para que la carrera no vaya en cámara lenta, su reloj va separado del de la
pantalla (SimClock): si un cuadro tardó el doble, se simulan dos pasos y se dibuja una vez. La carrera
da exactamente lo mismo (cada paso dura siempre 1/60 s); solo cambia cuántos de sus momentos se
llegan a ver.

Armarla y probarla (desde la carpeta del repo, con .venv):
    python web/build.py           # arma build/site (lo que se sube)
    python web/build.py --serve   # y la sirve en http://127.0.0.1:8000
En la compu, sin navegador (la pista sola; Espacio es la pausa y V, los sensores):
    python web/main.py
"""

import asyncio
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np  # primero numpy: pygbag baja cada paquete al ver su import
import pygame

HERE = Path(__file__).resolve().parent
# Armada, main.py vive junto a autos/ y champions/; en el repo, en web/, un piso más abajo.
ROOT = HERE if (HERE / "autos").is_dir() else HERE.parent
if ROOT != HERE:
    sys.path.insert(0, str(ROOT))

if str(HERE) not in sys.path:  # tape.py está al lado de main.py
    sys.path.insert(0, str(HERE))

import tape

from autos import theme
from autos.brain import Brains
from autos.config import Config
from autos.evolution import GenerationStats
from autos.race import Race, RaceResult
from autos.render import CarSprites
from autos.render_evolution import PAUSED, EvolutionRenderer
from autos.storage import Champion, load_champion
from autos.track import Track
from train import Train

PACE_BRAIN = ROOT / "champions" / "parque-gen17.npz"  # el que también maneja en otra pista
CATCH_UP = 10  # como mucho, pasos por cuadro para que el entrenado alcance a la tanda
MAX_STEPS = 3  # como mucho, pasos de carrera por cuadro dibujado (ver SimClock)
# El pasto es el de la página (--room y --stripe en page.css): la pista queda pintada sobre ella.
LAWN = (0x2F, 0x4C, 0x27)
LAWN_STRIPE = (0x35, 0x55, 0x2C)
TELL_PROGRESS = 0.2  # cada cuántos segundos le cuenta a la página hasta dónde llegó cada auto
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


class PaceCar:
    """El auto ya entrenado: larga con cada generación y no participa de la evolución.

    Analogía: el auto de seguridad. Da las vueltas en la misma pista y al mismo tiempo, pero no
    figura en la clasificación: no suma puntaje, no tiene hijos y nadie choca con él. La
    evolución da exactamente lo mismo con o sin él (hay un test).

    Recibe el campeón y, en cada cuadro, la tanda que se ve (`follow`); devuelve nada: corre su
    propia tanda de un solo auto hasta el mismo segundo. Perilla: `PACE_BRAIN`, qué cerebro usa.
    Síntoma si anda mal: larga corrido de los demás (no se reinició con la generación).
    """

    def __init__(self, champion: Champion, track: Track, cfg: Config):
        self.champion, self.track, self.cfg = champion, track, cfg
        self.sprites = CarSprites(cfg, theme.PACE)
        self.race = Race(champion.brains, track, cfg)
        self._with: Race | None = None  # con qué tanda largó

    def follow(self, race: Race) -> None:
        """Se pone en el mismo segundo que `race` (y larga de nuevo si `race` es otra tanda)."""
        if race is not self._with:
            self._with = race
            self.race = Race(self.champion.brains, self.track, self.cfg)
        for _ in range(CATCH_UP):
            if self.race.done or not self.behind(race):
                return
            self.race.step()

    def behind(self, race: Race) -> bool:
        return self.race.time < race.time - self.cfg.dt / 2

    def draw(self, surface: pygame.Surface) -> None:
        """El auto amarillo. Su cartelito lo pone la página, que sabe en qué idioma está."""
        cars = self.race.cars
        sprite = self.sprites.facing(cars.heading[0])
        surface.blit(sprite, sprite.get_rect(center=(round(cars.x[0]), round(cars.y[0]))))


class Page:
    """El teléfono entre la demo y la página que la rodea (web/page/page.js).

    Son variables de la ventana del navegador. La página deja sus pedidos en `demoActions`, separados
    por espacios: "pause", "sensors" o un número, que es la generación que quiere ver. La demo deja:
    - `demoReady`: ya dibujó el primer cuadro (la página saca la espera).
    - `demoState`: la carrera en este cuadro (cuántos siguen, el reloj, qué ve y qué decide el primero).
    - `demoBrain`: los pesos del que va primero. Solo cuando cambia: un auto no aprende en carrera.
    - `demoProgress`: hasta dónde llegó cada auto, unas veces por segundo y al terminar.

    Viajan como texto (JSON): es lo que se entiende igual de los dos lados. En la compu no hay página
    (`window` es None) y no hace nada.
    """

    def __init__(self, window=None):
        self.window = window
        if window is not None:
            window.demoActions = ""

    def actions(self) -> list[str]:
        """Lo que se pidió con los botones de la página desde el cuadro anterior."""
        asked = str(self.window.demoActions) if self.window else ""
        if asked:
            self.window.demoActions = ""
        return asked.split()

    def tell(self, name: str, what: dict) -> None:
        if self.window:
            setattr(self.window, name, json.dumps(what, separators=(",", ":")))

    def ready(self) -> None:
        if self.window:
            self.window.demoReady = True


class Rerun(Train):
    """La evolución de la demo: las generaciones anotadas se cierran con sus puntajes anotados.

    En otra compu, la última cifra de una cuenta puede cambiar un choque y, con un solo puntaje
    distinto, los padres serían otros: la 21 que larga después de la 20 ya no sería la de la tira.
    """

    def __init__(self, track: Track, cfg: Config, notes: np.ndarray):
        super().__init__(track, cfg)  # sin save_path: en el navegador no se guarda nada
        self.notes = notes

    def close_generation(self, result: RaceResult | None = None) -> GenerationStats:
        generation = self.evolution.generation
        if generation <= len(self.notes):
            raced = result or self.evolution.race.result()
            result = replace(raced, progress=self.notes[generation - 1])
        return super().close_generation(result)


class Demo:
    """La demo entera, cuadro por cuadro: la evolución, el auto entrenado, el dibujo y la página.

    Recibe la pantalla donde dibujar y la página (`Page`). `frame(elapsed)` avanza la carrera lo que
    corresponde a esos segundos de reloj, dibuja y le cuenta a la página. No sabe si está en un
    navegador, y por eso se puede probar sin uno.

    Al elegir una generación (`show`) se arma con el cuaderno del entrenamiento (tape.py). Las que
    vienen después de la última anotada solo existieron en esta visita: de esas guarda los cerebros y
    por dónde iba el sorteo, para que la que sigue también sea la misma.
    Síntoma si anda mal: la generación 20 choca toda, como la 1 (se cruzaron con otros puntajes).
    """

    def __init__(self, screen: pygame.Surface, cfg: Config, page: Page):
        self.screen, self.cfg, self.page = screen, cfg, page
        theme.GRASS, theme.GRASS_STRIPE = LAWN, LAWN_STRIPE
        self.track = Track.from_name(cfg.track_name, cfg)
        self.renderer = EvolutionRenderer(screen, self.track, cfg)
        self.pace = PaceCar(load_champion(PACE_BRAIN), self.track, cfg)
        self.clock = SimClock(cfg.dt)
        self.tape = tape.read()
        self.session = Rerun(self.track, cfg, self.tape)
        self.later: dict[int, tuple[Brains, dict]] = {}  # las nacidas después de la última anotada
        self.show_sensors = True
        self._told_brain: tuple | None = None
        self._told_progress = (None, 0.0)  # de qué tanda y en qué segundo

    def show(self, generation: int) -> None:
        """Pone en la largada la generación que se pidió. Si no existe, no hace nada."""
        if generation in self.later:
            evolution = tape.evolution_at(len(self.tape) + 1, self.tape, self.track, self.cfg)
            brains, dice = self.later[generation]
            evolution.rng.bit_generator.state = dice
            evolution.generation = generation
            evolution.race = Race(brains, self.track, self.cfg)
        elif 1 <= generation <= len(self.tape):
            evolution = tape.evolution_at(generation, self.tape, self.track, self.cfg)
        else:
            return
        self.session.evolution = evolution
        self.session.finished = None  # si la anterior estaba terminada, deja de estar en pantalla
        self.session.waiting = 0.0
        self.session.paused = False  # quien elige una generación quiere verla correr

    def act(self, action: str) -> None:
        if action == "pause":
            self.session.paused = not self.session.paused
        elif action == "sensors":
            self.show_sensors = not self.show_sensors
        elif action.isdecimal():
            self.show(int(action))

    def frame(self, elapsed: float) -> tuple[int, float, float]:
        """Un cuadro. Devuelve cuántos pasos dio y cuánto tardó en correr y en dibujar."""
        actions = self.page.actions()
        for action in actions:
            self.act(action)
        a = time.perf_counter()
        steps = self.clock.steps(elapsed)
        for _ in range(steps):
            self.session.tick()
        evolution = self.session.evolution
        if evolution.generation > len(self.tape):
            born = evolution.race.brains, evolution.rng.bit_generator.state
            self.later[evolution.generation] = born
        self.pace.follow(self.session.race)
        b = time.perf_counter()
        # Se dibuja cada cuadro que trajo pasos: con una pantalla de 144 Hz, algunos no traen ninguno.
        if steps or actions:
            self.draw()
        return steps, b - a, time.perf_counter() - b

    def draw(self) -> None:
        hud = self.session.hud()
        race = self.session.race
        self.renderer.draw_scene(race.cars, hud.leader, hud.sensors, True, self.show_sensors)
        together = not self.pace.behind(race)
        if together:
            self.pace.draw(self.screen)
        pygame.display.flip()
        self.tell(hud, race, self.pace.race.cars if together else None)
        self.page.ready()

    def tell(self, hud, race: Race, pace) -> None:
        """Le cuenta a la página lo que cambió."""
        self.page.tell(
            "demoState",
            {
                "generation": hud.generation,
                "alive": hud.alive,
                "time": round(race.time, 2),
                "over": race.done,
                "paused": hud.state == PAUSED,
                "sensors": self.show_sensors,
                "inputs": np.round(hud.inputs, 3).tolist(),
                "hidden": np.round(hud.hidden, 3).tolist(),
                "decision": np.round(hud.decision, 3).tolist(),
                "pace": pace and [round(float(pace.x[0]), 1), round(float(pace.y[0]), 1)],
            },
        )
        if (race, hud.leader) != self._told_brain:
            self._told_brain = (race, hud.leader)
            weights = {"hidden": hud.hidden_w, "output": hud.output_w}
            self.page.tell("demoBrain", {k: np.round(w, 3).tolist() for k, w in weights.items()})
        told_race, when = self._told_progress
        waited = race.time - when >= TELL_PROGRESS or (race.done and race.time > when)
        if told_race is not race or waited:
            self._told_progress = (race, race.time)
            progress = race.cars.best_progress.tolist()
            told = {"generation": hud.generation, "over": race.done, "progress": progress}
            self.page.tell("demoProgress", told)


KEY_ACTIONS = {pygame.K_SPACE: "pause", pygame.K_v: "sensors"}  # para quien la corre en la compu


def browser_window():
    """La ventana del navegador, o None en la compu."""
    if sys.platform != "emscripten":
        return None
    import platform  # adentro de pygbag, este `platform` es el puente con la página

    return platform.window


async def main() -> None:
    cfg = Config(workers=1)
    pygame.init()
    # Solo la pista: el panel de la ventana de train.py acá lo dibuja la página.
    screen = pygame.display.set_mode((cfg.window_width - cfg.panel_width, cfg.window_height))
    pygame.display.set_caption("Autos que aprenden a manejar")
    demo = Demo(screen, cfg, Page(browser_window()))
    meter = SpeedMeter(cfg.dt)
    last = time.perf_counter()
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN and event.key in KEY_ACTIONS:
                demo.act(KEY_ACTIONS[event.key])
        now = time.perf_counter()
        steps, step_time, draw_time = demo.frame(now - last)
        last = now
        meter.add(steps, step_time, draw_time, int(demo.session.race.cars.alive.sum()))
        await asyncio.sleep(PAUSE)  # le devuelve el control al navegador hasta el próximo cuadro


if __name__ == "__main__":
    asyncio.run(main())
