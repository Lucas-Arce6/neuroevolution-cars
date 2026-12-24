# /// script
# dependencies = ["numpy"]
# ///
r"""La demo web: la evolución en vivo en el navegador, con pygbag (Python en WebAssembly).

Es la ventana de train.py con lo que el navegador no tiene: un solo núcleo (no hay procesos),
nada de archivos (no guarda campeones) y sin Esc (la pestaña se cierra sola). Y suma dos cosas:
- **El auto ya entrenado** (PaceCar): los 200 de la generación 1 chocan enseguida, y quien mira
  medio minuto se iría sin ver a nadie manejar. El campeón de la generación 17 larga con ellos,
  en amarillo, para que se vea desde el primer segundo adónde van a llegar.
- **El teléfono con la página** (Page): la página que rodea la demo (web/page/) elige el idioma
  y tiene botones para quien mira desde el celular, que no tiene teclas.

El bucle es `async` porque el navegador necesita que le devuelvan el control en cada cuadro: el
`await asyncio.sleep(0)` es "dibujá esto y avisame cuando toque el próximo cuadro".

En el navegador, dibujar costaba el triple que en la compu (antes del telón y de los textos
memorizados), y en una compu lenta puede no llegar a 60 cuadros por segundo. Para que la carrera
no vaya en cámara lenta, su reloj va separado del de la pantalla (SimClock): si un cuadro tardó el
doble, se simulan dos pasos y se dibuja una vez. La carrera da exactamente lo mismo (cada paso dura siempre 1/60 s); solo
cambia cuántos de sus momentos se llegan a ver.

Armarla y probarla (desde neural_networks, con .venv):
    python proyectos/p01_autos/web/build.py           # arma build/site (lo que se sube)
    python proyectos/p01_autos/web/build.py --serve   # y la sirve en http://127.0.0.1:8000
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
# Armada, main.py vive junto a autos/ y champions/; en el repo, en web/, un piso más abajo.
ROOT = HERE if (HERE / "autos").is_dir() else HERE.parent
if ROOT != HERE:
    sys.path.insert(0, str(ROOT))

from autos import lang, theme
from autos.config import Config
from autos.race import Race
from autos.render import CarSprites
from autos.render_evolution import KEYS, LEAVING_TURBO, TURBO, EvolutionRenderer
from autos.storage import Champion, load_champion
from autos.track import Track
from train import Train

PACE_BRAIN = ROOT / "champions" / "parque-gen17.npz"  # el que también maneja en otra pista
PACE_LABEL = {"es": "Ya entrenado", "en": "Already trained"}
CATCH_UP = 10  # como mucho, pasos por cuadro para que el entrenado alcance a la tanda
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
        """El auto amarillo y su cartelito, siempre adentro de la pista (no pisa el panel)."""
        cars = self.race.cars
        center = (round(cars.x[0]), round(cars.y[0]))
        sprite = self.sprites.facing(cars.heading[0])
        surface.blit(sprite, sprite.get_rect(center=center))
        text = theme.font(14).render(PACE_LABEL[lang.current()], True, theme.INK, theme.PANEL)
        box = text.get_rect(center=(center[0], center[1] - 26)).inflate(14, 6)
        box.clamp_ip((4, 4, self.cfg.window_width - self.cfg.panel_width - 8, 9999))
        pygame.draw.rect(surface, theme.PANEL, box, border_radius=4)
        surface.blit(text, text.get_rect(center=box.center))


class Page:
    """El teléfono entre la demo y la página que la rodea (web/page/). En la compu no hay página.

    La página deja las teclas de sus botones en `window.demoActions` ("t", "v"...) y la demo las
    lee en cada cuadro; la demo avisa con `window.demoReady` que ya dibujó el primero, y la página
    saca el cartel de carga. El idioma viene en la dirección (`?lang=en`) y, si se cambia con la demo
    andando, como una tecla más (LANGUAGE_ACTIONS): la carrera sigue por donde iba.
    """

    def __init__(self):
        self.window = None
        if sys.platform == "emscripten":  # adentro de pygbag
            import platform

            self.window = platform.window
            self.window.demoActions = ""

    def language(self) -> str:
        """Inglés, salvo que la página pida castellano: el link se manda a gente de afuera."""
        return "es" if self.window and "lang=es" in str(self.window.location.search) else "en"

    def actions(self) -> str:
        """Las teclas que se apretaron en los botones de la página desde el cuadro anterior."""
        pressed = str(self.window.demoActions) if self.window else ""
        if pressed:
            self.window.demoActions = ""
        return pressed

    def ready(self) -> None:
        if self.window:
            self.window.demoReady = True


# Las mismas letras que manda la página (web/page/page.js): "s" es la pausa, la barra espaciadora.
KEY_ACTIONS = {pygame.K_SPACE: "s", pygame.K_t: "t", pygame.K_c: "c", pygame.K_v: "v"}
# Y las que manda el botón del idioma: van en mayúscula para no pisar a las de arriba.
LANGUAGE_ACTIONS = {"E": "en", "S": "es"}


async def main() -> None:
    page = Page()
    lang.use(page.language())
    cfg = Config(workers=1)
    track = Track.from_name(cfg.track_name, cfg)
    pygame.init()
    screen = pygame.display.set_mode((cfg.window_width, cfg.window_height))
    pygame.display.set_caption("Autos que aprenden a manejar")
    renderer = EvolutionRenderer(screen, track, cfg, WEB_KEYS)
    session = Train(track, cfg)  # sin save_path: en el navegador no se guarda nada
    pace = PaceCar(load_champion(PACE_BRAIN), track, cfg)
    clock = SimClock(cfg.dt)
    meter = SpeedMeter(cfg.dt)
    show_checkpoints = True
    show_sensors = True

    last = drawn = time.perf_counter()
    while True:
        actions = page.actions()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN:
                actions += KEY_ACTIONS.get(event.key, "")
        for action in actions:  # da igual si vino de una tecla o de un botón de la página
            if action == "s":
                session.paused = not session.paused
            elif action == "t":
                session.turbo = not session.turbo
            elif action == "c":
                show_checkpoints = not show_checkpoints
            elif action == "v":
                show_sensors = not show_sensors
            elif action in LANGUAGE_ACTIONS:
                lang.use(LANGUAGE_ACTIONS[action])
                # Uno nuevo: el anterior ya dibujó sus leyendas en el otro idioma.
                renderer = EvolutionRenderer(screen, track, cfg, WEB_KEYS)

        now = time.perf_counter()
        steps = clock.steps(now - last)
        last = now
        turbo = session.turbo or session.pending is not None
        if turbo:
            steps = 1  # el turbo ya se toma su tiempo en cada tic (ver Train._turbo_tick)

        a = time.perf_counter()
        for _ in range(steps):
            session.tick()
        if not turbo:
            pace.follow(session.race)
        b = time.perf_counter()
        # En vivo se dibuja cada cuadro que trajo pasos (con una pantalla de 144 Hz, algunos no
        # traen ninguno). En turbo la pista está tapada: redibujar de vez en cuando alcanza, y
        # el navegador usa ese tiempo para la carrera (dibujar cuesta más que un tic de turbo).
        if actions or (b - drawn >= TURBO_REDRAW if turbo else steps):
            hud = session.hud()
            renderer.draw(session.race.cars, hud, show_checkpoints, show_sensors)
            if hud.state not in (TURBO, LEAVING_TURBO) and not pace.behind(session.race):
                pace.draw(screen)
            pygame.display.flip()
            page.ready()
            drawn = time.perf_counter()
        c = time.perf_counter()
        meter.add(steps, b - a, c - b, int(session.race.cars.alive.sum()))
        await asyncio.sleep(PAUSE)  # le devuelve el control al navegador hasta el próximo cuadro


if __name__ == "__main__":
    asyncio.run(main())
