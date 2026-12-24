"""Dibujo de la evolución: la tanda de la generación en curso y, en el panel, cómo viene.

El panel tiene tres partes: la generación en curso (cuántos siguen en carrera y el reloj), el
gráfico de todas las generaciones (el mejor y el promedio, en vueltas) y la red del que va
primero, en vivo. Como el resto del dibujo, este archivo solo mira y pinta: la evolución
(evolution.py) corre igual sin él.
"""

import math
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pygame

from autos import theme
from autos.config import Config
from autos.evolution import GenerationStats
from autos.lang import tr
from autos.render import (
    PAD,
    draw_keys,
    draw_meter,
    draw_text,
    format_lap_time,
    keys_top,
    thick_line,
)
from autos.render_race import (
    BrainDiagram,
    RaceRenderer,
    draw_next_gate,
    draw_rays,
    draw_weight_legend,
)
from autos.track import Track

# --- Medidas del panel ----------------------------------------------------------------------
DIAGRAM_HEIGHT = 160  # la red del primero (en la etapa 3 medía 228: le dejó lugar al gráfico)
CHART_HEIGHT = 142  # el gráfico entero: leyenda, curvas y números de abajo
LINE_WIDTH = 2.0  # grosor de las curvas
END_DOT = 4.0  # radio del punto al final de cada curva
END_RING = 2.0  # anillo del color del panel alrededor del punto: se despega de la otra curva
CHART_DETAIL = 3  # las curvas se dibujan 3 veces más grandes y se achican: bordes suaves
LEGEND_KEY = 18  # largo de la muestra de cada curva en la leyenda
MAX_GRIDLINES = 4  # líneas de grilla de una vuelta hasta 4 vueltas; si no, cada 2, cada 3...
VEIL_ALPHA = 170  # qué tan tapada queda la pista en turbo (255 = no se ve nada)

KEYS = [
    (["Espacio"], "pausa"),
    (["T"], "turbo: entrenar sin dibujar"),
    (["V", "C"], "rayos y checkpoints"),
    (["Esc"], "salir"),
]

# Qué está pasando, para el aviso del panel. LEAVING_TURBO: se apagó el turbo, pero la
# generación que estaba corriendo en los otros núcleos todavía no volvió.
RACING, BETWEEN, PAUSED, TURBO, LEAVING_TURBO = (
    "racing",
    "between",
    "paused",
    "turbo",
    "leaving_turbo",
)


@dataclass
class EvolutionHud:
    """Lo que muestra el panel durante la evolución."""

    generation: int  # la que se ve: la que corre o, en la pausa entre dos, la que terminó
    n_cars: int
    alive: int
    crashed: int
    stalled: int
    time: float  # segundos desde la largada de esta generación
    history: list[GenerationStats]  # las generaciones que ya terminaron
    state: str  # RACING, BETWEEN (recién terminó una), PAUSED, TURBO o LEAVING_TURBO
    workers: int  # en cuántos núcleos corre el turbo
    leader: int
    sensors: np.ndarray  # (R,) lo que ven los rayos del primero
    # El cerebro del primero, con los mismos nombres que RaceHud (lo dibuja BrainDiagram).
    hidden_w: np.ndarray  # (H, I)
    output_w: np.ndarray  # (2, H)
    inputs: np.ndarray  # (I,)
    hidden: np.ndarray  # (H,)
    decision: np.ndarray  # (2,)
    new_champion: bool = False  # la generación que terminó dio un campeón nuevo (y se guardó)


def format_laps(laps: float) -> str:
    """2.4 -> "2.4 vueltas"; 1 -> "1 vuelta"."""
    text = f"{laps:.1f}".removesuffix(".0")
    return f"{text} {'vuelta' if text == '1' else 'vueltas'}"


class EvolutionRenderer(RaceRenderer):
    """Dibuja un cuadro: la pista con la generación en curso y el panel de la evolución.

    Dibuja la pista más rápido que RaceRenderer (en el navegador, la demo web, la pista era el
    85% del tiempo de cada cuadro). La idea es la del escenógrafo: lo que no se mueve se pinta
    una vez en el telón de fondo, y en cada cuadro solo se dibuja lo que se mueve.
    - El fondo y los checkpoints van juntos en una sola lámina (antes eran dos, y la de los
      checkpoints era transparente entera: mezclar colores en toda la pista es lo más caro).
    - Un auto que quedó fuera ya no se mueve: se pinta su fantasma en el telón una sola vez,
      en vez de volver a dibujar los 200 fantasmas en cada cuadro.
    - Las láminas tienen el mismo formato de píxel que la pantalla, así copiarlas es copiar
      memoria sin traducir cada píxel (convert).
    El cuadro queda igual que con RaceRenderer: hay un test que lo compara.
    """

    def __init__(self, surface: pygame.Surface, track: Track, cfg: Config, keys=KEYS):
        super().__init__(surface, track, cfg)
        self.keys = keys  # las teclas del pie del panel (la demo web no tiene Esc)
        width = cfg.panel_width - 2 * PAD
        self.diagram = BrainDiagram(cfg, width, DIAGRAM_HEIGHT)
        self.chart = ScoreChart(width, CHART_HEIGHT)
        self.veil = make_turbo_veil(cfg)  # se hace una vez: es una lámina del tamaño de la pista
        with_gates = self.background.copy()
        with_gates.blit(self.gates_layer, (0, 0))
        self.backdrops = {  # el telón vacío, con y sin checkpoints
            True: with_gates.convert(surface),
            False: self.background.convert(surface),
        }
        self._scene: pygame.Surface | None = None  # el telón de esta tanda, con sus fantasmas
        self._scene_of = None  # de qué autos es ese telón (otra tanda = otro telón)
        self._scene_gates = True
        self._painted = np.zeros(0, dtype=bool)  # qué fantasmas ya están en el telón

    def draw_scene(
        self,
        cars,
        leader: int,
        sensors: np.ndarray,
        show_checkpoints: bool = True,
        show_sensors: bool = True,
    ) -> None:
        """La pista con todos los autos y los rayos del primero, como RaceRenderer.draw_scene."""
        if cars is not self._scene_of or show_checkpoints != self._scene_gates:
            self._scene = self.backdrops[show_checkpoints].copy()
            self._scene_of, self._scene_gates = cars, show_checkpoints
            self._painted = np.zeros(len(cars.alive), dtype=bool)
        # Los que quedaron fuera desde el cuadro anterior pasan al telón. El primero no: va
        # arriba de todo, así que se dibuja aparte (y pasa al telón cuando deja de ser primero).
        new = ~cars.alive & ~self._painted
        new[leader] = False
        for i in np.flatnonzero(new):
            self._blit_car(self.ghost_car, cars, i, self._scene)
        self._painted |= new

        self.surface.blit(self._scene, (0, 0))
        if show_checkpoints:
            draw_next_gate(self.surface, self.track, cars, leader, self.cfg)
        for i in np.flatnonzero(cars.alive):
            if i != leader:
                self._blit_car(self.field_car, cars, i)
        if show_sensors and cars.alive[leader]:
            draw_rays(self.surface, cars, leader, sensors, self.cfg, self.markers)
        if cars.alive[leader]:
            self._blit_car(self.leader_car, cars, leader)
        elif not self._painted[leader]:
            self._blit_car(self.ghost_car, cars, leader)

    def draw(self, cars, hud: EvolutionHud, show_checkpoints=True, show_sensors=True) -> None:
        self.draw_scene(cars, hud.leader, hud.sensors, show_checkpoints, show_sensors)
        if hud.state in (TURBO, LEAVING_TURBO):
            draw_turbo_veil(self.surface, hud, self.cfg, self.veil)
        draw_evolution_panel(self.surface, hud, self.cfg, self.diagram, self.chart, self.keys)


def make_turbo_veil(cfg: Config) -> pygame.Surface:
    """La lámina semitransparente que tapa la pista en turbo."""
    veil = pygame.Surface((cfg.window_width - cfg.panel_width, cfg.window_height), pygame.SRCALPHA)
    veil.fill((*theme.PANEL, VEIL_ALPHA))
    return veil


def draw_turbo_veil(
    surface: pygame.Surface, hud: EvolutionHud, cfg: Config, veil: pygame.Surface | None = None
) -> None:
    """En turbo la pista queda tapada: la generación corre en otros núcleos, sin dibujarse."""
    width = cfg.window_width - cfg.panel_width
    surface.blit(veil or make_turbo_veil(cfg), (0, 0))
    center = width / 2, cfg.window_height / 2
    for text, size, ink, dy in (
        (tr("Entrenando sin dibujar"), 28, theme.INK, -18),
        (tr("Generación {n} en marcha", n=hud.generation), 16, theme.INK_SOFT, 18),
    ):
        image = theme.font(size).render(text, True, ink)
        surface.blit(image, image.get_rect(center=(center[0], center[1] + dy)))


# --- El gráfico de las generaciones ---------------------------------------------------------


class ScoreChart:
    """El gráfico del panel: hasta dónde llegó el mejor y el promedio de cada generación.

    Eje de abajo: las generaciones. Eje de la izquierda: vueltas (el puntaje). Azul el mejor,
    gris el promedio. Con la élite, la curva azul nunca baja: el mejor de una generación pasa
    intacto a la siguiente y vuelve a hacer exactamente lo mismo.

    Cambia solo cuando termina una generación, así que se dibuja una vez por generación.
    """

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        small = theme.font(14)
        self.text_height = small.get_height()
        self.plot_left = small.size("10")[0] + 8  # lugar para los números de la izquierda
        self.plot_right = width - (2 * (END_DOT + END_RING) + 4 + small.size("10.0")[0])
        self.plot_top = self.text_height + 14  # abajo de la leyenda
        self.plot_bottom = height - self.text_height - 8  # arriba de los números de abajo
        self._for: tuple | None = None
        self._image: pygame.Surface | None = None

    def image(self, history: list[GenerationStats]) -> pygame.Surface:
        """El gráfico entero para este historial (se guarda el último)."""
        key = tuple((s.best, s.mean) for s in history)
        if key != self._for:
            self._image = self._draw(history)
            self._for = key
        return self._image

    def draw(self, surface: pygame.Surface, x: float, y: float, history: list) -> float:
        """Dibuja el gráfico con la esquina de arriba en (x, y). Devuelve dónde termina."""
        surface.blit(self.image(history), (x, y))
        return y + self.height

    def scale(self, history: list[GenerationStats]) -> tuple[float, float]:
        """Hasta cuántas vueltas llega el eje y cada cuántas va una línea de grilla."""
        top = max([1.0] + [s.best for s in history])
        step = max(1, math.ceil(math.ceil(top) / MAX_GRIDLINES))
        return math.ceil(top / step) * step, step

    def points(self, history: list[GenerationStats], values: list[float]) -> np.ndarray:
        """Dónde va cada valor dentro del gráfico: (G, 2), en píxeles."""
        top, _ = self.scale(history)
        n = len(values)
        span = self.plot_right - self.plot_left
        x = self.plot_left + (np.arange(n) / (n - 1) * span if n > 1 else np.zeros(n))
        y = self.plot_bottom - np.asarray(values) / top * (self.plot_bottom - self.plot_top)
        return np.stack([x, y], axis=1)

    def _draw(self, history: list[GenerationStats]) -> pygame.Surface:
        small = theme.font(14)
        image = pygame.Surface((self.width, self.height))
        image.fill(theme.PANEL)

        # Leyenda: una muestra de cada curva con su nombre.
        x, middle = 0, self.text_height / 2
        for color, word in ((theme.LEADER, "el mejor"), (theme.AVERAGE, "el promedio")):
            thick_line(image, color, (x, middle), (x + LEGEND_KEY, middle), LINE_WIDTH)
            x += LEGEND_KEY + 6
            label = small.render(tr(word), True, theme.INK_SOFT, theme.PANEL)
            image.blit(label, (x, 0))
            x += label.get_width() + 16

        # Grilla: una línea finita por vuelta (o cada 2, si son muchas), con su número.
        top, step = self.scale(history)
        for laps in np.arange(0, top + step / 2, step):
            gy = round(self.plot_bottom - laps / top * (self.plot_bottom - self.plot_top))
            pygame.draw.line(image, theme.RULE, (self.plot_left, gy), (self.plot_right, gy))
            label = small.render(f"{laps:.0f}", True, theme.INK_SOFT, theme.PANEL)
            image.blit(label, label.get_rect(midright=(self.plot_left - 6, gy)))

        # Abajo: de qué generación a qué generación.
        bottom = self.height - self.text_height
        word = small.render(tr("generación"), True, theme.INK_SOFT, theme.PANEL)
        mid = (self.plot_left + self.plot_right) / 2
        image.blit(word, word.get_rect(midtop=(mid, bottom)))
        if not history:
            words = tr("Aparece al terminar la generación 1")
            note = small.render(words, True, theme.INK_SOFT)
            image.blit(note, note.get_rect(center=(mid, (self.plot_top + self.plot_bottom) / 2)))
            return image
        first = small.render("1", True, theme.INK_SOFT, theme.PANEL)
        image.blit(first, (self.plot_left, bottom))
        if len(history) > 1:
            last = small.render(str(len(history)), True, theme.INK_SOFT, theme.PANEL)
            image.blit(last, last.get_rect(topright=(self.plot_right, bottom)))

        # Las curvas: primero el promedio y arriba el mejor.
        best = self.points(history, [s.best for s in history])
        mean = self.points(history, [s.mean for s in history])
        image.blit(self._curves([(mean, theme.AVERAGE), (best, theme.LEADER)]), (0, 0))

        # El valor al final de cada curva. Si quedan muy juntos, solo el del mejor: correrlos
        # para que no se pisen los despegaría de su curva (la leyenda ya dice cuál es cuál).
        ends = [(best[-1], history[-1].best)]
        if abs(best[-1, 1] - mean[-1, 1]) >= self.text_height:
            ends.append((mean[-1], history[-1].mean))
        for (ex, ey), value in ends:
            label = small.render(f"{value:.1f}", True, theme.INK, theme.PANEL)
            left = round(ex + END_DOT + END_RING + 4)
            image.blit(label, label.get_rect(midleft=(left, round(ey))))
        return image

    def _curves(self, series: list[tuple[np.ndarray, tuple]]) -> pygame.Surface:
        """Las curvas de 2 px y el punto del final, con bordes suaves, en una capa transparente."""
        k = CHART_DETAIL
        big = pygame.Surface((self.width * k, self.height * k), pygame.SRCALPHA)
        big.fill((*theme.PANEL, 0))  # fondo transparente del color del panel: bordes limpios
        for points, color in series:
            scaled = points * k
            for start, end in pairwise(scaled):
                thick_line(big, color, start, end, LINE_WIDTH * k)
            for point in scaled[1:-1]:  # uniones redondas
                pygame.draw.circle(big, color, point, LINE_WIDTH * k / 2)
            pygame.draw.circle(big, theme.PANEL, scaled[-1], (END_DOT + END_RING) * k)
            pygame.draw.circle(big, color, scaled[-1], END_DOT * k)
        return pygame.transform.smoothscale(big, (self.width, self.height))


# --- El panel ------------------------------------------------------------------------------


def draw_evolution_panel(
    surface: pygame.Surface,
    hud: EvolutionHud,
    cfg: Config,
    diagram: BrainDiagram,
    chart: ScoreChart,
    keys=KEYS,
) -> float:
    """El panel de la derecha durante la evolución. Devuelve dónde termina lo de arriba (para
    los tests: no tiene que pisar la lista de teclas)."""
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    inner_width = cfg.panel_width - 2 * PAD
    half = inner_width // 2

    y = PAD
    y = draw_text(surface, tr("Generación {n}", n=hud.generation), 28, theme.INK, x, y)
    name = cfg.track_name.capitalize()
    subtitle = tr("Circuito {track}, {n} autos", track=name, n=hud.n_cars)
    y = draw_text(surface, subtitle, 16, theme.INK_SOFT, x, y + 2)

    # La generación en curso: cuántos siguen en carrera y el reloj.
    y += 14
    draw_text(surface, tr("En carrera"), 16, theme.INK_SOFT, x, y)
    limit = tr("Tiempo, de {t}", t=format_lap_time(cfg.race_seconds))
    y = draw_text(surface, limit, 16, theme.INK_SOFT, x + half, y)
    alive = theme.font(26).render(str(hud.alive), True, theme.INK, theme.PANEL)
    surface.blit(alive, (x, y))
    of = theme.font(16).render(tr("de {n}", n=hud.n_cars), True, theme.INK_SOFT, theme.PANEL)
    baseline = y + theme.font(26).get_ascent()  # "de 200" apoyado en la misma línea de base
    surface.blit(of, (x + alive.get_width() + 6, baseline - theme.font(16).get_ascent()))
    y = draw_text(surface, format_lap_time(hud.time), 26, theme.INK, x + half, y)
    y += 6
    draw_meter(surface, x, y, inner_width, hud.alive / hud.n_cars)
    y += 14
    draw_text(surface, tr("Chocaron {n}", n=hud.crashed), 14, theme.INK_SOFT, x, y)
    y = draw_text(surface, tr("Sin avanzar {n}", n=hud.stalled), 14, theme.INK_SOFT, x + half, y)

    # Todas las generaciones: el gráfico y dos números.
    y += 12
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    y = draw_text(surface, tr("Vueltas por generación"), 16, theme.INK_SOFT, x, y)
    y = chart.draw(surface, x, y + 8, hud.history) + 10
    last = hud.history[-1] if hud.history else None
    best_lap = min((s.best_lap for s in hud.history), default=math.inf)
    lapped = tr("{a} de {n}", a=last.lapped, n=hud.n_cars) if last else None
    stats = [
        (0, tr("Dieron la vuelta"), lapped),
        (half, tr("Mejor vuelta"), format_lap_time(best_lap) if best_lap < math.inf else None),
    ]
    bottom = y
    for offset, label, value in stats:
        label_end = draw_text(surface, label, 16, theme.INK_SOFT, x + offset, y)
        ink = theme.INK if value else theme.INK_SOFT
        text = value or format_lap_time(None)
        bottom = max(bottom, draw_text(surface, text, 22, ink, x + offset, label_end))
    y = bottom + 12

    # El cerebro del que va primero, en vivo.
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    y = draw_text(surface, tr("El cerebro del que va primero"), 16, theme.INK_SOFT, x, y)
    y = diagram.draw(surface, x, y + 6, hud) + 6

    notice = notice_for(hud)
    if notice:
        top = y
        y = draw_text(surface, notice[0], 16, theme.INK, x + 14, y)
        y = draw_text(surface, notice[1], 16, theme.INK_SOFT, x + 14, y + 2)
        pygame.draw.rect(surface, theme.LEADER, (x, top + 2, 4, y - top - 2), border_radius=2)
    else:
        y = draw_weight_legend(surface, x, y)

    draw_keys(surface, keys, x, cfg.window_height - PAD)
    return y


def notice_for(hud: EvolutionHud) -> tuple[str, str] | None:
    """El aviso de dos renglones abajo de la red, según lo que está pasando (o None)."""
    between = tr("Nuevo campeón: quedó guardado." if hud.new_champion else "Ya largan sus hijos.")
    if hud.workers > 1:
        turbo = tr("Turbo: corre en {n} núcleos a la vez.", n=hud.workers)
    else:  # un solo núcleo (la demo web: en el navegador no hay procesos)
        turbo = tr("Turbo: entrena sin dibujar.")
    return {
        PAUSED: (tr("En pausa."), tr("Espacio para seguir.")),
        BETWEEN: (tr("Terminó la generación {n}.", n=hud.generation), between),
        TURBO: (turbo, tr("T para volver a mirar.")),
        LEAVING_TURBO: (
            tr("Turbo apagado: termina esta generación"),
            tr("y después se ve en vivo."),
        ),
    }.get(hud.state)


def evolution_keys_top(cfg: Config) -> float:
    """Dónde empieza la lista de teclas del panel de la evolución."""
    return keys_top(KEYS, cfg.window_height - PAD)
