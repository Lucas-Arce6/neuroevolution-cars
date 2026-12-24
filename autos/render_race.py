"""Dibujo de una tanda: 200 autos en la pista y, en el panel, el cerebro del que va primero.

Igual que render.py, este archivo solo mira el estado y lo pinta: la tanda (race.py) corre
igual con o sin él.
"""

import math
from dataclasses import dataclass

import numpy as np
import pygame

from autos import theme
from autos.brain import PEDAL, STEER, n_inputs
from autos.car import Cars
from autos.config import Config
from autos.lang import tr
from autos.render import (
    PAD,
    CarSprites,
    RayMarkers,
    build_gates_layer,
    build_track_surface,
    dot_sprite,
    draw_keys,
    draw_meter,
    draw_next_gate,
    draw_rays,
    draw_text,
    format_lap_time,
    keys_top,
    thick_line,
)
from autos.sensors import ray_angles
from autos.track import Track

# --- Medidas de la red en el panel ---------------------------------------------------------
DIAGRAM_HEIGHT = 228  # alto del dibujo de la red
HEADER_GAP = 22  # lugar arriba de las columnas para "ve", "opina", "decide"
NODE_RADIUS = 7.0  # radio de cada neurona (se achica si hay muchas)
NODE_RING = 1.5
WEIGHT_FULL = 2.5  # un peso de 2.5 o más (para cualquier lado) se dibuja con el trazo más grueso
EDGE_WIDTH = (0.6, 4.0)  # grosor del peso más débil y del más fuerte, en píxeles
EDGE_ALPHA = (45, 230)  # transparencia del más débil y del más fuerte (255 = sólido)
NODE_LEVELS = 10  # las neuronas se pintan con 10 intensidades por color (más no se nota)
EDGES_DETAIL = 3  # los pesos se dibujan 3 veces más grandes y se achican: bordes suaves
LEGEND_SWATCH = 18  # largo de la muestra de color de la leyenda
OUTPUT_SIZE = 18  # tamaño de letra de lo que decide el cerebro (volante y pedal)
OUTPUT_GAP = 8  # espacio entre las neuronas de salida y su texto

KEYS = [
    (["R"], "otra tanda, cerebros nuevos"),
    (["Espacio"], "pausa"),
    (["V"], "mostrar sensores"),
    (["C"], "mostrar checkpoints"),
    (["Esc"], "salir"),
]


@dataclass
class RaceHud:
    """Lo que muestra el panel durante una tanda de cerebros al azar."""

    race_number: int  # número de tanda: 1 = la primera
    n_cars: int
    alive: int
    crashed: int  # chocaron contra la pared
    stalled: int  # los sacó el comisario por no avanzar
    time: float  # segundos desde la largada
    n_checkpoints: int  # checkpoints por vuelta
    leader_checkpoints: int  # checkpoints que pasó el primero, sumando vueltas
    record: int  # lo más lejos que llegó alguien en todas las tandas (en checkpoints)
    record_race: int  # en qué tanda
    finished: bool  # la tanda terminó y está por arrancar otra
    paused: bool
    leader: int  # qué auto va primero
    sensors: np.ndarray  # (R,) lo que ven sus rayos
    # El cerebro del primero: sus pesos y lo que pasa por él ahora.
    hidden_w: np.ndarray  # (H, I)
    output_w: np.ndarray  # (2, H)
    inputs: np.ndarray  # (I,) lo que ve
    hidden: np.ndarray  # (H,) lo que opina cada asesor
    decision: np.ndarray  # (2,) volante y pedal


def format_progress(checkpoints: int, per_lap: int) -> str:
    """Checkpoints pasados, en palabras: 7 -> "7 de 30"; 37 -> "1 vuelta y 7"."""
    laps, rest = divmod(checkpoints, per_lap)
    if laps == 0:
        return f"{rest} de {per_lap}"
    return f"{laps} {'vuelta' if laps == 1 else 'vueltas'} y {rest}"


def format_steer(steer: float) -> str:
    """-0.42 -> "izq. 0.42"; 0.42 -> "der. 0.42". Así no hay que acordarse del signo."""
    if abs(steer) < 0.005:
        return tr("recto")
    return tr("der. {v}" if steer > 0 else "izq. {v}", v=f"{abs(steer):.2f}")


def format_pedal(pedal: float) -> str:
    """0.71 -> "71%". Negativo (con tanh) es freno: -0.4 -> "frena 40%"."""
    if pedal < 0:
        return tr("frena {v}", v=f"{-pedal:.0%}")
    return f"{pedal:.0%}"


class RaceRenderer:
    """Dibuja un cuadro de la tanda: pista, autos, rayos del primero y el panel."""

    def __init__(self, surface: pygame.Surface, track: Track, cfg: Config):
        pygame.font.init()
        self.surface = surface
        self.track = track
        self.cfg = cfg
        self.background = build_track_surface(track, cfg)
        self.gates_layer = build_gates_layer(track, cfg)
        self.leader_car = CarSprites(cfg, theme.LEADER)
        self.field_car = CarSprites(cfg, theme.CAR_FIELD, ring=None)
        self.ghost_car = CarSprites(cfg, theme.CAR_CRASHED, ring=None, alpha=theme.GHOST_ALPHA)
        self.markers = RayMarkers()
        self.diagram = BrainDiagram(cfg, cfg.panel_width - 2 * PAD, DIAGRAM_HEIGHT)

    def draw(
        self, cars: Cars, hud: RaceHud, show_checkpoints: bool = True, show_sensors: bool = True
    ) -> None:
        self.draw_scene(cars, hud.leader, hud.sensors, show_checkpoints, show_sensors)
        draw_race_panel(self.surface, hud, self.cfg, self.diagram)

    def draw_scene(
        self,
        cars: Cars,
        leader: int,
        sensors: np.ndarray,
        show_checkpoints: bool = True,
        show_sensors: bool = True,
    ) -> None:
        """La pista con todos los autos y los rayos del primero (todo menos el panel)."""
        self.surface.blit(self.background, (0, 0))
        if show_checkpoints:
            self.surface.blit(self.gates_layer, (0, 0))

        # Primero los que quedaron fuera (fantasmas), después el próximo checkpoint del primero,
        # los que corren y arriba de todo el primero, con sus rayos.
        out = np.flatnonzero(~cars.alive)
        racing = np.flatnonzero(cars.alive)
        for i in out:
            if i != leader:
                self._blit_car(self.ghost_car, cars, i)
        if show_checkpoints:
            draw_next_gate(self.surface, self.track, cars, leader, self.cfg)
        for i in racing:
            if i != leader:
                self._blit_car(self.field_car, cars, i)
        if show_sensors and cars.alive[leader]:
            draw_rays(self.surface, cars, leader, sensors, self.cfg, self.markers)
        leader_sprite = self.leader_car if cars.alive[leader] else self.ghost_car
        self._blit_car(leader_sprite, cars, leader)

    def _blit_car(
        self, sprites: CarSprites, cars: Cars, i: int, onto: pygame.Surface | None = None
    ) -> None:
        sprite = sprites.facing(cars.heading[i])
        target = self.surface if onto is None else onto
        target.blit(sprite, sprite.get_rect(center=(cars.x[i], cars.y[i])))


# --- La red en vivo -----------------------------------------------------------------------


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Un color entre a (t = 0) y b (t = 1)."""
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


def _spread(n: int, top: float, bottom: float, max_gap: float) -> np.ndarray:
    """n alturas parejas y centradas entre top y bottom, separadas como mucho max_gap."""
    if n == 1:
        return np.array([(top + bottom) / 2])
    gap = min(max_gap, (bottom - top) / (n - 1))
    middle = (top + bottom) / 2
    return middle + (np.arange(n) - (n - 1) / 2) * gap


class BrainDiagram:
    """La red del auto que va primero, dibujada como en los videos: de izquierda a derecha.

    Izquierda: lo que ve (5 rayos y la velocidad), con su número. Medio: los 8 asesores.
    Derecha: volante y pedal. Las líneas son los pesos: azules los que suman, naranjas los que
    restan, más gruesas y más fuertes cuanto más pesan. Las neuronas se rellenan con el mismo
    código: más color, más activas; azul si dan positivo y naranja si dan negativo.

    Los pesos de un auto no cambian durante la tanda (todavía no aprende nada), así que las
    líneas se dibujan una vez por auto; en cada cuadro solo cambian las neuronas y los números.
    """

    def __init__(self, cfg: Config, width: int, height: int):
        self.cfg = cfg
        self.width, self.height = width, height
        n_in, n_hidden = n_inputs(cfg), cfg.hidden_neurons
        small = theme.font(14)

        # Columnas: rótulo y número de cada entrada, entradas, asesores, salidas y su texto.
        self.label_right = max(small.size(t)[0] for t in ("+90°", tr("vel."))) + 2
        self.value_right = self.label_right + 8 + small.size("0.00")[0]
        self.x_in = self.value_right + 14
        longest = (tr("izq. {v}", v="0.00"), tr("der. {v}", v="0.00"), tr("frena {v}", v="100%"))
        widest_out = max(theme.font(OUTPUT_SIZE).size(t)[0] for t in longest)
        self.x_out = width - widest_out - NODE_RADIUS - OUTPUT_GAP
        self.x_hidden = (self.x_in + self.x_out) / 2

        top, bottom = HEADER_GAP + NODE_RADIUS + 2, height - NODE_RADIUS - 2
        self.y_in = _spread(n_in, top, bottom, max_gap=34)
        self.y_hidden = _spread(n_hidden, top, bottom, max_gap=28)
        self.y_out = _spread(2, top, bottom, max_gap=96)

        closest = min(
            np.diff(y).min() if len(y) > 1 else math.inf for y in (self.y_in, self.y_hidden)
        )
        self.radius = min(NODE_RADIUS, 0.4 * closest)
        # Con muchas entradas los rótulos se pisan: en ese caso quedan solo las neuronas.
        self.show_input_text = closest >= small.get_height()
        self.input_labels = [
            f"{math.degrees(a):+.0f}°".replace("+0°", "0°") for a in ray_angles(cfg)
        ]
        self.input_labels.append(tr("vel."))

        self._edges_for: tuple | None = None
        self._edges: pygame.Surface | None = None
        self._nodes: dict[tuple, pygame.Surface] = {}

    # --- Pesos: una vez por cerebro -------------------------------------------------------

    def edges(self, hidden_w: np.ndarray, output_w: np.ndarray) -> pygame.Surface:
        """Las líneas de los pesos de un cerebro, en una capa transparente.

        Se guarda la última: mientras el primero sea el mismo auto, no se vuelve a dibujar.
        """
        key = (hidden_w.tobytes(), output_w.tobytes())
        if key == self._edges_for:
            return self._edges
        k = EDGES_DETAIL
        big = pygame.Surface((self.width * k, self.height * k), pygame.SRCALPHA)
        lines = []  # (fuerza, desde, hasta, peso)
        for h, y_h in enumerate(self.y_hidden):
            for i, y_i in enumerate(self.y_in):
                lines.append(((self.x_in, y_i), (self.x_hidden, y_h), hidden_w[h, i]))
            for o, y_o in enumerate(self.y_out):
                lines.append(((self.x_hidden, y_h), (self.x_out, y_o), output_w[o, h]))
        lines.sort(key=lambda line: abs(line[2]))  # los fuertes arriba de los débiles
        for start, end, weight in lines:
            strength = min(abs(weight) / WEIGHT_FULL, 1.0)
            width = EDGE_WIDTH[0] + (EDGE_WIDTH[1] - EDGE_WIDTH[0]) * strength
            alpha = round(EDGE_ALPHA[0] + (EDGE_ALPHA[1] - EDGE_ALPHA[0]) * strength)
            color = theme.POSITIVE if weight >= 0 else theme.NEGATIVE
            thick_line(big, (*color, alpha), np.array(start) * k, np.array(end) * k, width * k)
        self._edges = pygame.transform.smoothscale(big, (self.width, self.height))
        self._edges_for = key
        return self._edges

    # --- Neuronas: en cada cuadro ---------------------------------------------------------

    def node(self, value: float) -> pygame.Surface:
        """Una neurona rellena según su valor: gris claro en 0, azul o naranja a fondo en ±1."""
        level = round(min(abs(value), 1.0) * NODE_LEVELS)
        color = theme.POSITIVE if value >= 0 else theme.NEGATIVE
        key = (level, color)
        if key not in self._nodes:
            fill = _mix(theme.PANEL, color, level / NODE_LEVELS)
            ring_width = min(NODE_RING, self.radius / 3)
            self._nodes[key] = dot_sprite(
                fill, theme.NODE_RING, radius=self.radius - ring_width, ring_width=ring_width
            )
        return self._nodes[key]

    def draw(self, surface: pygame.Surface, x: float, y: float, hud: RaceHud) -> float:
        """Dibuja la red con la esquina de arriba en (x, y). Devuelve dónde termina."""
        small = theme.font(14)
        for text, column in (
            ("ve", self.x_in),
            ("opina", self.x_hidden),
            ("decide", self.x_out),
        ):
            label = small.render(tr(text), True, theme.INK_SOFT, theme.PANEL)
            surface.blit(label, label.get_rect(midtop=(round(x + column), round(y))))

        surface.blit(self.edges(hud.hidden_w, hud.output_w), (x, y))
        columns = (
            (self.x_in, self.y_in, hud.inputs),
            (self.x_hidden, self.y_hidden, hud.hidden),
            (self.x_out, self.y_out, hud.decision),
        )
        for column, heights, values in columns:
            for row_y, value in zip(heights, values, strict=True):
                dot = self.node(float(value))
                surface.blit(dot, dot.get_rect(center=(round(x + column), round(y + row_y))))

        if self.show_input_text:
            for row_y, label, value in zip(self.y_in, self.input_labels, hud.inputs, strict=True):
                for text, right, ink in (
                    (label, self.label_right, theme.INK_SOFT),
                    (f"{value:.2f}", self.value_right, theme.INK),
                ):
                    rendered = small.render(text, True, ink, theme.PANEL)
                    surface.blit(
                        rendered, rendered.get_rect(midright=(round(x + right), round(y + row_y)))
                    )

        texts = (
            ("volante", format_steer(float(hud.decision[STEER]))),
            ("pedal", format_pedal(float(hud.decision[PEDAL]))),
        )
        for row_y, (name, value) in zip(self.y_out, texts, strict=True):
            left = round(x + self.x_out + NODE_RADIUS + OUTPUT_GAP)
            name_img = small.render(tr(name), True, theme.INK_SOFT, theme.PANEL)
            value_img = theme.font(OUTPUT_SIZE).render(value, True, theme.INK, theme.PANEL)
            block = name_img.get_height() + value_img.get_height()
            top = round(y + row_y - block / 2)
            surface.blit(name_img, (left, top))
            surface.blit(value_img, (left, top + name_img.get_height()))
        return y + self.height


# --- El panel ------------------------------------------------------------------------------


def draw_race_panel(
    surface: pygame.Surface, hud: RaceHud, cfg: Config, diagram: BrainDiagram
) -> float:
    """El panel de la derecha durante una tanda. Devuelve dónde termina lo de arriba (para
    los tests: no tiene que pisar la lista de teclas)."""
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    inner_width = cfg.panel_width - 2 * PAD
    half = inner_width // 2

    y = PAD
    y = draw_text(surface, "Cerebros al azar", 28, theme.INK, x, y)
    subtitle = f"Circuito {cfg.track_name.capitalize()}, tanda {hud.race_number}"
    y = draw_text(surface, subtitle, 16, theme.INK_SOFT, x, y + 2)

    # En carrera: el número grande y la barra.
    y += 22
    y = draw_text(surface, "En carrera", 16, theme.INK_SOFT, x, y)
    big = theme.font(44).render(str(hud.alive), True, theme.INK, theme.PANEL)
    surface.blit(big, (x, y))
    of = theme.font(26).render(f"de {hud.n_cars}", True, theme.INK_SOFT, theme.PANEL)
    # "de 200" apoyado en la misma línea de base que el número grande.
    baseline = y + theme.font(44).get_ascent()
    surface.blit(of, (x + big.get_width() + 8, baseline - theme.font(26).get_ascent()))
    y += big.get_height() + 4
    draw_meter(surface, x, y, inner_width, hud.alive / hud.n_cars)
    y += 16
    draw_text(surface, f"Chocaron {hud.crashed}", 14, theme.INK_SOFT, x, y)
    y = draw_text(surface, f"Sin avanzar {hud.stalled}", 14, theme.INK_SOFT, x + half, y)

    y += 16
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 16
    stats = [
        (0, "El primero", format_progress(hud.leader_checkpoints, hud.n_checkpoints)),
        (half, f"Récord (tanda {hud.record_race})", format_progress(hud.record, hud.n_checkpoints)),
    ]
    bottom = y
    for offset, label, value in stats:
        label_end = draw_text(surface, label, 16, theme.INK_SOFT, x + offset, y)
        bottom = max(bottom, draw_text(surface, value, 22, theme.INK, x + offset, label_end))
    y = bottom + 4
    clock = f"Tiempo {format_lap_time(hud.time)} de {format_lap_time(cfg.race_seconds)}"
    y = draw_text(surface, clock, 14, theme.INK_SOFT, x, y)

    y += 16
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 14
    y = draw_text(surface, "El cerebro del que va primero", 16, theme.INK_SOFT, x, y)
    y = diagram.draw(surface, x, y + 8, hud) + 6

    if hud.finished or hud.paused:
        top = y
        if hud.finished:
            first = f"Terminó la tanda {hud.race_number}."
            second = "Ya arranca otra, con cerebros nuevos."
        else:
            first, second = "En pausa.", "Espacio para seguir."
        y = draw_text(surface, first, 16, theme.INK, x + 14, y)
        y = draw_text(surface, second, 16, theme.INK_SOFT, x + 14, y + 2)
        pygame.draw.rect(surface, theme.LEADER, (x, top + 2, 4, y - top - 2), border_radius=2)
    else:
        y = draw_weight_legend(surface, x, y)

    draw_keys(surface, KEYS, x, cfg.window_height - PAD)
    return y


def draw_weight_legend(surface: pygame.Surface, x: float, y: float) -> float:
    """La leyenda de la red: una muestra de cada color con su palabra, y qué dice el grosor."""
    small = theme.font(14)
    height = small.get_height()
    middle = y + height / 2
    for color, word in ((theme.POSITIVE, "suma"), (theme.NEGATIVE, "resta")):
        thick_line(surface, color, (x, middle), (x + LEGEND_SWATCH, middle), 3.0)
        x += LEGEND_SWATCH + 6
        label = small.render(tr(word), True, theme.INK_SOFT, theme.PANEL)
        surface.blit(label, (x, y))
        x += label.get_width() + 16
    label = small.render(tr("más gruesa, más pesa"), True, theme.INK_SOFT, theme.PANEL)
    surface.blit(label, (x, y))
    return y + height


def race_keys_top(cfg: Config) -> float:
    """Dónde empieza la lista de teclas del panel de la tanda."""
    return keys_top(KEYS, cfg.window_height - PAD)
