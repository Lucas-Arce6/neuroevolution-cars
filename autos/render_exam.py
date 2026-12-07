"""Dibujo del examen del campeón: el auto solo en la pista, con su trazada, y su hoja de tiempos.

La trazada es el camino que hizo, pintado sobre el asfalto: azul donde iba con el acelerador
(o soltándolo) y naranja donde iba frenando. En el panel: cómo le va en esta pista, la
comparación con lo que hacía donde aprendió y su cerebro en vivo. Como el resto del dibujo,
solo mira y pinta: el examen corre igual sin esto.
"""

import math
from dataclasses import dataclass

import numpy as np
import pygame

from autos import theme
from autos.config import Config
from autos.render import (
    PAD,
    dot_sprite,
    draw_keys,
    draw_meter,
    draw_text,
    format_lap_time,
    keys_top,
    thick_line,
)
from autos.render_evolution import DIAGRAM_HEIGHT, format_laps
from autos.render_race import BrainDiagram, RaceRenderer, draw_weight_legend
from autos.track import Track

# --- Medidas ---------------------------------------------------------------------------------
TRAIL_WIDTH = 2.5  # grosor de la trazada sobre el asfalto
BAR_HEIGHT = 10  # alto de cada barra de la comparación
BAR_RADIUS = 4  # punta redondeada de las barras (el lado de la base queda recto)
LEGEND_SWATCH = 18  # largo de la muestra de color de la leyenda de la trazada
CRASH_RING = 16  # radio del anillo rojo que marca dónde chocó

KEYS = [
    (["P"], "probarlo en otra pista"),
    (["R"], "largarlo de nuevo"),
    (["Espacio"], "pausa"),
    (["V", "C"], "rayos y checkpoints"),
    (["Esc"], "salir"),
]

# Cómo va el examen.
RUNNING, PAUSED, CRASHED, STALLED, FINISHED = (
    "running",
    "paused",
    "crashed",
    "stalled",
    "finished",
)


def pedal_in_words(activation: str) -> str:
    """ "tanh" -> "con freno (tanh)"; "sigmoid" -> "sin freno (sigmoide)"."""
    return "con freno (tanh)" if activation == "tanh" else "sin freno (sigmoide)"


@dataclass
class ExamHud:
    """Lo que muestra el panel durante el examen."""

    track_name: str  # la pista del examen
    home_track: str  # la pista donde aprendió
    generation: int  # en qué generación ganó
    pedal_activation: str
    home_score: float  # vueltas que hizo donde aprendió (su puntaje de campeón)
    laps: float  # vueltas que lleva en esta pista
    time: float  # segundos desde la largada
    race_seconds: float  # cuánto dura el examen
    best_lap: float  # su mejor vuelta acá (infinito si todavía ninguna)
    speed_kmh: float
    speed_fraction: float  # 0 = quieto, 1 = velocidad máxima
    state: str  # RUNNING, PAUSED, CRASHED, STALLED o FINISHED
    sensors: np.ndarray  # (R,) lo que ven sus rayos
    # Su cerebro, con los mismos nombres que RaceHud (lo dibuja BrainDiagram).
    hidden_w: np.ndarray  # (H, I)
    output_w: np.ndarray  # (2, H)
    inputs: np.ndarray  # (I,)
    hidden: np.ndarray  # (H,)
    decision: np.ndarray  # (2,)

    @property
    def home(self) -> bool:
        """¿Está en la pista donde aprendió?"""
        return self.track_name == self.home_track


def notice_for(hud: ExamHud) -> tuple[str, str] | None:
    """El aviso de dos renglones abajo de la red, según cómo va el examen (o None)."""
    return {
        PAUSED: ("En pausa.", "Espacio para seguir."),
        CRASHED: (f"Chocó a los {hud.time:.1f} s.", "R para largarlo de nuevo."),
        STALLED: ("Se quedó sin avanzar.", f"El comisario lo sacó a los {hud.time:.1f} s."),
        FINISHED: (f"Llegó al final: {format_laps(hud.laps)}.", "P para probarlo en otra pista."),
    }.get(hud.state)


class ExamRenderer(RaceRenderer):
    """Dibuja un cuadro del examen: pista con la trazada, el campeón y el panel.

    La trazada se pinta de a poco sobre una copia del fondo (solo los tramos nuevos de cada
    cuadro), así no hay que redibujar miles de tramos en cada cuadro.
    """

    def __init__(self, surface: pygame.Surface, track: Track, cfg: Config):
        super().__init__(surface, track, cfg)
        self.clean = self.background  # la pista sin trazada
        self.background = self.clean.copy()  # la pista con la trazada pintada hasta ahora
        self.diagram = BrainDiagram(cfg, cfg.panel_width - 2 * PAD, DIAGRAM_HEIGHT)
        self._painted = 0  # cuántos puntos de la trazada ya están pintados
        self._start = track.start_pose()[:2]
        self.crash_ring = dot_sprite(None, ring=theme.ALERT, radius=CRASH_RING, ring_width=2.0)

    def draw(self, cars, hud: ExamHud, trail, show_checkpoints=True, show_sensors=True) -> None:
        self.paint_trail(trail)
        self.draw_scene(cars, 0, hud.sensors, show_checkpoints, show_sensors)
        if hud.state == CRASHED:  # un anillo rojo alrededor del auto: acá chocó
            center = (round(cars.x[0]), round(cars.y[0]))
            self.surface.blit(self.crash_ring, self.crash_ring.get_rect(center=center))
        draw_exam_panel(self.surface, hud, self.cfg, self.diagram)

    def paint_trail(self, trail) -> None:
        """Pinta los tramos nuevos de la trazada. Si largó de nuevo, empieza de cero."""
        if len(trail) < self._painted:
            self.background = self.clean.copy()
            self._painted = 0
        for i in range(self._painted, len(trail)):
            start = trail.points[i - 1] if i > 0 else self._start
            color = theme.TRAIL_BRAKE if trail.flags[i] else theme.TRAIL_GAS
            thick_line(self.background, color, start, trail.points[i], TRAIL_WIDTH)
        self._painted = len(trail)


# --- El panel ------------------------------------------------------------------------------


def draw_exam_panel(
    surface: pygame.Surface, hud: ExamHud, cfg: Config, diagram: BrainDiagram
) -> float:
    """El panel de la derecha durante el examen. Devuelve dónde termina lo de arriba (para los
    tests: no tiene que pisar la lista de teclas)."""
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    inner_width = cfg.panel_width - 2 * PAD
    half = inner_width // 2

    y = PAD
    y = draw_text(surface, "El campeón", 28, theme.INK, x, y)
    where = "donde aprendió" if hud.home else "pista nueva"
    y = draw_text(
        surface, f"Circuito {hud.track_name.capitalize()}, {where}", 16, theme.INK_SOFT, x, y + 2
    )
    about = f"Generación {hud.generation}, pedal {pedal_in_words(hud.pedal_activation)}"
    y = draw_text(surface, about, 14, theme.INK_SOFT, x, y + 2)

    # Esta tanda: dos renglones de a dos números y la barra de velocidad.
    y += 14
    best_lap = format_lap_time(hud.best_lap) if math.isfinite(hud.best_lap) else None
    rows = [
        [
            (0, "Vueltas", f"{hud.laps:.1f}", 26),
            (
                half,
                f"Tiempo, de {format_lap_time(hud.race_seconds)}",
                format_lap_time(hud.time),
                26,
            ),
        ],
        [
            (0, "Velocidad", f"{hud.speed_kmh:.0f} km/h", 22),
            (half, "Mejor vuelta", best_lap, 22),
        ],
    ]
    for row in rows:
        bottom = y
        for offset, label, value, size in row:
            label_end = draw_text(surface, label, 16, theme.INK_SOFT, x + offset, y)
            ink = theme.INK if value else theme.INK_SOFT
            text = value or format_lap_time(None)
            bottom = max(bottom, draw_text(surface, text, size, ink, x + offset, label_end))
        y = bottom + 6
    draw_meter(surface, x, y, inner_width, hud.speed_fraction)
    y += 8 + 12

    # La comparación: lo que hacía donde aprendió y lo que lleva acá.
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    y = draw_text(surface, f"Vueltas en {hud.race_seconds:g} segundos", 16, theme.INK_SOFT, x, y)
    y = draw_comparison(surface, x, y + 6, inner_width, hud) + 12

    # El cerebro, en vivo.
    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 12
    y = draw_text(surface, "El cerebro del campeón", 16, theme.INK_SOFT, x, y)
    y = diagram.draw(surface, x, y + 6, hud) + 6

    notice = notice_for(hud)
    if notice:
        top = y
        y = draw_text(surface, notice[0], 16, theme.INK, x + 14, y)
        y = draw_text(surface, notice[1], 16, theme.INK_SOFT, x + 14, y + 2)
        bar = theme.ALERT if hud.state == CRASHED else theme.LEADER
        pygame.draw.rect(surface, bar, (x, top + 2, 4, y - top - 2), border_radius=2)
    else:
        y = draw_weight_legend(surface, x, y)
        y = draw_trail_legend(surface, x, y + 6)

    draw_keys(surface, KEYS, x, cfg.window_height - PAD)
    return y


def draw_comparison(
    surface: pygame.Surface, x: float, y: float, width: float, hud: ExamHud
) -> float:
    """Dos barras: las vueltas que hizo donde aprendió (gris, la referencia) y las que lleva
    en esta pista (azul, en vivo). Cada una con su nombre arriba y su número en la punta.
    Devuelve dónde termina."""
    small = theme.font(14)
    home_label = f"{hud.home_track.capitalize()}, donde aprendió"
    here_label = f"{hud.track_name.capitalize()}, ahora"
    rows = [(home_label, hud.home_score, theme.AVERAGE), (here_label, hud.laps, theme.LEADER)]
    widest_value = small.size("00.0")[0]
    full = width - widest_value - 8  # el largo de la barra más larga posible
    top = max(1.0, hud.home_score, hud.laps)
    for label, value, color in rows:
        y = draw_text(surface, label, 14, theme.INK_SOFT, x, y) + 2
        length = round(full * min(value / top, 1.0))
        middle = y + BAR_HEIGHT / 2
        if length >= 1:
            pygame.draw.rect(
                surface,
                color,
                (x, y, max(length, BAR_RADIUS), BAR_HEIGHT),
                border_top_right_radius=BAR_RADIUS,
                border_bottom_right_radius=BAR_RADIUS,
            )
        number = small.render(f"{value:.1f}", True, theme.INK, theme.PANEL)
        surface.blit(number, number.get_rect(midleft=(round(x + length + 6), round(middle))))
        y += BAR_HEIGHT + 6
    return y - 6


def draw_trail_legend(surface: pygame.Surface, x: float, y: float) -> float:
    """La leyenda de la trazada: una muestra de cada color con su palabra."""
    small = theme.font(14)
    height = small.get_height()
    middle = y + height / 2
    label = small.render("Trazada:", True, theme.INK_SOFT, theme.PANEL)
    surface.blit(label, (x, y))
    x += label.get_width() + 10
    for color, word in ((theme.TRAIL_GAS, "acelerador"), (theme.TRAIL_BRAKE, "freno")):
        # La muestra va sobre un pedacito de asfalto: así se ve igual que en la pista.
        chip = pygame.Rect(round(x), round(middle - 5), LEGEND_SWATCH + 8, 10)
        pygame.draw.rect(surface, theme.ASPHALT, chip, border_radius=5)
        thick_line(surface, color, (x + 4, middle), (x + 4 + LEGEND_SWATCH, middle), 3.0)
        x += chip.width + 6
        word_image = small.render(word, True, theme.INK_SOFT, theme.PANEL)
        surface.blit(word_image, (x, y))
        x += word_image.get_width() + 16
    return y + height


def exam_keys_top(cfg: Config) -> float:
    """Dónde empieza la lista de teclas del panel del examen."""
    return keys_top(KEYS, cfg.window_height - PAD)
