"""Dibujo con Pygame: la pista (una sola vez), los autos y la hoja de tiempos.

Nada de la simulación vive acá: este archivo solo mira el estado y lo pinta. Por eso se puede
entrenar sin ventana: alcanza con no llamar a nada de este archivo.
"""

import math
from dataclasses import dataclass

import numpy as np
import pygame

from autos import theme
from autos.car import Cars
from autos.config import Config
from autos.lang import tr
from autos.sensors import ray_angles
from autos.track import Track

# --- Medidas del dibujo (no cambian cómo maneja nadie, solo cómo se ve) --------------------
SUPERSAMPLE = 2  # el fondo se dibuja al doble de tamaño y se achica: bordes suaves
STRIPE_WIDTH = 56  # ancho de cada franja de pasto
EDGE_LINE = (1.0, 4.0)  # la línea blanca va de 1 a 4 px hacia adentro del borde del asfalto
KERB_DEPTH = 8.0  # cuánto se mete el pianito en el asfalto
KERB_TIGHTER_THAN = 2  # hay pianito en curvas de radio menor a 2 anchos de pista
KERB_BLOCK = 2  # cada bloque rojo o blanco mide 2 muestras (16 px)
KERB_MIN_RUN = 4  # tramos de pianito más cortos que esto no se dibujan
START_SQUARE = 8.0  # lado de cada casilla de la largada
GATE_ALPHA = 70  # transparencia de los checkpoints (0 = invisible, 255 = sólido)
ROTATION_STEP = 2  # los autos se pre-dibujan girados cada 2 grados
CAR_DETAIL = 4  # el auto se dibuja 4 veces más grande y se achica: queda prolijo
CAR_RING = 2  # anillo claro alrededor del auto para que se despegue del asfalto
PAD = 28  # margen interno del panel
KEY_ROW = 28  # alto de cada renglón de la lista de teclas
STATS_SPLIT = 64  # dónde arranca "Choques", al lado de "Vuelta"
KEYCAP_HEIGHT = 22
RAY_WIDTH = 2.0  # grosor de los rayos, en la pista y en el panel
FAN_RADIUS = 84  # largo de un rayo libre en el dibujo del panel
FAN_LABEL_GAP = 22  # cuánto más afuera que la punta del rayo va su número


@dataclass
class DriveHud:
    """Lo que muestra la hoja de tiempos en el modo de manejo (etapa 1)."""

    speed_kmh: float
    speed_fraction: float  # 0 = quieto, 1 = velocidad máxima
    lap: int  # vuelta en curso: 1 = la primera
    checkpoint: int  # checkpoints pasados en esta vuelta
    n_checkpoints: int
    crashes: int
    lap_time: float  # segundos de la vuelta en curso
    best_lap: float | None
    crashed: bool
    autopilot: bool
    sensors: np.ndarray  # (R,) lo que ve cada rayo del auto, de 0 (pared encima) a 1 (libre)


def format_lap_time(seconds: float | None) -> str:
    """83.44 -> "1:23.4". Sin tiempo todavía -> "todavía no"."""
    if seconds is None:
        return tr("todavía no")
    minutes, rest = divmod(round(seconds, 1), 60)
    return f"{int(minutes)}:{rest:04.1f}"


class Renderer:
    """Dibuja un cuadro completo: pista, checkpoints, autos y panel."""

    def __init__(self, surface: pygame.Surface, track: Track, cfg: Config):
        pygame.font.init()
        self.surface = surface
        self.track = track
        self.cfg = cfg
        self.background = build_track_surface(track, cfg)
        self.gates_layer = build_gates_layer(track, cfg)
        self.car_alive = CarSprites(cfg, theme.LEADER)
        self.car_crashed = CarSprites(cfg, theme.CAR_CRASHED)
        self.markers = RayMarkers()
        self.fan = SensorFan(cfg, self.car_alive, self.car_crashed, self.markers)

    def draw(
        self, cars: Cars, hud: DriveHud, show_checkpoints: bool, show_sensors: bool = True
    ) -> None:
        self.surface.blit(self.background, (0, 0))
        if show_checkpoints:
            self.surface.blit(self.gates_layer, (0, 0))
            draw_next_gate(self.surface, self.track, cars, 0, self.cfg)
        if show_sensors and cars.alive[0]:
            draw_rays(self.surface, cars, 0, hud.sensors, self.cfg, self.markers)
        # Primero los chocados, así los vivos quedan arriba.
        for i in np.argsort(cars.alive, kind="stable"):
            sprites = self.car_alive if cars.alive[i] else self.car_crashed
            sprite = sprites.facing(cars.heading[i])
            self.surface.blit(sprite, sprite.get_rect(center=(cars.x[i], cars.y[i])))
        draw_panel(self.surface, hud, self.cfg, self.fan)


def draw_rays(
    surface, cars: Cars, i: int, readings: np.ndarray, cfg: Config, markers: "RayMarkers"
) -> None:
    """Los rayos del auto i: una línea hasta donde pega cada uno y una marca ahí.

    readings: (R,) lo que lee cada rayo de ese auto.
    Marca llena: el rayo pegó en la pared. Anillo vacío: llegó a su largo sin tocar nada.
    """
    origin = (cars.x[i], cars.y[i])
    angle = cars.heading[i] + ray_angles(cfg)
    length = readings * cfg.ray_length
    ends = np.stack([cars.x[i] + np.cos(angle) * length, cars.y[i] + np.sin(angle) * length], 1)
    for end in ends:
        thick_line(surface, theme.RAY, origin, end, RAY_WIDTH)
    for end, reading in zip(ends, readings, strict=True):
        marker = markers.free_on_track if reading >= 1 else markers.hit_on_track
        surface.blit(marker, marker.get_rect(center=(round(end[0]), round(end[1]))))


def draw_next_gate(surface, track: Track, cars: Cars, i: int, cfg: Config) -> None:
    """El próximo checkpoint del auto i, en azul: hacia dónde tiene que ir."""
    n_gates = len(track.checkpoints)
    passed = int(cars.checkpoints_passed(cfg)[i])
    start, end = track.gate((passed + 1) % n_gates)
    thick_line(surface, theme.LEADER, start, end, 3.0)


# --- La pista, dibujada una sola vez -------------------------------------------------------


def build_track_surface(track: Track, cfg: Config) -> pygame.Surface:
    """Pasto, asfalto, líneas de borde, pianitos y largada, en una Surface del área de pista."""
    s = SUPERSAMPLE
    width, height = cfg.window_width - cfg.panel_width, cfg.window_height
    big = pygame.Surface((width * s, height * s))

    big.fill(theme.GRASS)
    for x in range(STRIPE_WIDTH, width, 2 * STRIPE_WIDTH):
        pygame.draw.rect(big, theme.GRASS_STRIPE, (x * s, 0, STRIPE_WIDTH * s, height * s))

    half = track.width / 2
    _band(big, track, -half, half, lambda i: theme.ASPHALT)

    left_kerb, right_kerb = kerb_sides(track)
    inner, outer = half - EDGE_LINE[1], half - EDGE_LINE[0]
    _band(big, track, inner, outer, lambda i: theme.PAINT, only=~left_kerb)
    _band(big, track, -outer, -inner, lambda i: theme.PAINT, only=~right_kerb)

    def kerb_color(i: int) -> tuple[int, int, int]:
        return theme.KERB if (i // KERB_BLOCK) % 2 == 0 else theme.PAINT

    _band(big, track, half - KERB_DEPTH, half, kerb_color, only=left_kerb)
    _band(big, track, -half, -(half - KERB_DEPTH), kerb_color, only=right_kerb)

    _draw_start_line(big, track)
    return pygame.transform.smoothscale(big, (width, height))


def _band(surface, track: Track, a: float, b: float, color_of, only=None) -> None:
    """Pinta la franja que va de `a` a `b` píxeles hacia la izquierda de la línea central.

    Con a = -medio ancho y b = +medio ancho es el asfalto entero; con valores cerca del borde
    es una línea o un pianito. Se arma con un cuadrilátero por tramo entre muestras.
    `color_of(i)` da el color del tramo i; `only` dice en qué tramos pintar.
    """
    c, n = track.center, track.normal
    for i in range(track.n_samples):
        if only is not None and not only[i]:
            continue
        j = (i + 1) % track.n_samples
        quad = [c[i] + n[i] * a, c[j] + n[j] * a, c[j] + n[j] * b, c[i] + n[i] * b]
        pygame.draw.polygon(surface, color_of(i), [p * SUPERSAMPLE for p in quad])


def kerb_sides(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """En qué muestras va pianito: (izquierda, derecha), dos arrays (S,) de bool.

    El pianito va del lado de adentro de las curvas cerradas: en una curva a la izquierda,
    sobre la pared izquierda; en una a la derecha, sobre la derecha.
    """
    tight = 1 / (KERB_TIGHTER_THAN * track.width)
    return (
        _drop_short_runs(track.curvature < -tight, KERB_MIN_RUN),
        _drop_short_runs(track.curvature > tight, KERB_MIN_RUN),
    )


def _drop_short_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    """Apaga los tramos de True más cortos que min_run. La pista es cerrada: da la vuelta."""
    if mask.all() or not mask.any():
        return mask.copy()
    shift = int(np.argmin(mask))  # arrancar en un False, así ningún tramo queda partido
    rolled = np.roll(mask, -shift)
    kept = rolled.copy()
    i = 0
    while i < len(rolled):
        if rolled[i]:
            j = i
            while j < len(rolled) and rolled[j]:
                j += 1
            if j - i < min_run:
                kept[i:j] = False
            i = j
        else:
            i += 1
    return np.roll(kept, shift)


def _draw_start_line(surface, track: Track) -> None:
    """Dos filas de casillas blancas y oscuras de pared a pared, en la muestra 0."""
    c, t, n = track.center[0], track.tangent[0], track.normal[0]
    across = int(track.width // START_SQUARE)
    for row in (0, 1):
        for col in range(across):
            back = (row - 1) * START_SQUARE
            side = -track.width / 2 + col * START_SQUARE
            corner = c + t * back + n * side
            quad = [
                corner,
                corner + t * START_SQUARE,
                corner + t * START_SQUARE + n * START_SQUARE,
                corner + n * START_SQUARE,
            ]
            color = theme.PAINT if (row + col) % 2 == 0 else theme.LINE_DARK
            pygame.draw.polygon(surface, color, [p * SUPERSAMPLE for p in quad])


def build_gates_layer(track: Track, cfg: Config) -> pygame.Surface:
    """Todos los checkpoints como líneas blancas tenues, en una capa transparente."""
    size = (cfg.window_width - cfg.panel_width, cfg.window_height)
    big = pygame.Surface((size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE), pygame.SRCALPHA)
    for k in range(1, len(track.checkpoints)):  # el 0 es la largada, que ya se ve
        start, end = track.gate(k) * SUPERSAMPLE
        pygame.draw.line(big, (*theme.PAINT, GATE_ALPHA), start, end, SUPERSAMPLE)
    return pygame.transform.smoothscale(big, size)


def thick_line(surface, color, start, end, width: float) -> None:
    """Una línea gruesa con bordes suaves: un rectángulo relleno con contorno suavizado."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    length = np.linalg.norm(end - start)
    if length < 1:
        return  # más corta que un píxel: no hay nada que dibujar
    direction = (end - start) / length
    side = np.array([-direction[1], direction[0]]) * width / 2
    quad = [start + side, end + side, end - side, start - side]
    pygame.draw.polygon(surface, color, quad)
    pygame.draw.aalines(surface, color, True, quad)


# --- Autos ---------------------------------------------------------------------------------


class CarSprites:
    """El dibujo de un auto de un color, ya girado en todas las direcciones (cada 2 grados).

    Girar una imagen cuesta; hacerlo 180 veces al arrancar y después solo elegir la más
    parecida es mucho más rápido cuando haya 200 autos en pantalla.
    """

    def __init__(
        self,
        cfg: Config,
        color: tuple[int, int, int],
        ring: tuple[int, int, int] | None = theme.PAINT,
        alpha: int = 255,
    ):
        """ring: color del borde que despega al auto del asfalto (None = sin borde).
        alpha: 255 = sólido; menos, semitransparente (los autos fuera de carrera).
        """
        base = _car_sprite(cfg, color, ring)
        self.frames = [
            pygame.transform.rotozoom(base, -angle, 1.0) for angle in range(0, 360, ROTATION_STEP)
        ]
        if alpha < 255:
            for frame in self.frames:
                frame.set_alpha(alpha)

    def facing(self, heading: float) -> pygame.Surface:
        degrees = math.degrees(heading) % 360
        return self.frames[round(degrees / ROTATION_STEP) % len(self.frames)]


def _car_sprite(cfg: Config, color: tuple[int, int, int], ring) -> pygame.Surface:
    """Un auto visto desde arriba, mirando a la derecha: carrocería, parabrisas y luneta."""
    k = CAR_DETAIL
    length, width = cfg.car_length, cfg.car_width
    full = (round((length + 2 * CAR_RING) * k), round((width + 2 * CAR_RING) * k))
    big = pygame.Surface(full, pygame.SRCALPHA)
    outline = pygame.Rect(0, 0, *full)
    if ring is not None:
        radius = round((width / 2 + CAR_RING) * k * 0.6)
        pygame.draw.rect(big, ring, outline, border_radius=radius)
    body = outline.inflate(-2 * CAR_RING * k, -2 * CAR_RING * k)
    pygame.draw.rect(big, color, body, border_radius=round(width / 2 * k * 0.6))

    def glass(front: float, back: float, narrow_front: float) -> None:
        """Un vidrio entre dos posiciones a lo largo del auto (0 = cola, 1 = trompa)."""
        x0 = body.left + body.width * back
        x1 = body.left + body.width * front
        inset = body.height * 0.16
        top, bottom = body.top + inset, body.bottom - inset
        squeeze = body.height * narrow_front
        pygame.draw.polygon(
            big, theme.GLASS, [(x0, top), (x1, top + squeeze), (x1, bottom - squeeze), (x0, bottom)]
        )

    glass(front=0.74, back=0.56, narrow_front=0.08)  # parabrisas
    glass(front=0.22, back=0.12, narrow_front=-0.03)  # luneta
    small = (full[0] // k, full[1] // k)
    return pygame.transform.smoothscale(big, small)


# --- Los sensores -------------------------------------------------------------------------


class RayMarkers:
    """Las marcas de la punta de los rayos, dibujadas una sola vez con bordes suaves.

    Llena: el rayo pegó en la pared. Anillo vacío: llegó a su largo sin tocar nada.
    """

    def __init__(self):
        self.hit_on_track = dot_sprite(theme.LEADER, ring=theme.PAINT)
        self.free_on_track = dot_sprite(None, ring=theme.RAY)
        self.hit_on_panel = dot_sprite(theme.LEADER, ring=theme.PANEL)
        self.free_on_panel = dot_sprite(None, ring=theme.LEADER)


def dot_sprite(fill, ring, radius: float = 4.0, ring_width: float = 2.0) -> pygame.Surface:
    """Un punto relleno con borde (con `fill`) o un anillo vacío (con fill=None).

    Se dibuja grande y se achica, para que quede redondo. El fondo transparente se pinta del
    color del borde (con transparencia total): así, al achicar, el borde no se oscurece.
    """
    k = CAR_DETAIL
    size = math.ceil(2 * (radius + ring_width)) + 2
    big = pygame.Surface((size * k, size * k), pygame.SRCALPHA)
    big.fill((*ring, 0))
    center = (size * k / 2, size * k / 2)
    outer = (radius + ring_width) * k
    if fill is None:
        pygame.draw.circle(big, ring, center, outer, width=round(ring_width * k))
    else:
        pygame.draw.circle(big, ring, center, outer)
        pygame.draw.circle(big, fill, center, radius * k)
    return pygame.transform.smoothscale(big, (size, size))


class SensorFan:
    """El dibujo del panel: el auto mirando para arriba y sus rayos en abanico.

    Cada rayo mide en el dibujo lo mismo que lee: 1 llega al arco (el alcance), 0.5 llega a la
    mitad. Al lado de cada uno va su número, que es lo que va a recibir el cerebro. Las guías
    (los rayos a su largo máximo y el arco) se dibujan una sola vez.

    Ocupa siempre el mismo alto en el panel: si las perillas hacen que algún rayo mire para
    atrás (`ray_spread` mayor a 180), el dibujo se achica en vez de pisar la lista de teclas.
    """

    def __init__(self, cfg: Config, car: "CarSprites", crashed: "CarSprites", markers: RayMarkers):
        self.angles = ray_angles(cfg)
        self.full_turn = cfg.ray_spread >= 360
        self.car = car.facing(-math.pi / 2)  # mirando para arriba
        self.car_crashed = crashed.facing(-math.pi / 2)
        self.markers = markers
        self.width = cfg.panel_width - 2 * PAD

        # Alto fijo: el del abanico de fábrica, que no mira para atrás.
        half_label = theme.font(16).get_height() / 2
        below_car = max(half_label, self.car.get_height() / 2)
        self.height = round(FAN_RADIUS + FAN_LABEL_GAP + half_label + below_car)
        # Si algún rayo mira para atrás, sus números van abajo del auto: hay que achicar.
        back = max(0.0, float(np.max(-np.cos(self.angles))))
        label_reach = min(FAN_RADIUS + FAN_LABEL_GAP, (self.height - 2 * half_label) / (1 + back))
        self.radius = label_reach - FAN_LABEL_GAP  # largo de un rayo que lee 1
        self.label_reach = label_reach
        self.center = (self.width / 2, label_reach + half_label)

        # Con muchos rayos los números se pisan: en ese caso se dibujan solo los rayos.
        if len(self.angles) == 1:
            self.show_numbers = True
        else:
            gaps = np.diff(self.angles)
            closest = 2 * label_reach * math.sin(float(gaps.min()) / 2)  # entre dos números
            self.show_numbers = closest >= theme.font(16).size("0.00")[0] + 6
        self.guides = self._build_guides()

    def directions(self) -> np.ndarray:
        """Hacia dónde va cada rayo en el dibujo: (R, 2). Adelante es para arriba."""
        return np.stack([np.sin(self.angles), -np.cos(self.angles)], axis=1)

    def _build_guides(self) -> pygame.Surface:
        """Los rayos a su largo máximo y el arco del alcance, en gris claro."""
        k = SUPERSAMPLE * 2
        big = pygame.Surface((self.width * k, self.height * k), pygame.SRCALPHA)
        big.fill((*theme.RULE, 0))  # fondo transparente del color de la línea: bordes limpios
        center = np.array(self.center) * k
        for direction in self.directions():
            pygame.draw.line(big, theme.RULE, center, center + direction * self.radius * k, k)
        if len(self.angles) > 1:
            first = self.angles.min()
            last = first + 2 * math.pi if self.full_turn else self.angles.max()
            sweep = np.linspace(first, last, 120)
            arc = center + np.stack([np.sin(sweep), -np.cos(sweep)], axis=1) * self.radius * k
            pygame.draw.lines(big, theme.RULE, False, arc, k)
        return pygame.transform.smoothscale(big, (self.width, self.height))

    def draw(
        self, surface: pygame.Surface, x: float, y: float, readings: np.ndarray, crashed: bool
    ) -> float:
        """Dibuja el abanico con la esquina de arriba en (x, y). Devuelve dónde termina."""
        surface.blit(self.guides, (x, y))
        center = np.array([x + self.center[0], y + self.center[1]])
        tips = center + self.directions() * (readings[:, None] * self.radius)
        for tip in tips:
            thick_line(surface, theme.LEADER, center, tip, RAY_WIDTH)
        for tip, reading in zip(tips, readings, strict=True):
            if reading > 0:
                marker = self.markers.free_on_panel if reading >= 1 else self.markers.hit_on_panel
                surface.blit(marker, marker.get_rect(center=(round(tip[0]), round(tip[1]))))
        car = self.car_crashed if crashed else self.car
        surface.blit(car, car.get_rect(center=(round(center[0]), round(center[1]))))
        if self.show_numbers:
            labels = center + self.directions() * self.label_reach
            for (lx, ly), reading in zip(labels, readings, strict=True):
                text = theme.font(16).render(f"{reading:.2f}", True, theme.INK, theme.PANEL)
                surface.blit(text, text.get_rect(center=(round(lx), round(ly))))
        return y + self.height


# --- La hoja de tiempos --------------------------------------------------------------------


def draw_panel(surface: pygame.Surface, hud: DriveHud, cfg: Config, fan: SensorFan) -> None:
    """El panel de la derecha: velocidad, vuelta, tiempos, choques, sensores y teclas."""
    left = cfg.window_width - cfg.panel_width
    surface.fill(theme.PANEL, (left, 0, cfg.panel_width, cfg.window_height))
    x = left + PAD
    inner_width = cfg.panel_width - 2 * PAD

    y = PAD
    y = draw_text(
        surface, "Piloto automático" if hud.autopilot else "Manejo manual", 28, theme.INK, x, y
    )
    y = draw_text(surface, f"Circuito {cfg.track_name.capitalize()}", 16, theme.INK_SOFT, x, y + 2)

    y += 26
    y = draw_text(surface, "Velocidad", 16, theme.INK_SOFT, x, y)
    y = draw_text(surface, f"{hud.speed_kmh:.0f} km/h", 44, theme.INK, x, y)
    y += 6
    draw_meter(surface, x, y, inner_width, hud.speed_fraction)
    y += 30

    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 20
    # Dos columnas; la de la izquierda, en el primer renglón, se parte en dos números chicos.
    half = inner_width // 2
    rows = [
        [
            (0, "Vuelta", str(hud.lap)),
            (STATS_SPLIT, "Choques", str(hud.crashes)),
            (half, "Checkpoint", f"{hud.checkpoint} de {hud.n_checkpoints}"),
        ],
        [
            (0, "Tiempo de vuelta", format_lap_time(hud.lap_time)),
            (half, "Mejor vuelta", format_lap_time(hud.best_lap)),
        ],
    ]
    for row in rows:
        bottom = y
        for offset, label, value in row:
            label_end = draw_text(surface, label, 16, theme.INK_SOFT, x + offset, y)
            ink = theme.INK_SOFT if value == format_lap_time(None) else theme.INK  # sin dato
            bottom = max(bottom, draw_text(surface, value, 26, ink, x + offset, label_end))
        y = bottom + 16

    pygame.draw.line(surface, theme.RULE, (x, y), (x + inner_width, y))
    y += 20
    y = draw_text(surface, "Lo que ven los sensores", 16, theme.INK_SOFT, x, y)
    y = fan.draw(surface, x, y + 8, hud.sensors, hud.crashed) + 10

    if hud.crashed:
        top = y
        y = draw_text(surface, "Chocaste: los sensores se apagan.", 16, theme.INK, x + 14, y)
        y = draw_text(
            surface, "Apretá R para volver a la largada.", 16, theme.INK_SOFT, x + 14, y + 2
        )
        pygame.draw.rect(surface, theme.ALERT, (x, top + 2, 4, y - top - 2), border_radius=2)
    else:
        draw_text(
            surface,
            f"0 es la pared encima; 1, nada en {cfg.ray_length:.0f} px",
            16,
            theme.INK_SOFT,
            x,
            y,
        )

    draw_keys(surface, KEYS, x, cfg.window_height - PAD)


def draw_text(surface, text: str, size: int, color, x: float, y: float) -> float:
    """Escribe una línea de texto con la esquina de arriba en (x, y). Devuelve dónde termina."""
    rendered = theme.font(size).render(text, True, color, theme.PANEL)
    surface.blit(rendered, (x, y))
    return y + rendered.get_height()


def draw_meter(surface, x: float, y: float, width: float, fraction: float) -> None:
    """Barra de velocidad: el fondo es el mismo azul, mucho más claro."""
    height = 8
    pygame.draw.rect(surface, theme.METER_TRACK, (x, y, width, height), border_radius=height // 2)
    filled = round(width * min(max(fraction, 0.0), 1.0))
    if filled >= height:
        pygame.draw.rect(surface, theme.LEADER, (x, y, filled, height), border_radius=height // 2)


KEYS = [
    (["up", "down"], "acelerar y frenar"),
    (["left", "right"], "girar"),
    (["R"], "volver a la largada"),
    (["C"], "mostrar checkpoints"),
    (["V"], "mostrar sensores"),
    (["P"], "piloto automático"),
    (["Esc"], "salir"),
]


def keys_top(keys: list, bottom: float) -> float:
    """Dónde empieza la lista de teclas: lo de arriba del panel no tiene que pasar de acá."""
    return bottom - KEY_ROW * len(keys) + (KEY_ROW - KEYCAP_HEIGHT)


def draw_keys(surface, keys: list, x: float, bottom: float) -> None:
    """La lista de teclas, pegada abajo del panel. Las flechas se dibujan, no se escriben."""
    y = keys_top(keys, bottom)
    for caps, action in keys:
        cx = x
        for cap in caps:
            cx = _keycap(surface, tr(cap), cx, y) + 6
        label = theme.font(16).render(tr(action), True, theme.INK, theme.PANEL)
        surface.blit(label, (x + 76, y + (KEYCAP_HEIGHT - label.get_height()) // 2))
        y += KEY_ROW


def _keycap(surface, cap: str, x: float, y: float) -> float:
    """Una tecla con borde fino. Devuelve dónde termina a la derecha."""
    arrows = {"up": -90, "down": 90, "left": 180, "right": 0}
    if cap in arrows:
        width = 28
    else:
        width = max(28, theme.font(14).size(cap)[0] + 16)
    box = pygame.Rect(round(x), round(y), width, KEYCAP_HEIGHT)
    pygame.draw.rect(surface, theme.INK_SOFT, box, width=1, border_radius=5)
    if cap in arrows:
        angle = math.radians(arrows[cap])
        cx, cy = box.center
        tip = (cx + 5 * math.cos(angle), cy + 5 * math.sin(angle))
        back_left = (
            cx - 4 * math.cos(angle) + 5 * math.sin(angle),
            cy - 4 * math.sin(angle) - 5 * math.cos(angle),
        )
        back_right = (
            cx - 4 * math.cos(angle) - 5 * math.sin(angle),
            cy - 4 * math.sin(angle) + 5 * math.cos(angle),
        )
        pygame.draw.polygon(surface, theme.INK, [tip, back_left, back_right])
    else:
        label = theme.font(14).render(cap, True, theme.INK, theme.PANEL)
        surface.blit(label, label.get_rect(center=box.center))
    return box.right
