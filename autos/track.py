"""La pista: una línea central cerrada y un ancho. Todo lo demás se deduce de esas dos cosas.

Analogía: un perro atado con una correa a un riel que recorre el circuito. La correa mide medio
ancho de pista; mientras el perro (cada esquina del auto) no la estire de más, está en el
asfalto. Si la estira, chocó.

La línea central se guarda como una fila de puntos ("muestras") separados cada
`sample_spacing` píxeles. Esas muestras son también la regla para medir el progreso: un auto
en la muestra 50 avanzó más que uno en la 30.
"""

import math
from dataclasses import dataclass

import numpy as np

from autos.config import Config
from autos.tracks import TRACKS

# Cuántas muestras para adelante y para atrás mira `advance`, como mínimo, al buscar dónde está
# cada auto. La ventana real crece si las muestras son más finas (ver `from_points`). Como
# nunca busca más lejos, un auto no puede "teletransportar" su progreso a otro tramo cercano.
MIN_SEARCH_WINDOW = 6

# Reglas de forma que toda pista tiene que cumplir (las revisa `from_points`):
# dos tramos que están a más de 3 anchos de recorrido tienen que quedar a más de 1.2 anchos
# en línea recta. Si no, el asfalto de uno toca el del otro y un auto podría cortar camino.
APART_ALONG_TRACK = 3.0
MIN_GAP = 1.2

# Sobre cuántos píxeles de pista se mide la curvatura (más o menos el largo de un auto: un
# quiebre más corto que eso no cambia cómo se maneja).
CURVATURE_SPAN = 16.0

# Puntos intermedios por tramo al suavizar la línea entre puntos de control.
SMOOTHING_POINTS = 40


@dataclass(frozen=True)
class Track:
    """Una pista lista para usar. Todos los arrays tienen una fila por muestra (S filas).

    center: (S, 2) puntos de la línea central, en orden de carrera.
    tangent: (S, 2) hacia dónde apunta la pista en cada muestra (largo 1).
    normal: (S, 2) hacia la izquierda del piloto en cada muestra (largo 1).
    left, right: (S, 2) las dos paredes, a medio ancho de la línea central.
    curvature: (S,) cuánto dobla la pista: positivo = a la derecha, 1 / radio de la curva.
    checkpoints: (K,) índices de las muestras donde hay checkpoint.
    """

    center: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    left: np.ndarray
    right: np.ndarray
    curvature: np.ndarray
    checkpoints: np.ndarray
    width: float
    spacing: float  # distancia real entre muestras (casi igual a cfg.sample_spacing)
    search_window: int  # cuántas muestras para cada lado mira `advance`

    # --- Construcción ----------------------------------------------------------------------

    @classmethod
    def from_name(cls, name: str, cfg: Config) -> "Track":
        """Arma uno de los circuitos de tracks.py por su nombre."""
        if name not in TRACKS:
            raise ValueError(f'no hay pista "{name}". Las que hay: {", ".join(sorted(TRACKS))}')
        return cls.from_points(np.array(TRACKS[name], dtype=float), cfg)

    @classmethod
    def from_points(cls, control_points: np.ndarray, cfg: Config) -> "Track":
        """Arma una pista a partir de unos pocos puntos de control, en orden de carrera.

        1. Suaviza: pasa una curva redonda por todos los puntos (Catmull-Rom).
        2. Re-muestrea: pone puntos cada `sample_spacing` píxeles medidos sobre la curva.
           La cantidad de muestras es múltiplo de `checkpoint_every`, así los checkpoints
           quedan parejos en toda la vuelta, también al cruzar la largada.
        3. Calcula hacia dónde apunta, para qué lado dobla y dónde van las paredes.
        """
        smooth = _catmull_rom_closed(np.asarray(control_points, dtype=float))
        length = _closed_length(smooth)
        every = cfg.checkpoint_every
        n_samples = max(every, round(length / (cfg.sample_spacing * every)) * every)
        center = _resample_closed(smooth, n_samples)

        # Tangente: de la muestra anterior a la siguiente (más estable que solo la siguiente).
        ahead = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
        tangent = ahead / np.linalg.norm(ahead, axis=1, keepdims=True)
        # En pantalla la y crece para abajo: girar la tangente así da la izquierda del piloto.
        normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)

        # Curvatura: cuánto cambia el rumbo a lo largo de CURVATURE_SPAN píxeles, dividido esa
        # distancia. Positivo = el rumbo crece = dobla a la derecha. Medirla siempre sobre el
        # mismo largo hace que no dependa de lo finas que sean las muestras.
        spacing = length / n_samples
        k = max(1, round(CURVATURE_SPAN / (2 * spacing)))  # muestras para cada lado
        heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        turn = wrap_angle(np.roll(heading, -k) - np.roll(heading, k))
        curvature = turn / (2 * k * spacing)

        # Ventana de búsqueda del progreso: por el lado de adentro de una curva cerrada, el auto
        # puede pasar por las muestras hasta 3 veces más rápido de lo que avanza; +2 de margen.
        samples_per_tick = cfg.max_speed * cfg.dt / spacing
        search_window = max(MIN_SEARCH_WINDOW, math.ceil(3 * samples_per_tick) + 2)

        half = cfg.track_width / 2
        track = cls(
            center=center,
            tangent=tangent,
            normal=normal,
            left=center + normal * half,
            right=center - normal * half,
            curvature=curvature,
            checkpoints=np.arange(0, n_samples, every),
            width=cfg.track_width,
            spacing=spacing,
            search_window=search_window,
        )
        track._check_shape()
        return track

    def _check_shape(self) -> None:
        """Frena con un error claro si la pista no se puede manejar bien.

        1. Paredes plegadas: si el radio de una curva es menor que medio ancho de pista, la
           pared de adentro pasa del otro lado del centro de la curva y se cruza sola (un
           rulito en la pared).
        2. Tramos que se tocan: dos partes de la pista demasiado cerca en línea recta.
        """
        radius = 1 / np.abs(self.curvature).max()  # el de la curva más cerrada
        if radius <= self.width / 2:
            raise ValueError(
                f"con track_width={self.width:g} la pared de adentro de la curva más cerrada "
                f"(radio {radius:.0f} px) se pliega: probá con track_width menor a "
                f"{2 * radius:.0f}"
            )
        n = self.n_samples
        apart = math.ceil(APART_ALONG_TRACK * self.width / self.spacing)
        closest = np.inf
        for start in range(0, n, 256):  # de a pedazos, para no armar una matriz enorme
            rows = np.arange(start, min(start + 256, n))
            gaps = np.linalg.norm(self.center[rows, None] - self.center[None], axis=2)
            steps = np.abs(rows[:, None] - np.arange(n)[None])
            far_along_track = np.minimum(steps, n - steps) > apart
            if far_along_track.any():
                closest = min(closest, gaps[far_along_track].min())
        if closest < MIN_GAP * self.width:
            raise ValueError(
                f"dos tramos de la pista quedan a {closest:.0f} px y con track_width="
                f"{self.width:g} se tocan: hacen falta al menos {MIN_GAP * self.width:.0f} px"
            )

    # --- Consultas -------------------------------------------------------------------------

    @property
    def n_samples(self) -> int:
        """Cuántas muestras tiene la línea central (una vuelta completa)."""
        return len(self.center)

    def start_pose(self) -> tuple[float, float, float]:
        """Dónde arranca un auto: (x, y, rumbo en radianes), parado en la largada."""
        x, y = self.center[0]
        heading = np.arctan2(self.tangent[0, 1], self.tangent[0, 0])
        return float(x), float(y), float(heading)

    def gate(self, k: int) -> np.ndarray:
        """Los dos extremos del checkpoint k, de pared a pared: array (2, 2)."""
        i = self.checkpoints[k]
        return np.array([self.left[i], self.right[i]])

    def distance_to_center(self, points: np.ndarray) -> np.ndarray:
        """Distancia de cada punto (P, 2) a la línea central más cercana: (P,).

        Mide contra los tramos entre muestras, no solo contra las muestras, y contra toda la
        pista: así el asfalto es exactamente la franja de medio ancho a cada lado.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        everything = np.arange(self.n_samples)
        pieces = [
            _distance_to_segments(self, points[i : i + 256], everything[None, :]).min(axis=1)
            for i in range(0, len(points), 256)  # de a pedazos, para no armar matrices enormes
        ]
        return np.concatenate(pieces) if pieces else np.zeros(0)

    def on_track(self, points: np.ndarray) -> np.ndarray:
        """True para cada punto (P, 2) que está sobre el asfalto: (P,) de bool."""
        return self.distance_to_center(points) <= self.width / 2

    def on_track_near(self, points: np.ndarray, progress: np.ndarray) -> np.ndarray:
        """Como on_track, pero cada auto se mide solo contra su propio tramo de pista.

        points: (N, K, 2), K puntos por auto (por ejemplo, sus 4 esquinas).
        progress: (N,) en qué muestra está cada auto.
        Devuelve (N, K) de bool.

        Es mucho más rápido que mirar toda la pista (con 200 autos, eso pesa en cada tic) y
        además no deja cortar camino: un auto que se sale de su tramo choca aunque justo al
        lado pase otra parte del circuito.
        """
        points = np.asarray(points, dtype=float)
        n_cars, k = points.shape[:2]
        reach = max(self.search_window, math.ceil(1.5 * self.width / self.spacing))
        offsets = np.arange(-reach, reach + 1)
        nearby = (np.asarray(progress)[:, None] + offsets[None, :]) % self.n_samples  # (N, W)
        segments = np.repeat(nearby, k, axis=0)  # los mismos tramos para los K puntos del auto
        distance = _distance_to_segments(self, points.reshape(-1, 2), segments).min(axis=1)
        return (distance <= self.width / 2).reshape(n_cars, k)

    def advance(self, xy: np.ndarray, progress: np.ndarray) -> np.ndarray:
        """Actualiza el progreso de cada auto según dónde quedó: devuelve el progreso nuevo (N,).

        El progreso cuenta muestras sin volver a cero: en la segunda vuelta sigue en
        n_samples + algo. Para cada auto se miran solo las muestras cercanas a donde estaba
        (search_window para cada lado) y se toma la más cercana a su posición nueva.
        """
        progress = np.asarray(progress, dtype=np.int64)
        offsets = np.arange(-self.search_window, self.search_window + 1)
        candidates = (progress[:, None] + offsets[None, :]) % self.n_samples  # (N, 2W + 1)
        gaps = self.center[candidates] - np.asarray(xy, dtype=float)[:, None, :]
        nearest = (gaps**2).sum(axis=2).argmin(axis=1)
        return progress + offsets[nearest]


# --- Ayudantes de geometría ----------------------------------------------------------------


def _distance_to_segments(track: Track, points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Distancia de cada punto a cada tramo que le toca: (P, W).

    points: (P, 2). segments: (P, W) o (1, W), índices de los tramos de la línea central
    (el tramo i va de la muestra i a la i + 1) contra los que se mide cada punto.
    """
    a = track.center[segments]  # inicio de cada tramo
    ab = track.center[(segments + 1) % track.n_samples] - a  # el tramo entero
    ap = points[:, None, :] - a  # del inicio del tramo al punto
    # Dónde cae la "sombra" del punto sobre el tramo: 0 = al inicio, 1 = al final.
    t = np.clip((ap * ab).sum(axis=2) / (ab * ab).sum(axis=2), 0.0, 1.0)
    closest = a + t[:, :, None] * ab
    return np.linalg.norm(points[:, None, :] - closest, axis=2)


def _catmull_rom_closed(points: np.ndarray) -> np.ndarray:
    """Curva suave y cerrada que pasa por todos los puntos de control (Catmull-Rom).

    Cada tramo entre dos puntos se dibuja mirando también al punto anterior y al siguiente,
    así la curva llega y sale de cada punto en la misma dirección: sin "codos".
    """
    n = len(points)
    t = np.linspace(0.0, 1.0, SMOOTHING_POINTS, endpoint=False)[:, None]
    pieces = []
    for i in range(n):
        p0, p1, p2, p3 = points[i - 1], points[i], points[(i + 1) % n], points[(i + 2) % n]
        pieces.append(
            0.5
            * (
                2 * p1
                + (p2 - p0) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    return np.vstack(pieces)


def _closed_length(polyline: np.ndarray) -> float:
    """Largo total de una línea cerrada (incluye el tramo del último punto al primero)."""
    return float(np.linalg.norm(np.roll(polyline, -1, axis=0) - polyline, axis=1).sum())


def _resample_closed(polyline: np.ndarray, n_samples: int) -> np.ndarray:
    """Pone n_samples puntos a la misma distancia entre sí, medida sobre la línea cerrada."""
    closed = np.vstack([polyline, polyline[:1]])
    walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    targets = np.arange(n_samples) * walked[-1] / n_samples
    return np.stack([np.interp(targets, walked, closed[:, k]) for k in (0, 1)], axis=1)


def wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Lleva cualquier ángulo al rango -pi a pi (así 350° de giro se lee como -10°)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
