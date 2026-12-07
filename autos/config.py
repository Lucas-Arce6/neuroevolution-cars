"""Todas las perillas del proyecto en un solo lugar.

Cambiar una perilla sin tocar el código:
    python proyectos/p01_autos/drive.py --set track_width=60 --set max_speed=400
"""

import math
from dataclasses import dataclass, fields, replace

# Las activaciones que puede usar el pedal del cerebro (ver brain.py).
PEDAL_ACTIVATIONS = ("sigmoid", "tanh")

# Las perillas que pueden valer 0: la semilla, y dos partes de la evolución que se pueden
# apagar para ver qué pasa sin ellas (sin élite, sin mutación).
ZERO_OK = ("seed", "elite", "mutation_rate")


@dataclass(frozen=True)
class Config:
    """Las perillas. frozen=True: nadie puede cambiar una por accidente a mitad de la carrera."""

    # --- Ventana -------------------------------------------------------------------------
    window_width: int = 1280
    window_height: int = 800
    panel_width: int = 340  # la hoja de tiempos de la derecha; la pista ocupa el resto
    fps: int = 60

    # --- Tiempo --------------------------------------------------------------------------
    # Paso fijo: cada "tic" de la simulación avanza siempre 1/60 de segundo, con o sin
    # ventana. Así entrenar rápido sin ventana da exactamente lo mismo que mirarlo.
    dt: float = 1 / 60

    # --- Pista ---------------------------------------------------------------------------
    track_name: str = "parque"  # uno de los circuitos de tracks.py
    track_width: float = 80.0  # ancho del asfalto, en píxeles
    sample_spacing: float = 8.0  # cada cuántos píxeles se marca un punto de la línea central
    checkpoint_every: int = 12  # un checkpoint cada tantos puntos (12 × 8 px ≈ 100 px)

    # --- Auto ----------------------------------------------------------------------------
    car_length: float = 22.0
    car_width: float = 11.0
    max_speed: float = 320.0  # píxeles por segundo
    acceleration: float = 260.0  # cuánta velocidad gana por segundo con el pedal a fondo
    brake: float = 520.0  # cuánta pierde por segundo frenando a fondo
    drag: float = 0.6  # rozamiento: qué parte de la velocidad pierde por segundo sin acelerar
    max_turn_rate: float = 3.2  # cuánto gira por segundo con el volante a fondo (radianes)
    turn_speed_ref: float = 90.0  # por debajo de esta velocidad el volante pierde fuerza
    meters_per_pixel: float = 0.2  # solo para mostrar km/h: el auto mide 22 px ≈ 4.4 m

    # --- Sensores (etapa 2) --------------------------------------------------------------
    n_rays: int = 5  # cuántos rayos tiene cada auto
    ray_spread: float = 180.0  # abanico en grados: 180 = de la izquierda (-90°) a la derecha (90°)
    ray_length: float = 200.0  # hasta dónde ve cada rayo, en píxeles (2.5 anchos de pista)

    # --- Cerebro (etapa 3) ---------------------------------------------------------------
    hidden_neurons: int = 8  # cuántas neuronas tiene la capa del medio
    weight_scale: float = 1.0  # qué tan fuertes nacen los pesos al azar (1: casi todos de -2 a 2)
    # La activación del pedal: "sigmoid" va de 0 a 1 (el cerebro acelera o suelta, no frena);
    # "tanh" va de -1 a 1 (los negativos frenan).
    pedal_activation: str = "sigmoid"

    # --- Tanda de autos (etapa 3) --------------------------------------------------------
    n_cars: int = 200  # cuántos autos corren a la vez, cada uno con su cerebro
    stall_seconds: float = 5.0  # sale de carrera el que pasa este tiempo sin un checkpoint nuevo
    race_seconds: float = 45.0  # una tanda dura como mucho esto, aunque queden autos vivos

    # --- Evolución (etapa 4) -------------------------------------------------------------
    # Cada generación es una tanda. Al terminar, los mejores pasan intactos (la élite) y el
    # resto de los lugares se llena con hijos: dos padres elegidos por torneo, mezclados
    # (cruce) y con algunos números cambiados un poco (mutación). Ver evolution.py.
    elite: int = 10  # cuántos de los mejores pasan intactos a la siguiente generación (0 = nadie)
    tournament_size: int = (
        3  # cuántos autos se sortean en cada torneo; el de mejor puntaje es padre
    )
    mutation_rate: float = 0.1  # qué parte de los números de cada hijo muta (0.1 = 1 de cada 10)
    mutation_strength: float = 0.3  # cuánto cambia, más o menos, cada número que muta
    generations: int = 30  # cuántas generaciones entrena train.py sin ventana
    workers: int = 6  # cuántos núcleos del procesador corren la tanda sin dibujar (1 = uno solo)

    # --- Azar ----------------------------------------------------------------------------
    seed: int = 0

    def __post_init__(self) -> None:
        """Revisa que todas las perillas de medida sean números comunes y mayores que 0.

        Un 0 o un negativo no da error enseguida: rompe la física más tarde y sin avisar
        (por ejemplo, turn_speed_ref=0 divide 0 por 0 y el auto "choca" en el primer tic).
        """
        for f in fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, int | float):
                continue
            if not math.isfinite(value):
                raise ValueError(f'"{f.name}" tiene que ser un número común, y llegó {value}')
            if f.name in ZERO_OK:
                if value < 0:
                    raise ValueError(f'"{f.name}" no puede ser negativa, y llegó {value}')
            elif value <= 0:
                raise ValueError(f'"{f.name}" tiene que ser mayor que 0, y llegó {value}')
        if self.elite >= self.n_cars:
            raise ValueError(
                f'"elite" tiene que ser menor que "n_cars" ({self.n_cars}): si pasan todos '
                f"intactos no nace ningún hijo y nada cambia nunca. Llegó {self.elite}"
            )
        if self.mutation_rate > 1:
            raise ValueError(
                f'"mutation_rate" es una parte de los números, de 0 a 1 (1 = todos), '
                f"y llegó {self.mutation_rate}"
            )
        if self.ray_spread > 360:
            raise ValueError(
                f'"ray_spread" es un abanico en grados: como mucho 360 (la vuelta entera), '
                f"y llegó {self.ray_spread}"
            )
        if self.pedal_activation not in PEDAL_ACTIVATIONS:
            raise ValueError(
                f'"pedal_activation" tiene que ser {" o ".join(PEDAL_ACTIVATIONS)}, '
                f'y llegó "{self.pedal_activation}"'
            )

    @classmethod
    def with_overrides(cls, pairs: list[str], base: "Config | None" = None) -> "Config":
        """Devuelve una Config con algunas perillas cambiadas, a partir de textos "campo=valor".

        Convierte cada valor al tipo del valor por defecto (int, float o str), así
        "track_width=60" queda como 60.0 y "fps=30" como 30. Las perillas que no se nombran
        quedan como en `base` (de fábrica, si no llega ninguna): así se pueden tocar las
        perillas de un campeón guardado sin perder las suyas.
        """
        defaults = cls()
        types = {f.name: type(getattr(defaults, f.name)) for f in fields(cls)}
        changes = {}
        for pair in pairs:
            if "=" not in pair:
                raise ValueError(f'"{pair}": escribilo como campo=valor, por ejemplo fps=30')
            name, raw = (part.strip() for part in pair.split("=", 1))
            if name not in types:
                raise ValueError(f'la perilla "{name}" no existe. Las que hay: {", ".join(types)}')
            try:
                changes[name] = types[name](raw)
            except ValueError:
                kind = {int: "un número entero", float: "un número"}.get(types[name], "un texto")
                raise ValueError(f'"{name}" tiene que ser {kind}, y llegó "{raw}"') from None
        return replace(base if base is not None else defaults, **changes)
