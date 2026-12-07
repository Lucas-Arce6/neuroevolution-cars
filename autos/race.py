"""Una tanda: N autos, cada uno manejado por su cerebro, desde la largada hasta que terminan.

Analogía: una tanda de karting de alquiler. Salen todos juntos de la largada y cada uno maneja
como le sale. El que choca queda afuera; el que se queda dando vueltas sin avanzar (o
estacionado) lo saca el comisario después de `stall_seconds` sin pasar un checkpoint nuevo. La
tanda termina cuando no queda nadie o se cumple `race_seconds`.

Cada tic de reloj, para todos los autos vivos a la vez:
    1. moverse: la física avanza el auto con el volante y el pedal que eligió (car.py)
    2. el comisario: afuera los que no avanzan
    3. ver: los rayos y la velocidad (sensors.py)
    4. pensar: el cerebro convierte eso en volante y pedal para el tic que viene (brain.py)

No importa Pygame: en la etapa 4 la misma tanda corre sin ventana para entrenar rápido.
"""

from dataclasses import dataclass

import numpy as np

from autos.brain import Brains, brain_inputs, n_inputs
from autos.car import Cars
from autos.config import Config
from autos.sensors import read_sensors
from autos.track import Track

# Para no saltar de un auto a otro en cada cuadro cuando van parejos, el que va primero cambia
# solo si otro lo pasa por más de estas muestras de pista (3 × 8 px, un auto y algo) o si choca.
LEADER_MARGIN = 3


@dataclass
class RaceResult:
    """Lo que deja una tanda terminada, auto por auto. Todos los arrays tienen N casilleros.

    progress: hasta qué muestra de la pista llegó cada uno, en orden y sumando vueltas.
    crashed: True si chocó contra la pared.
    stalled: True si lo sacó el comisario por no avanzar.
    best_lap: su vuelta más rápida, en segundos (infinito si no completó ninguna).
    time: cuánto duró la tanda, en segundos.

    Es lo único que necesita la evolución para poner puntajes, y es chico: se puede mandar
    de un núcleo del procesador a otro (ver evolution.py).
    """

    progress: np.ndarray
    crashed: np.ndarray
    stalled: np.ndarray
    best_lap: np.ndarray
    time: float

    @classmethod
    def concat(cls, parts: list["RaceResult"]) -> "RaceResult":
        """Junta los resultados de varias tandas en uno, uno atrás del otro."""
        return cls(
            progress=np.concatenate([p.progress for p in parts]),
            crashed=np.concatenate([p.crashed for p in parts]),
            stalled=np.concatenate([p.stalled for p in parts]),
            best_lap=np.concatenate([p.best_lap for p in parts]),
            time=max(p.time for p in parts),
        )


class Race:
    """Una tanda de autos con sus cerebros. Todo el estado vive en arrays con una fila por auto.

    cars: posición, velocidad, vivo o no, progreso (ver car.py).
    readings: (N, R) lo que ven los rayos ahora.
    inputs, hidden, decision: lo último que vio, opinó y decidió cada cerebro (para el panel).
        Un auto fuera de carrera conserva lo último que hizo.
    stalled: (N,) True si lo sacó el comisario por no avanzar (no chocó).
    best_lap: (N,) la vuelta más rápida de cada uno, en segundos (infinito si todavía ninguna).
    time: segundos desde la largada.
    leader: qué auto va primero (el que sigue la cámara del panel).
    """

    def __init__(self, brains: Brains, track: Track, cfg: Config):
        n = len(brains)
        self.brains = brains
        self.track = track
        self.cfg = cfg
        self.cars = Cars.at_start(n, track)
        self.readings = read_sensors(self.cars, track, cfg)
        self.inputs = np.zeros((n, n_inputs(cfg)))
        self.hidden = np.zeros((n, cfg.hidden_neurons))
        self.decision = np.zeros((n, 2))
        self.stalled = np.zeros(n, dtype=bool)
        self.best_lap = np.full(n, np.inf)
        self.time = 0.0
        self.leader = 0
        self._checkpoints = np.zeros(n, dtype=np.int64)  # el mejor checkpoint de cada uno
        self._since_checkpoint = np.zeros(n)  # segundos desde su último checkpoint nuevo
        self._laps = np.zeros(n, dtype=np.int64)  # vueltas completas de cada uno
        self._lap_start = np.zeros(n)  # cuándo empezó la vuelta en curso de cada uno
        self._think()  # así el panel tiene qué mostrar antes del primer tic

    @property
    def done(self) -> bool:
        """La tanda terminó: no queda nadie en carrera o se acabó el tiempo."""
        # El margen chiquito es porque sumar 1/60 muchas veces no da exacto (59.99999...).
        return not self.cars.alive.any() or self.time >= self.cfg.race_seconds - 1e-9

    @property
    def crashed(self) -> np.ndarray:
        """(N,) True si chocó contra la pared."""
        return ~self.cars.alive & ~self.stalled

    def step(self) -> None:
        """Un tic de reloj: moverse con lo que decidió, el comisario, mirar y pensar de nuevo.

        Pensar va al final (y una vez en el constructor) para que rayos, entradas, opiniones y
        decisiones sean siempre del mismo instante: lo que muestra el panel encaja.
        """
        if self.done:
            return
        steer, pedal = self.decision[:, 0], self.decision[:, 1]
        self.cars.step(steer, pedal, self.track, self.cfg)
        self.time += self.cfg.dt
        self._time_laps()
        self._marshal()
        self.readings = read_sensors(self.cars, self.track, self.cfg)
        self._think()
        self._update_leader()

    def run(self) -> None:
        """Corre la tanda entera de una vez, sin dibujar nada."""
        while not self.done:
            self.step()

    def result(self) -> RaceResult:
        """Lo que deja la tanda hasta ahora, auto por auto (copias: la tanda no cambia)."""
        return RaceResult(
            progress=self.cars.best_progress.copy(),
            crashed=self.crashed.copy(),
            stalled=self.stalled.copy(),
            best_lap=self.best_lap.copy(),
            time=self.time,
        )

    def _time_laps(self) -> None:
        """El cronómetro: cuando un auto cruza la largada, anota cuánto tardó esa vuelta.

        La primera vuelta cuenta desde que se larga parado; las siguientes son lanzadas (más
        rápidas). Se queda con la mejor de cada uno.
        """
        laps = self.cars.laps(self.track)
        new_lap = laps > self._laps
        if new_lap.any():
            lap_time = self.time - self._lap_start
            self.best_lap = np.where(new_lap, np.minimum(self.best_lap, lap_time), self.best_lap)
            self._lap_start = np.where(new_lap, self.time, self._lap_start)
            self._laps = laps

    def _think(self) -> None:
        """Los cerebros de los autos vivos miran sus sensores y deciden volante y pedal.

        Los que están fuera de carrera no pasan por el cerebro: un auto chocado lee todo 0
        (sensores apagados) y su cerebro lo tomaría como "pared encima". Mejor ni preguntarle.
        """
        live = np.flatnonzero(self.cars.alive)
        if len(live) == 0:
            return
        inputs = brain_inputs(self.readings[live], self.cars.speed[live], self.cfg)
        hidden, decision = self.brains.select(live).think(inputs, self.cfg)
        self.inputs[live] = inputs
        self.hidden[live] = hidden
        self.decision[live] = decision

    def _marshal(self) -> None:
        """El comisario: afuera el que pasó `stall_seconds` sin llegar a un checkpoint nuevo.

        Así no hay trampa posible: dar vueltas en círculo o quedarse quieto no suma nada y,
        además, termina la tanda (si no, uno estacionado la haría durar para siempre).
        """
        passed = self.cars.checkpoints_passed(self.cfg)
        new = passed > self._checkpoints
        self._checkpoints = np.maximum(self._checkpoints, passed)
        self._since_checkpoint = np.where(new, 0.0, self._since_checkpoint + self.cfg.dt)
        stuck = self.cars.alive & (self._since_checkpoint >= self.cfg.stall_seconds - 1e-9)
        if stuck.any():
            self.cars.retire(stuck)
            self.stalled |= stuck

    def _update_leader(self) -> None:
        """Elige al que va primero entre los vivos. Si ya no queda nadie, queda el último."""
        alive = self.cars.alive
        if not alive.any():
            return
        progress = np.where(alive, self.cars.progress, np.iinfo(np.int64).min)
        ahead = int(np.argmax(progress))
        if not alive[self.leader] or progress[ahead] > progress[self.leader] + LEADER_MARGIN:
            self.leader = ahead
