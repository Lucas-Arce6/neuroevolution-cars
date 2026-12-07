"""La evolución: de una generación de cerebros a la siguiente, quedándose con lo que funciona.

Analogía: un criadero de pilotos. Cada generación corre una tanda (race.py). Al terminar:
    1. puntaje: hasta dónde llegó cada uno por la pista, en orden (la tabla de posiciones)
    2. élite: los mejores pasan intactos a la generación siguiente
    3. torneo: para cada lugar que queda se eligen dos padres; gana el que llegó más lejos
       entre unos pocos sacados de un sombrero
    4. cruce: el hijo arma su comité con asesores enteros de la mamá y del papá
    5. mutación: a algunos números del hijo se les da un empujoncito al azar

Nadie le enseña a manejar a nadie: los que manejan mejor tienen más hijos, y los hijos se
parecen a sus padres con alguna novedad. Generación tras generación, eso alcanza.

Todo con NumPy y sin Pygame. Los cerebros nuevos siempre son arrays nuevos: nunca se cambia en
el lugar un cerebro que está corriendo (los de la tanda los usa race.py por referencia).
"""

from dataclasses import dataclass

import numpy as np

from autos.brain import N_OUTPUTS, Brains
from autos.config import Config
from autos.race import Race, RaceResult
from autos.storage import Champion
from autos.track import Track

# --- 1. El puntaje (fitness) ---------------------------------------------------------------


def fitness(result: RaceResult, track: Track) -> np.ndarray:
    """El puntaje de cada auto: hasta dónde llegó por la pista, medido en vueltas. (N,)

    0.5 = media vuelta; 2.25 = dos vueltas y un cuarto. Sale de `progress`, que avanza solo
    pasando por la pista en orden (como los checkpoints, pero más fino, así casi no hay
    empates): girar en círculos o ir para atrás no suma nada. Y como la tanda dura lo mismo
    para todos, entre los que no chocan llega más lejos el más rápido.
    """
    return result.progress / track.n_samples


# --- 2 a 5. De una generación a la siguiente -----------------------------------------------


def tournament(scores: np.ndarray, n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Elige n padres por torneo: devuelve sus números de auto. (n,)

    Para cada padre se sacan `tournament_size` autos de un sombrero (puede salir dos veces el
    mismo) y gana el de mejor puntaje. Los buenos ganan seguido, pero alguno del montón a
    veces cae en un torneo flojo y también es padre: eso mantiene variedad.
    """
    entrants = rng.integers(0, len(scores), size=(n, cfg.tournament_size))  # (n, k)
    winner = np.argmax(scores[entrants], axis=1)  # en qué columna está el mejor de cada fila
    return entrants[np.arange(n), winner]


def crossover(mothers: Brains, fathers: Brains, rng: np.random.Generator) -> Brains:
    """Un hijo por cada pareja (mothers[i], fathers[i]), mezclando asesores enteros.

    Para cada asesor (neurona del medio) se tira una moneda: el hijo se lo lleva entero de la
    mamá o del papá, con todo lo que lo define (lo que mira de cada sensor, su sesgo y cuánto
    lo escuchan el volante y el pedal). Mezclar asesores enteros, y no números sueltos, no
    rompe a un asesor que funcionaba bien a medias de cada lado.
    """
    n, hidden = mothers.hidden_b.shape
    from_father = rng.random((n, hidden)) < 0.5  # (N, H): True = ese asesor viene del papá
    bias_from_father = rng.random((n, N_OUTPUTS)) < 0.5  # el sesgo del volante y del pedal

    # np.where siempre arma arrays nuevos: el hijo no comparte memoria con ningún padre.
    return Brains(
        hidden_w=np.where(from_father[:, :, None], fathers.hidden_w, mothers.hidden_w),
        hidden_b=np.where(from_father, fathers.hidden_b, mothers.hidden_b),
        output_w=np.where(from_father[:, None, :], fathers.output_w, mothers.output_w),
        output_b=np.where(bias_from_father, fathers.output_b, mothers.output_b),
    )


def mutate(brains: Brains, cfg: Config, rng: np.random.Generator) -> Brains:
    """Los mismos cerebros con algunos números cambiados un poco (copias nuevas).

    Cada número tiene `mutation_rate` de chances de mutar (0.1 = 1 de cada 10). Al que muta
    se le suma un empujoncito al azar de tamaño `mutation_strength`, para un lado o para el
    otro. Es la única forma de que aparezca algo que ningún padre tenía.
    """

    def nudge(weights: np.ndarray) -> np.ndarray:
        hit = rng.random(weights.shape) < cfg.mutation_rate
        return weights + hit * rng.normal(0.0, cfg.mutation_strength, weights.shape)

    return Brains(
        hidden_w=nudge(brains.hidden_w),
        hidden_b=nudge(brains.hidden_b),
        output_w=nudge(brains.output_w),
        output_b=nudge(brains.output_b),
    )


def next_generation(
    brains: Brains, scores: np.ndarray, cfg: Config, rng: np.random.Generator
) -> Brains:
    """La generación siguiente: misma cantidad de cerebros, todos en arrays nuevos.

    Los primeros `elite` son los mejores de esta generación, intactos y ordenados (el 0 es el
    mejor). El resto son hijos: torneo para elegir mamá y papá, cruce y mutación.
    """
    best_first = np.argsort(-scores, kind="stable")
    elite = brains.select(best_first[: cfg.elite])  # select copia: la élite no se toca más

    n_children = len(brains) - cfg.elite
    mothers = brains.select(tournament(scores, n_children, cfg, rng))
    fathers = brains.select(tournament(scores, n_children, cfg, rng))
    children = mutate(crossover(mothers, fathers, rng), cfg, rng)
    return Brains.concat([elite, children])


# --- Correr tandas sin dibujar, en varios núcleos a la vez ---------------------------------


def run_race(brains: Brains, cfg: Config) -> RaceResult:
    """Corre una tanda entera sin dibujar y devuelve su resultado."""
    race = Race(brains, _track(cfg), cfg)
    race.run()
    return race.result()


_tracks: dict[Config, Track] = {}


def _track(cfg: Config) -> Track:
    """La pista de esta Config, armada una sola vez por proceso (cada núcleo arma la suya)."""
    if cfg not in _tracks:
        _tracks[cfg] = Track.from_name(cfg.track_name, cfg)
    return _tracks[cfg]


class Finished:
    """Una parte de tanda que ya se corrió acá mismo (con un solo núcleo)."""

    def __init__(self, result: RaceResult):
        self.result = result

    def ready(self) -> bool:
        return True

    def get(self) -> RaceResult:
        return self.result


class PendingRace:
    """Una tanda que se está corriendo en otros núcleos: se puede preguntar si terminó."""

    def __init__(self, parts: list):
        self.parts = parts  # una parte por núcleo, en el orden de los autos

    def done(self) -> bool:
        return all(part.ready() for part in self.parts)

    def result(self) -> RaceResult:
        """Espera a que terminen todas las partes y las junta, en el orden de los autos."""
        return RaceResult.concat([part.get() for part in self.parts])


class ParallelRaces:
    """Corre tandas sin dibujar repartiendo los autos entre `workers` núcleos del procesador.

    Analogía: abrir varias cajas en el súper. Los autos no se chocan entre sí (cada uno corre
    solo en su pista), así que da exactamente lo mismo correr los 200 juntos que 6 grupos de
    33 al mismo tiempo, cada grupo en un núcleo. Hay un test que lo controla.

    Con workers=1 corre todo acá mismo, sin abrir procesos. Los procesos se abren la primera
    vez que hacen falta (tardan un segundo en arrancar) y quedan listos para las siguientes.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.workers = min(cfg.workers, cfg.n_cars)
        self._pool = None

    def submit(self, brains: Brains) -> PendingRace:
        """Larga la tanda de estos cerebros y vuelve enseguida, sin esperar a que termine."""
        if self.workers == 1:
            return PendingRace([Finished(run_race(brains, self.cfg))])
        if self._pool is None:
            # Se importa recién acá: en el navegador (la demo web) no hay procesos, y con
            # workers=1 nunca se llega a esta línea.
            import multiprocessing

            self._pool = multiprocessing.Pool(self.workers)
        groups = np.array_split(np.arange(len(brains)), self.workers)
        return PendingRace(
            [self._pool.apply_async(run_race, (brains.select(g), self.cfg)) for g in groups]
        )

    def run(self, brains: Brains) -> RaceResult:
        """Corre la tanda de estos cerebros y espera el resultado."""
        return self.submit(brains).result()

    def close(self) -> None:
        """Cierra los procesos, aunque estén a mitad de una tanda (al salir con Esc en turbo)."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None


# --- Generación tras generación ------------------------------------------------------------


@dataclass(frozen=True)
class GenerationStats:
    """Cómo le fue a una generación. Puntajes en vueltas (ver `fitness`)."""

    generation: int
    best: float  # el puntaje del mejor
    mean: float  # el promedio de todos
    best_lap: float  # la vuelta más rápida de todos, en segundos (infinito si nadie dio una)
    lapped: int  # cuántos autos completaron al menos una vuelta
    crashed: int  # cuántos chocaron
    stalled: int  # cuántos sacó el comisario por no avanzar
    seconds: float  # cuánto duró la tanda


class Evolution:
    """La evolución entera: la tanda de la generación en curso y el historial de las anteriores.

    Dos formas de correr una generación, que dan exactamente lo mismo:
    - en vivo, tic por tic con `step()`, para dibujarla (train.py con ventana);
    - de una, sin dibujar, con `ParallelRaces` (train.py sin ventana, o la tecla T de turbo).

    Todo el azar (cerebros de la generación 1, torneos, cruces, mutaciones) sale de un solo
    sorteo que arranca con `seed`: la misma semilla da siempre la misma evolución.

    champion: el mejor cerebro visto hasta ahora, como copia aparte (etapa 5). Con élite es
    también el auto 0 de la generación en curso; sin élite la población lo puede perder, pero
    el campeón queda guardado acá igual. None hasta que termina la generación 1.
    """

    def __init__(self, track: Track, cfg: Config):
        self.track = track
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.generation = 1
        self.history: list[GenerationStats] = []
        self.champion: Champion | None = None
        self.race = Race(Brains.random(cfg.n_cars, cfg, self.rng), track, cfg)

    def step(self) -> None:
        """Un tic de la tanda de la generación en curso (si ya terminó, no hace nada)."""
        self.race.step()

    def close_generation(self, result: RaceResult | None = None) -> GenerationStats:
        """Cierra la generación en curso y arranca la siguiente. Devuelve cómo le fue.

        result: el resultado de esta generación si se corrió sin dibujar (con `ParallelRaces`). Si no
        llega, se usa la tanda en pantalla, terminándola primero si hacía falta.
        """
        if result is None:
            self.race.run()
            result = self.race.result()
        scores = fitness(result, self.track)
        stats = GenerationStats(
            generation=self.generation,
            best=float(scores.max()),
            mean=float(scores.mean()),
            best_lap=float(result.best_lap.min()),
            lapped=int((result.progress >= self.track.n_samples).sum()),
            crashed=int(result.crashed.sum()),
            stalled=int(result.stalled.sum()),
            seconds=result.time,
        )
        self.history.append(stats)
        self._crown(scores, result)
        brains = next_generation(self.race.brains, scores, self.cfg, self.rng)
        self.generation += 1
        self.race = Race(brains, self.track, self.cfg)
        return stats

    def _crown(self, scores: np.ndarray, result: RaceResult) -> None:
        """Si el mejor de esta generación superó al campeón, pasa a ser el campeón (una copia).

        Solo si lo supera: con élite el campeón repite su puntaje en cada generación, y así
        queda anotada la generación en que lo hizo por primera vez.
        """
        best = int(np.argmax(scores))
        if self.champion is None or scores[best] > self.champion.score:
            self.champion = Champion(
                brains=self.race.brains.select(np.array([best])),  # copia: nadie más la toca
                cfg=self.cfg,
                generation=self.generation,
                score=float(scores[best]),
                best_lap=float(result.best_lap[best]),
            )

    def run_generations(self, n: int, runner: ParallelRaces) -> list[GenerationStats]:
        """Corre n generaciones enteras sin dibujar. Devuelve cómo le fue a cada una."""
        return [self.close_generation(runner.run(self.race.brains)) for _ in range(n)]

    @property
    def record(self) -> GenerationStats | None:
        """La generación con el mejor puntaje hasta ahora (None si todavía no terminó ninguna)."""
        return max(self.history, key=lambda s: s.best, default=None)
