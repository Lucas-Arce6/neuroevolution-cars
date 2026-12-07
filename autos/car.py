"""Los autos: física arcade para muchos autos a la vez, choques y progreso.

Analogía: una planilla con una fila por auto y una columna por dato (x, y, rumbo, velocidad,
vivo, progreso). Cada tic de reloj se actualiza la planilla entera de una sola vez, con NumPy,
en vez de recorrer los autos uno por uno. Con 1 auto (etapa 1) o con 200 (etapa 3), el mismo
código.
"""

from dataclasses import dataclass

import numpy as np

from autos.config import Config
from autos.track import Track


@dataclass
class Cars:
    """El estado de N autos. Cada array tiene N casilleros, uno por auto.

    x, y: posición del centro del auto, en píxeles.
    heading: rumbo en radianes (0 = hacia la derecha de la pantalla; crece doblando a la derecha).
    speed: velocidad en píxeles por segundo (nunca negativa: no hay marcha atrás).
    alive: False cuando chocó. Un auto muerto queda quieto hasta que se arme otro.
    progress: en qué muestra de la línea central está, contando las vueltas.
    best_progress: lo más lejos que llegó. Retroceder no le resta nada a esto.
    """

    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    alive: np.ndarray
    progress: np.ndarray
    best_progress: np.ndarray

    @classmethod
    def at_start(cls, n: int, track: Track) -> "Cars":
        """N autos parados en la largada, todos en el mismo lugar y mirando para adelante."""
        x, y, heading = track.start_pose()
        return cls(
            x=np.full(n, x),
            y=np.full(n, y),
            heading=np.full(n, heading),
            speed=np.zeros(n),
            alive=np.ones(n, dtype=bool),
            progress=np.zeros(n, dtype=np.int64),
            best_progress=np.zeros(n, dtype=np.int64),
        )

    def __len__(self) -> int:
        return len(self.x)

    def step(self, steer: np.ndarray, pedal: np.ndarray, track: Track, cfg: Config) -> None:
        """Avanza un tic de reloj (cfg.dt segundos) para todos los autos vivos.

        steer: volante de cada auto, de -1 (todo a la izquierda) a 1 (todo a la derecha).
        pedal: de -1 (freno a fondo) a 1 (acelerador a fondo); 0 = soltar los pedales.
        """
        live = self.alive
        dt = cfg.dt
        steer = np.clip(np.asarray(steer, dtype=float), -1.0, 1.0)
        pedal = np.clip(np.asarray(pedal, dtype=float), -1.0, 1.0)

        # 1. Velocidad: el pedal empuja (o frena) y el rozamiento siempre le saca un poco.
        push = np.where(pedal >= 0, pedal * cfg.acceleration, pedal * cfg.brake)
        speed = self.speed + push * dt - cfg.drag * self.speed * dt
        speed = np.clip(speed, 0.0, cfg.max_speed)

        # 2. Rumbo: el volante gira el auto, pero con poca velocidad gira poco. Un auto
        #    quieto no puede girar en el lugar (y así no puede "hacer trompos" para sumar).
        grip = np.minimum(1.0, speed / cfg.turn_speed_ref)
        heading = self.heading + steer * cfg.max_turn_rate * grip * dt

        # 3. Posición: avanza en la dirección del rumbo, tanto como dice la velocidad.
        x = self.x + np.cos(heading) * speed * dt
        y = self.y + np.sin(heading) * speed * dt

        # Solo cambian los vivos: los muertos quedan congelados donde chocaron.
        self.speed = np.where(live, speed, 0.0)
        self.heading = np.where(live, heading, self.heading)
        self.x = np.where(live, x, self.x)
        self.y = np.where(live, y, self.y)

        # 4. Progreso: en qué muestra de la pista quedó cada auto vivo.
        if live.any():
            xy = np.stack([self.x[live], self.y[live]], axis=1)
            self.progress[live] = track.advance(xy, self.progress[live])
            self.best_progress = np.maximum(self.best_progress, self.progress)

        # 5. Choque: si alguna de las 4 esquinas quedó fuera de su tramo de asfalto, se terminó.
        #    Solo se revisan los vivos, y cada uno contra su tramo (no contra toda la pista).
        crashed = np.zeros(len(self), dtype=bool)
        if live.any():
            corners = self.corners(cfg)[live]  # (vivos, 4, 2)
            on_asphalt = track.on_track_near(corners, self.progress[live]).all(axis=1)
            crashed[live] = ~on_asphalt
        self.alive = live & ~crashed
        self.speed = np.where(crashed, 0.0, self.speed)

    def retire(self, which: np.ndarray) -> None:
        """Saca de carrera a los autos marcados (por ejemplo, por no avanzar): quedan quietos.

        Para Cars es lo mismo que un choque: dejan de moverse y no suman más progreso.
        """
        self.alive = self.alive & ~which
        self.speed = np.where(which, 0.0, self.speed)

    def corners(self, cfg: Config) -> np.ndarray:
        """Las 4 esquinas de cada auto: (N, 4, 2).

        Orden: adelante-izquierda, adelante-derecha, atrás-derecha, atrás-izquierda.
        """
        forward = np.stack([np.cos(self.heading), np.sin(self.heading)], axis=1)
        left = np.stack([np.sin(self.heading), -np.cos(self.heading)], axis=1)
        center = np.stack([self.x, self.y], axis=1)
        half_l = forward * cfg.car_length / 2
        half_w = left * cfg.car_width / 2
        return np.stack(
            [
                center + half_l + half_w,
                center + half_l - half_w,
                center - half_l - half_w,
                center - half_l + half_w,
            ],
            axis=1,
        )

    def checkpoints_passed(self, cfg: Config) -> np.ndarray:
        """Cuántos checkpoints pasó cada auto, en orden y sumando todas las vueltas: (N,)."""
        return self.best_progress // cfg.checkpoint_every

    def laps(self, track: Track) -> np.ndarray:
        """Cuántas vueltas completas dio cada auto: (N,)."""
        return self.best_progress // track.n_samples
