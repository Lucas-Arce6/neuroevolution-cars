"""El cerebro: una red neuronal chica para cada auto, calculada para todos los autos a la vez.

Analogía: un comité. Cada auto tiene 8 asesores (las neuronas del medio). Cada asesor mira los
6 números que llegan (5 rayos y la velocidad), le da a cada uno su propia importancia (sus
pesos), suma, le agrega su manía de siempre (el sesgo) y opina de -1 a 1 (tanh). Después, dos
decisores escuchan a los 8 asesores, cada uno con sus propias importancias: uno mueve el
volante (de -1 a 1) y el otro el pedal (de 0 a 1).

Todo eso son dos planillas de números por auto, como la W de `m01` (filas = neuronas,
columnas = entradas). Un cerebro "al azar" es un comité con criterios sorteados: la mayoría
maneja muy mal, y algunos pocos, de pura suerte, bastante menos mal. En la etapa 4 la
evolución va a quedarse con esos y mezclarlos.

Este archivo no sabe nada de pistas ni de Pygame: recibe números y devuelve números.
"""

from dataclasses import dataclass

import numpy as np

from autos.config import Config

N_OUTPUTS = 2  # lo que decide cada cerebro: 0 = volante, 1 = pedal
STEER, PEDAL = 0, 1

# exp(-z) con z = -1000 no entra en un float y NumPy avisa con un warning. Con |z| > 500 la
# sigmoide ya vale 0 o 1 redondo, así que recortar z no cambia nada (igual que en m01).
SIGMOID_CLIP = 500.0


# --- Activaciones (copiadas de modulos/m01_red_numpy/neurona.py) ---------------------------


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Aplasta cualquier número al rango 0 a 1. Como un pedal: de 0% a 100%."""
    z = np.clip(z, -SIGMOID_CLIP, SIGMOID_CLIP)
    return 1.0 / (1.0 + np.exp(-z))


def tanh(z: np.ndarray) -> np.ndarray:
    """Aplasta al rango -1 a 1. Como el volante: -1 todo a la izquierda, +1 todo a la derecha."""
    return np.tanh(z)


PEDAL_ACTIVATION = {"sigmoid": sigmoid, "tanh": tanh}


# --- Las entradas ---------------------------------------------------------------------------


def n_inputs(cfg: Config) -> int:
    """Cuántos números recibe cada cerebro: un rayo por sensor más la velocidad."""
    return cfg.n_rays + 1


def brain_inputs(readings: np.ndarray, speed: np.ndarray, cfg: Config) -> np.ndarray:
    """Lo que entra a cada cerebro: (N, R + 1). Todo de 0 a 1, como pide `m01`.

    readings: (N, R) lo que ve cada rayo, de 0 (pared encima) a 1 (libre).
    speed: (N,) velocidad en píxeles por segundo; se pasa a 0 (quieto) a 1 (velocidad máxima).
    """
    return np.column_stack([readings, speed / cfg.max_speed])


# --- Los cerebros ---------------------------------------------------------------------------


@dataclass
class Brains:
    """Los cerebros de N autos. En cada array, el primer índice es el auto: una "hoja" por auto.

    hidden_w: (N, H, I) la planilla de los asesores: fila = neurona, columna = entrada.
    hidden_b: (N, H) el sesgo de cada asesor.
    output_w: (N, 2, H) la planilla de los decisores: fila 0 = volante, fila 1 = pedal;
        columna = asesor.
    output_b: (N, 2) el sesgo del volante y del pedal.
    """

    hidden_w: np.ndarray
    hidden_b: np.ndarray
    output_w: np.ndarray
    output_b: np.ndarray

    @classmethod
    def random(cls, n: int, cfg: Config, rng: np.random.Generator) -> "Brains":
        """N cerebros con todos sus números sorteados.

        Cada peso sale de una campana centrada en 0 y de ancho `weight_scale`: con 1, casi
        todos quedan entre -2 y 2, mitad positivos y mitad negativos.
        """
        inputs, hidden = n_inputs(cfg), cfg.hidden_neurons
        return cls(
            hidden_w=rng.normal(0.0, cfg.weight_scale, (n, hidden, inputs)),
            hidden_b=rng.normal(0.0, cfg.weight_scale, (n, hidden)),
            output_w=rng.normal(0.0, cfg.weight_scale, (n, N_OUTPUTS, hidden)),
            output_b=rng.normal(0.0, cfg.weight_scale, (n, N_OUTPUTS)),
        )

    @classmethod
    def zeros(cls, n: int, cfg: Config) -> "Brains":
        """N cerebros con todo en 0, para armar uno a mano (en los tests)."""
        inputs, hidden = n_inputs(cfg), cfg.hidden_neurons
        return cls(
            hidden_w=np.zeros((n, hidden, inputs)),
            hidden_b=np.zeros((n, hidden)),
            output_w=np.zeros((n, N_OUTPUTS, hidden)),
            output_b=np.zeros((n, N_OUTPUTS)),
        )

    @classmethod
    def concat(cls, groups: list["Brains"]) -> "Brains":
        """Junta varios grupos de cerebros en uno solo, uno atrás del otro (arrays nuevos)."""
        return cls(
            hidden_w=np.concatenate([g.hidden_w for g in groups]),
            hidden_b=np.concatenate([g.hidden_b for g in groups]),
            output_w=np.concatenate([g.output_w for g in groups]),
            output_b=np.concatenate([g.output_b for g in groups]),
        )

    def __len__(self) -> int:
        return len(self.hidden_w)

    @property
    def n_weights(self) -> int:
        """Cuántos números tiene cada cerebro (pesos y sesgos): lo que la evolución va a ajustar."""
        return sum(a[0].size for a in (self.hidden_w, self.hidden_b, self.output_w, self.output_b))

    def select(self, which: np.ndarray) -> "Brains":
        """Los cerebros de algunos autos, como copias nuevas.

        Con .copy() siempre: si la copia compartiera la memoria con el original (el link del
        Google Doc), cambiar un cerebro elegido cambiaría también el de la tanda.
        """
        return Brains(
            hidden_w=self.hidden_w[which].copy(),
            hidden_b=self.hidden_b[which].copy(),
            output_w=self.output_w[which].copy(),
            output_b=self.output_b[which].copy(),
        )

    def think(self, inputs: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
        """El forward pass: de lo que ve cada auto a lo que hace. Todos los autos de una vez.

        inputs: (N, I) lo que entra a cada cerebro (ver `brain_inputs`).
        Devuelve (hidden, decision):
            hidden: (N, H) lo que opina cada asesor, de -1 a 1 (sirve para dibujar la red).
            decision: (N, 2) columna 0 = volante (-1 a 1), columna 1 = pedal (0 a 1 con
                sigmoide; -1 a 1 con tanh, donde lo negativo frena).
        """
        # Capa del medio. Es la neurona de m01 (activación(W · x + b)) para las 8 neuronas de
        # los 200 autos juntas: `@` multiplica la planilla de cada auto por sus entradas, auto
        # por auto. Las entradas se paran como columna ([:, :, None]) para que la cuenta
        # encaje, y después se vuelven a acostar ([:, :, 0]).
        hidden = tanh((self.hidden_w @ inputs[:, :, None])[:, :, 0] + self.hidden_b)

        # Capa de salida: lo mismo, pero lo que entra son las opiniones de los asesores.
        raw = (self.output_w @ hidden[:, :, None])[:, :, 0] + self.output_b

        # Cada salida con su activación: el volante con tanh (-1 a 1) y el pedal con la que
        # diga la perilla.
        steer = tanh(raw[:, STEER])
        pedal = PEDAL_ACTIVATION[cfg.pedal_activation](raw[:, PEDAL])
        return hidden, np.column_stack([steer, pedal])
