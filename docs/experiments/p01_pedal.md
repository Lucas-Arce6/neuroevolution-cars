# P1 etapa 5: el campeón en la pista nueva y el pedal con freno (6/12/2026)

Preguntas:
1. ¿El campeón aprendió a manejar o se memorizó su pista? Se lo larga solo en la Costanera,
   que nunca vio (va al revés: curvas a la derecha).
2. ¿El pedal con freno (`tanh`, de -1 a 1) le gana al pedal sin freno (`sigmoid`, de 0 a 1)?
3. ¿Entrenar más generaciones lo hace manejar mejor en cualquier pista, o solo en la suya?
   (sección 4)

Cómo: cada fila es un entrenamiento de 20 generaciones de 200 autos
(`train.py --headless --set generations=20 --set pedal_activation=... --set max_speed=...
--set seed=...`) y después el examen del campeón (`champion.py --headless`): 45 s solo en cada
pista. Dos velocidades de auto: 320 px/s (la de fábrica) y 450 px/s (un auto más rápido, al que
las curvas le piden bajar la velocidad). Logs en `runs/p01/exp_pedal/` y `runs/p01/exp_costanera/`
(fuera de git); campeones en `checkpoints/p01/exp_pedal/` y `checkpoints/p01/exp_costanera/`.

## 1. Aprenden en el Parque, examen en la Costanera

| Pedal | Auto | Semilla | Parque: vueltas, mejor vuelta | Costanera: vueltas, cómo terminó | Promedio de la población, gen. 20 | La mitad da la vuelta en la gen. |
|---|---|---|---|---|---|---|
| sigmoid | 320 | 1 | 5.12, 8.6 s | 4.78, llegó al final | 4.13 | 8 |
| sigmoid | 320 | 2 | 5.10, 8.6 s | 4.80, llegó al final | 4.21 | 7 |
| sigmoid | 320 | 3 | 5.12, 8.6 s | 4.78, llegó al final | 3.94 | 10 |
| tanh | 320 | 1 | 5.12, 8.6 s | 4.81, llegó al final | 4.21 | 11 |
| tanh | 320 | 2 | 5.11, 8.6 s | 4.80, llegó al final | 3.91 | 10 |
| tanh | 320 | 3 | 5.11, 8.6 s | 4.81, llegó al final | 3.81 | 15 |
| sigmoid | 450 | 1 | 5.74, 7.6 s | 1.25, chocó a los 11.6 s | 3.67 | 8 |
| sigmoid | 450 | 2 | 5.76, 7.6 s | 1.25, chocó a los 11.7 s | 3.62 | 9 |
| sigmoid | 450 | 3 | 5.78, 7.5 s | 5.13, llegó al final | 3.44 | 11 |
| sigmoid | 450 | 4 | 5.67, 7.7 s | 1.25, chocó a los 11.8 s | 4.12 | 8 |
| sigmoid | 450 | 5 | 5.77, 7.5 s | 1.25, chocó a los 11.8 s | 3.87 | 10 |
| tanh | 450 | 1 | 5.69, 7.7 s | 1.24, chocó a los 11.7 s | 3.18 | 12 |
| tanh | 450 | 2 | 5.80, 7.5 s | 1.24, chocó a los 11.6 s | 3.22 | 15 |
| tanh | 450 | 3 | 5.77, 7.5 s | 4.96, llegó al final | 2.36 | nunca |
| tanh | 450 | 4 | 5.78, 7.5 s | 1.25, chocó a los 11.8 s | 3.20 | 12 |
| tanh | 450 | 5 | 5.66, 7.7 s | 1.25, chocó a los 11.6 s | 3.67 | 15 |

Por grupo:

| Grupo | Pasan la Costanera sin chocar | Promedio de la población, gen. 20 |
|---|---|---|
| sigmoid, 320 | 3 de 3 | 4.09 |
| tanh, 320 | 3 de 3 | 3.98 |
| sigmoid, 450 | 1 de 5 | 3.74 |
| tanh, 450 | 1 de 5 | 3.13 |

(La semilla 0, medida antes, había dado sigmoid choca y tanh pasa a 450. Con 5 semillas más,
no se repite: fue suerte.)

## 2. Aprenden en la Costanera (auto de 450), examen en el Parque

| Pedal | Semilla | Costanera: vueltas, mejor vuelta | Parque: cómo terminó | Promedio de la población, gen. 20 | La mitad da la vuelta en la gen. |
|---|---|---|---|---|---|
| sigmoid | 1 | 5.30, 8.2 s | chocó a los 6.9 s | 3.58 | 8 |
| sigmoid | 2 | 5.23, 8.3 s | chocó a los 1.5 s | 3.09 | 7 |
| sigmoid | 3 | 5.21, 8.4 s | chocó a los 7.1 s | 3.23 | 11 |
| tanh | 1 | 5.25, 8.4 s | chocó a los 7.1 s | 2.88 | 13 |
| tanh | 2 | 5.26, 8.3 s | chocó a los 4.2 s | 2.18 | 18 |
| tanh | 3 | 5.21, 8.4 s | chocó a los 7.0 s | 2.27 | 18 |

## 3. Un campeón de 320, con un auto más rápido (`champion.py --set max_speed=...`)
Campeón sigmoid de 320, semilla 1. Mismo cerebro, otro auto:

| Auto | Parque (su pista) | Costanera |
|---|---|---|
| 320 (el suyo) | 5.12, llegó al final | 4.78, llegó al final |
| 360 | chocó a los 7.0 s | chocó a los 11.7 s |
| 400 | chocó a los 5.9 s | chocó a los 5.9 s |

## 4. ¿Más generaciones, mejor piloto? Cada campeón nuevo, examinado en la Costanera
El entrenamiento oficial (de fábrica, semilla 0, 30 generaciones: `runs/p01/campeon_oficial.log`)
dejó un campeón de la generación 29 que da 5.25 vueltas en el Parque y **choca en la Costanera a
los 6.5 s**. Pero en las primeras pruebas, campeones de la generación 15 a 20 la pasaban. Para
ver cuándo cambia, se entrenaron 40 generaciones con 3 semillas (auto de 320, sin freno) y se
examinó en la Costanera a cada campeón nuevo apenas apareció.

Semilla 0 (la del entrenamiento oficial: sus primeras 30 generaciones son las mismas):

| Gen. | Parque: vueltas, mejor vuelta | Costanera |
|---|---|---|
| 1 | 0.76, - | chocó a los 3.4 s |
| 2 | 4.86, 8.95 s | 4.26, llegó al final |
| 3 | 4.93, 8.85 s | chocó a los 13.1 s |
| 5 a 26 (8 campeones) | de 5.01 a 5.22, de 8.80 a 8.43 s | todos llegan al final, con 4.79 a 4.83 |
| **29** | **5.25, 8.40 s** | **chocó a los 6.5 s** |
| 32 | 5.26, 8.38 s | chocó a los 3.6 s |
| 34 | 5.27, 8.37 s | chocó a los 3.6 s |
| 35 | 5.29, 8.32 s | 4.82, llegó al final |
| 37 | 5.30, 8.30 s | chocó a los 3.6 s |
| 38 | 5.32, 8.28 s | chocó a los 6.5 s |
| 40 | 5.33, 8.27 s | chocó a los 6.7 s |

Semillas 1 y 2:

| Semilla | Campeones | Chocan en la Costanera | El último |
|---|---|---|---|
| 1 | 21 (gen. 1 a 40) | 1: el de la gen. 4 (a los 13.8 s) | gen. 40: 5.25 vueltas, 8.38 s; Costanera 4.84 |
| 2 | 16 (gen. 1 a 38) | ninguno | gen. 38: 5.13 vueltas, 8.60 s; Costanera 4.81 |

Dónde chocan: los de 3.6 s, a la salida de la primera horquilla (arriba a la derecha); los de
6.5 s, a la salida de la horquilla de abajo a la derecha. Siempre saliendo de una curva a la
derecha, que en el Parque casi no hay. Desde la etapa 6 es un programa: `python proyectos/p01_autos/overfit.py` (40
generaciones, semilla 0) repite esta tabla y la grafica.

## Lectura
- **Con el auto de 320, aprendieron a manejar:** los 6 campeones del Parque (generación 20) dan casi 5 vueltas
  en la Costanera, que nunca vieron y va al revés. Pero ojo: a esa velocidad van siempre a
  fondo, en las dos pistas. Nunca frenan ni sueltan: alcanza con doblar bien.
- **Con el auto de 450, cada uno se aprende la suya:** 8 de 10 campeones del Parque chocan en la
  Costanera en el mismo lugar, la horquilla al final de la recta de arriba, en la segunda vuelta
  (la primera la toman más lentos, porque largaron parados). Y los 6 campeones de la Costanera
  chocan en el Parque. Cuando la pista pide administrar la velocidad, el cerebro aprende la
  velocidad justa para *su* pista, y en otra no le sirve.
- **El freno no ganó nada.** Los campeones con `tanh` dan las mismas vueltas y las mismas
  vueltas rápidas que los `sigmoid`, en todas las pruebas. Casi no lo usan (frenan entre 0% y 8%
  del tiempo): en estas pistas alcanza con elegir bien la trazada y aflojar un poco.
- **Y la población con freno aprende más lento:** a 450, la mitad da la vuelta en la generación
  12 a 18 con `tanh`, contra 7 a 11 con `sigmoid`. Un pedal que puede frenar también se puede
  pisar mal: una mutación que lo deja frenando arruina al hijo.
- **El cerebro aprende un auto, no solo una pista:** con apenas 40 px/s más de velocidad
  máxima, el campeón choca en su propia pista a los 7 segundos.
- **Mejor en su pista no es mejor piloto (sección 4).** En la semilla 0, desde la generación
  29 casi todos los campeones nuevos son más rápidos en el Parque (vuelta de 8.40 a 8.27 s) y
  chocan en la Costanera, siempre saliendo de una curva a la derecha (que en el Parque casi no
  hay). Para ganar unas centésimas aprendieron algo que solo sirve en el Parque; qué es
  exactamente, los números no lo dicen. Es **sobreajuste**: memorizar el examen en vez de
  aprender la materia. No pasa siempre: en las semillas 1 y 2, los campeones de la
  generación 40 siguen pasando. Pero cuando pasa, la evolución no se entera, porque solo mira
  el Parque. La forma de evitarlo es examinar en una pista que no se usa para entrenar (o
  entrenar en varias).
- Con 3 a 5 semillas por grupo, las diferencias de menos de media vuelta en el promedio de la
  población pueden ser suerte. Lo de arriba se repite en todas las semillas, salvo el
  sobreajuste, que apareció en una de tres.
