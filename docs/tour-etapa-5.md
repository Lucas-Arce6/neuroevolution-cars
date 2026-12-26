# Tour de la etapa 5: el campeón, la pista nueva y el pedal

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![El campeón de la generación 29 en la Costanera, una pista que nunca vio: su trazada en azul y, con un anillo rojo, donde chocó a los 6.5 segundos](etapa5.png)

## La idea en una línea
Un **examen de manejo en otra ciudad**. La evolución cría un campeón en el Parque; lo
guardamos en un archivo y lo largamos solo en la Costanera, una pista que nunca vio y que va al
revés. Si da vueltas igual, aprendió a manejar; si choca, se había memorizado su pista.

## 1. La libreta del campeón (`autos/storage.py`)
- **Qué hace:** guarda el mejor cerebro en un archivo (`checkpoints/p01/campeon.npz`) y lo vuelve
  a cargar. Como la libreta de un piloto: además de sus 74 números, anota con qué auto y qué
  sensores aprendió (todas las perillas de `Config`), en qué generación ganó y cuántas vueltas
  hizo.
- **Por qué las perillas van con él:** el cerebro aprendió a manejar *ese* auto. Si lo cargás
  con otra velocidad máxima, maneja un auto que no conoce. Por eso, al cargarlo, se usan las
  suyas (y con `--set` podés cambiarle alguna a propósito, para probar).
- **Recibe → devuelve:** un campeón → un archivo; un archivo → el mismo campeón, que maneja
  exactamente igual (hay un test).
- **Lo que no se puede cambiar:** `n_rays` y `hidden_neurons`. El cerebro tiene esa forma (6
  entradas, 8 asesores): no le entra otra cantidad de ojos ni de asesores. Si lo intentás,
  avisa.
- **Síntoma si anda mal:** "no hay ningún campeón en checkpoints/p01/campeon.npz": todavía no
  entrenaste ninguno (`train.py --headless`).

## 2. El récord del club (`Evolution.champion`, en `autos/evolution.py`)
- **Qué hace:** al terminar cada generación, si el mejor de la tanda superó al campeón, pasa a
  ser el campeón. Se guarda una **copia aparte**: la evolución sigue mutando a la población y
  al campeón no lo toca nadie.
- **Solo si lo supera:** con élite, el campeón repite exactamente su puntaje en cada
  generación. Como no lo supera, queda anotada la generación en que lo hizo por primera vez.
- **Sin élite** (`elite=0`) la población puede perder al mejor, pero el récord del club queda
  igual (hay un test).

## 3. Guardado automático (`Train.close_generation`, en `train.py`)
- **Qué hace:** cada vez que aparece un campeón nuevo, lo guarda en el momento, con o sin
  ventana. Si cerrás la ventana a mitad de camino, el mejor hasta ahí ya quedó guardado. Entre
  generaciones, el panel avisa: "Nuevo campeón: quedó guardado."
- **Perilla:** `--save` elige el archivo (por ejemplo, uno para cada experimento).
- **Ojo:** cada entrenamiento pisa el archivo de antes. Para no perder un buen campeón, entrená
  los experimentos con otro `--save`.

## 4. La pista nueva (`autos/tracks.py`, `"costanera"`)
- **Qué es:** la Costanera. Va en **sentido horario**, al revés que el Parque: casi todas las
  curvas son a la derecha (en el Parque, casi todas a la izquierda). Tiene una recta larga
  arriba que termina en una horquilla, una "C" hacia la izquierda y una chicana.
- **Para qué:** es el examen con preguntas que no estaban en la guía. Ningún auto la vio
  mientras aprendía.
- **Perilla:** `track_name=costanera` hace que la evolución aprenda ahí.

## 5. El examen (`champion.py`: `run_exam` y `Exam`)
- **Qué hace:** larga al campeón **solo** en una pista y corre una tanda de 45 segundos, como
  en la evolución. No aprende nada en el camino: es el mismo cerebro de siempre.
- **Recibe → devuelve:** un campeón y una pista → vueltas, mejor vuelta y cómo terminó (llegó
  al final, chocó a los X segundos o lo sacó el comisario).
- **Dos formas:** con ventana, para mirarlo (P cambia de pista, R lo larga de nuevo); sin
  ventana (`--headless`), una línea por pista. Dan exactamente lo mismo (hay un test).
- **Prueba de que funciona:** en la pista donde aprendió repite su puntaje exacto, al
  centésimo. Si no lo repitiera, algo cambió entre guardar y cargar.

## 6. La trazada (`Trail` en `champion.py`, `ExamRenderer.paint_trail` en `autos/render_exam.py`)
- **Qué hace:** pinta sobre el asfalto el camino que hizo, como la huella de un auto en la
  nieve o la telemetría de la Fórmula 1. **Azul** donde iba con el acelerador (o soltándolo) y
  **naranja** donde iba frenando.
- **Qué se lee:** si corta por adentro de las curvas, dónde frena antes de una curva, y si da
  todas las vueltas por el mismo lugar (las líneas se pisan) o cada vuelta distinta.
- **Detalle:** se pinta de a poco, solo el pedacito nuevo de cada cuadro, sobre una copia del
  fondo. Con R se borra.

## 7. El panel del examen (`autos/render_exam.py`)
- **Arriba:** en qué pista está y si es la suya o una nueva; de qué generación es y con qué
  pedal aprendió.
- **Esta tanda:** vueltas, reloj, velocidad y mejor vuelta.
- **Las dos barras:** gris, las vueltas que hacía donde aprendió (la referencia); azul, las que
  lleva acá, creciendo en vivo. Si la azul llega cerca de la gris, aprobó.
- **Abajo:** su cerebro en vivo, como en las etapas 3 y 4.

## 8. El pedal: sigmoide o tanh (`pedal_activation`, en `autos/brain.py`)
- **Sigmoide** (de fábrica): el pedal va de 0 a 1. El cerebro acelera o levanta el pie, pero
  **no tiene pedal de freno**: para bajar la velocidad, solo puede soltar y esperar que el
  rozamiento lo frene.
- **Tanh:** el pedal va de -1 a 1. Lo negativo es freno, y a fondo frena el doble de fuerte de
  lo que acelera.
- **Lo que mide el experimento:** ver "Tanh contra sigmoide", abajo.

## Lo que se ve al correrlo
El campeón oficial salió de `train.py --headless` (de fábrica: semilla 0, 30 generaciones, 3
min 30 s en 6 núcleos; la tabla en `runs/p01/campeon_oficial.log`):

| Generación | Mejor | Promedio | Dieron la vuelta |
|---|---|---|---|
| 1 | 0.76 | 0.04 | 0 de 200 |
| 2 | 4.86 | 0.12 | 4 de 200 |
| 10 | 5.12 | 3.06 | 122 de 200 |
| 30 | 5.25 | 3.76 | 142 de 200 |

El campeón es el de la **generación 29**: 5.25 vueltas en 45 segundos, vuelta más rápida de
8.4 s. El examen (`champion.py --headless`):

| Pista | Vueltas | Cómo terminó |
|---|---|---|
| Parque (donde aprendió) | 5.25 | llegó al final: repite su puntaje exacto |
| Costanera (nueva) | 0.62 | **chocó a los 6.5 s** |

En la ventana (la imagen de arriba): toma bien la recta, la primera horquilla, la "C" y la
chicana, y a la salida de la horquilla de abajo a la derecha se abre y toca la pared de afuera.
Con **P** lo ves en el Parque, donde da sus 5 vueltas tranquilo:

![El mismo campeón en el Parque, su pista: a los 20 segundos lleva 2.3 vueltas, todas por el mismo lugar](etapa5-parque.png)

### El campeón que se memorizó la pista
¿Por qué choca, si los campeones de las primeras pruebas pasaban? Se repitió el entrenamiento
40 generaciones y se examinó en la Costanera a cada campeón nuevo, apenas apareció (3
semillas; detalle en `docs/experiments/p01_pedal.md`, sección 4):

| Semilla | Campeones de la generación 5 a la 28 | Campeones de la generación 29 a la 40 |
|---|---|---|
| 0 (la oficial) | 8: todos pasan la Costanera | 7: **6 chocan**, 1 pasa |
| 1 | 12: todos pasan | 6: todos pasan |
| 2 | 11: todos pasan | 3: todos pasan |

(Los de las generaciones 1 a 4 todavía manejan a medias: alguno también choca.)

Cómo leerlo:
- **En la semilla 0, desde la generación 29 se memorizó el Parque.** Cada campeón nuevo es unas
  centésimas más rápido en su pista (vuelta de 8.40 a 8.27 s) y casi todos chocan en la
  Costanera, siempre saliendo de una curva a la derecha, que en el Parque casi no hay. Para
  ganar esas centésimas aprendió algo que solo sirve ahí.
- **Es como el alumno que memoriza el examen del año pasado.** Saca más nota en ese examen y
  le va peor en uno nuevo. En IA se llama **sobreajuste** (*overfitting*).
- **No pasa siempre:** en las semillas 1 y 2, los campeones de la generación 40 siguen pasando.
  Depende de la suerte: de qué mutaciones fueron saliendo.
- **La evolución no se entera**, porque solo mira el Parque. Por eso existe el examen en una
  pista aparte: es la única forma de verlo. En el Proyecto 2 va a aparecer de nuevo, con
  nombre propio: los datos de *validación*.

## Perillas para tocar
En VS Code, **Autos: el campeón con perillas (--brain, --track, --set)** pregunta los
argumentos. Todos medidos, con el examen de 45 segundos:

1. **Un auto más rápido:** `--set max_speed=360`. La terminal avisa "Ojo: aprendió con
   max_speed=320.0; en este examen, 360.0". Choca **en su propia pista** a los 6.0 s (y en la
   Costanera, a los 3.3 s). Con solo 40 px/s más, llega a las curvas antes de lo que aprendió a
   doblar: el cerebro aprendió un auto, no solo una pista.
2. **Entrenar menos (parar a tiempo):** primero, en **Autos: evolución con perillas (--set)**,
   `--headless --set generations=20 --save checkpoints/p01/campeon-20.npz` (1 min 50 s). Es la
   misma semilla, así que las 20 generaciones son las mismas de la oficial: el campeón sale de la
   generación 17. Después, acá, `--brain checkpoints/p01/campeon-20.npz`. En el Parque es apenas
   más lento (5.15 vueltas, contra 5.25), y en la Costanera **da 4.81 vueltas y llega al final**.
   Con menos entrenamiento, mejor piloto en una pista que no conoce.
3. **Un campeón con freno y auto rápido:** `--brain checkpoints/p01/exp_pedal/tanh_v450_s1.npz`
   (tanh, 450 px/s, generación 20). Mirá la trazada: aparecen **manchas naranjas** donde frena.
   En el Parque da 5.69 vueltas; en la Costanera toma la horquilla de arriba en la primera
   vuelta, pero en la segunda llega lanzado y **choca a los 11.7 s**.

Para comparar todos de un vistazo, sin ventana: **Autos: el campeón, examen sin ventana**, o con
perillas, `--headless --brain ...`.

## Tanh contra sigmoide: lo que midió el experimento
Detalle completo, semilla por semilla, en `docs/experiments/p01_pedal.md`. 22 entrenamientos de 20
generaciones (unos 50 minutos en total), con dos autos: el de fábrica (320 px/s) y uno más
rápido (450 px/s), al que las curvas ya le piden bajar la velocidad.

| Aprende en | Auto | Pedal | Pasan la pista que no vieron | La mitad da la vuelta en la gen. |
|---|---|---|---|---|
| Parque | 320 | sin freno | 3 de 3 (Costanera) | 7 a 10 |
| Parque | 320 | con freno | 3 de 3 (Costanera) | 10 a 15 |
| Parque | 450 | sin freno | 1 de 5 (Costanera) | 8 a 11 |
| Parque | 450 | con freno | 1 de 5 (Costanera) | 12 a 15 (una semilla, nunca) |
| Costanera | 450 | sin freno | 0 de 3 (Parque) | 7 a 11 |
| Costanera | 450 | con freno | 0 de 3 (Parque) | 13 a 18 |

Cómo leerlo:
- **Con el auto de fábrica, aprendieron a manejar.** Los 6 campeones del Parque (de 20
  generaciones) dan casi 5 vueltas en la Costanera, que va al revés. Lo que aprendieron ("doblá hacia donde hay más
  lugar") sirve en cualquier pista. Pero a esa velocidad van siempre a fondo: el examen es fácil.
- **Con el auto rápido, cada uno se aprende la suya.** 8 de 10 campeones del Parque chocan en la
  Costanera en el mismo lugar: la horquilla al final de la recta de arriba, en la **segunda**
  vuelta. En la primera llegan a 310 px/s (largaron parados) y la toman; en la segunda llegan
  lanzados, a 360, y no doblan a tiempo. En el Parque nunca hubo una recta así antes de una
  horquilla, así que nadie aprendió a llegar despacio. Y al revés: los 6 campeones de la
  Costanera chocan en el Parque.
- **El freno no ganó nada.** Con freno o sin freno, los campeones dan las mismas vueltas y hacen
  las mismas vueltas rápidas. Casi no lo usan (frenan entre 0% y 8% del tiempo): en estas
  pistas alcanza con elegir bien la trazada y aflojar un poco el acelerador.
- **Y con freno la población aprende más lento.** Un pedal que puede frenar también se puede
  pisar mal: en la generación 1, la mitad de los cerebros al azar frena en la largada, y más
  adelante una mutación que deja a un hijo frenando lo arruina. Es un costo sin premio.
- **La lección:** la evolución aprende lo que la pista le pide, y nada más. Si querés autos que
  frenen, necesitás pistas donde frenar sea la única forma de ganar (y entrenar en varias a la
  vez, para que no se aprendan una sola).
