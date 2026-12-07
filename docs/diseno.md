# Proyecto 1: autos que aprenden a manejar (diseño)

Aprobado por Lucas el 6/12/2026. Plan de cada etapa: `docs/plan-etapa-N.md`.

## Para qué
200 autos vistos desde arriba, cada uno con una red neuronal chica como cerebro, que aprenden a
dar vueltas a un circuito generación tras generación, con un algoritmo genético. Dos objetivos:
1. Que Lucas entienda cada pieza a nivel "buen mecánico" (qué hace, qué perilla mover, qué
   síntoma da si anda mal), sin matemática obligatoria.
2. Que quede como ejemplo real para empleadores: repo público propio, README en inglés, GIF de la
   generación 1 contra la 50 y, si se puede, demo web.

**No es:** un juego de carreras, física realista ni NEAT (NEAT queda como extra opcional).
**Sería un fracaso aunque ande:** que se vea como "IA genérica" (fondo negro, neón, HUD de
plantilla), que el fitness se gane girando en círculos, o que Lucas no sepa qué tocar si algo falla.

## Restricciones
- NumPy puro para el cerebro y la evolución (se tiene que ver por dentro). Pygame solo para dibujar.
- Sin dependencias nuevas: numpy, pygame, matplotlib y pytest ya están.
- La carpeta `proyectos/p01_autos/` es autocontenida: se copia tal cual a su repo público. Por eso
  la neurona y las activaciones de `modulos/m01_red_numpy` se copian adentro (versión para 200
  autos) en vez de importarse.
- La lógica (pista, física, sensores, cerebro, evolución) nunca importa Pygame: tiene que poder
  entrenar sin ventana.
- Paso de tiempo fijo (1/60 s): entrenar sin ventana da exactamente lo mismo que con ventana.
- Todas las perillas en un dataclass `Config`. Semillas fijas con `np.random.default_rng`.

## Enfoques considerados
| Enfoque | A favor | En contra |
|---|---|---|
| **Pista como geometría: línea central + ancho** (elegido) | Choques, rayos y progreso exactos y testeables; rápido para 200 autos con NumPy; una pista nueva es otra lista de puntos | Hay que diseñar las pistas con puntos |
| Pista como imagen (pintada, se chequea el color del píxel) | Fácil de dibujar en Paint; típico de tutoriales | Lenta con 200 autos × 5 rayos; difícil de testear; el progreso por checkpoints hay que marcarlo a mano |
| NEAT con neat-python | La red también evoluciona su forma | Caja negra: no se ve el cerebro por dentro, que es el objetivo |

## Cómo funciona (decidido)
- **Pista** (`autos/track.py`): una línea central cerrada, definida por pocos puntos de control y
  suavizada en muchas muestras cada `sample_spacing` píxeles. El asfalto es todo lo que queda a
  menos de medio ancho de esa línea; las paredes se dibujan a medio ancho a cada lado. Cada
  `checkpoint_every` muestras hay un checkpoint (una línea que cruza la pista).
- **Auto** (`autos/car.py`): física arcade para N autos a la vez (arrays). Recibe volante (-1 a 1)
  y pedal (-1 a 1: positivo acelera, negativo frena, sin marcha atrás). Hay rozamiento y el giro
  depende de la velocidad: un auto quieto no puede girar en el lugar.
- **Choque:** el auto es un rectángulo; choca si alguna de sus 4 esquinas queda a más de medio
  ancho de la línea central. Al chocar queda muerto (quieto) hasta la próxima generación.
- **Progreso:** cada auto recuerda en qué muestra de la línea central está y la actualiza
  buscando solo cerca (así nunca salta a otra parte de la pista). Avanzar suma; retroceder resta.
  El fitness sale de los checkpoints pasados en orden, por eso girar en círculos no suma.
- **Sensores** (etapa 2, `autos/sensors.py`): 5 rayos (-90°, -45°, 0°, 45°, 90°) que miden la
  distancia a la pared, normalizada de 0 (pared encima) a 1 (libre), como en `m01`.
- **Cerebro** (etapa 3, `autos/brain.py`): entradas = 5 rayos + velocidad; 8 neuronas ocultas
  (tanh); salidas = volante (tanh) y pedal (sigmoide, 0 a 1: el cerebro acelera o suelta, no frena).
  Los pesos de toda la población viven en arrays con una fila por auto, y el forward se calcula
  para los 200 de una vez.
- **Evolución** (etapa 4, `autos/evolution.py`): los mejores pasan intactos (élite), los padres se
  eligen por torneo, los hijos nacen por cruce y mutación. Pesos copiados con `.copy()`.
- **Generación:** termina cuando mueren todos o se acaba el tiempo. Un auto que pasa
  `stall_seconds` sin llegar a un checkpoint nuevo muere (anti-trampa).
- **Entrenar sin ventana** (etapa 4, `train.py --headless`), guardar el mejor cerebro en
  `checkpoints/` y el historial en `runs/` (etapa 5).

## Estructura
```
proyectos/p01_autos/
  autos/          lógica (sin Pygame) + render.py y theme.py (dibujo)
  tests/          test_p01_<tema>.py
  docs/           este diseño y los planes por etapa
  drive.py        etapa 1: manejar con el teclado
  train.py        etapa 4: entrenar (con o sin ventana)
  conftest.py     deja que los tests importen el paquete autos
```
Nombres de archivos y código en inglés (portfolio); comentarios y docstrings en español.

## Dirección visual (para que no parezca IA genérica)
**Idea:** un circuito de día visto desde un dron, y al costado la hoja de tiempos del ingeniero
de pista. Lo típico de estos videos es fondo negro con autos de neón y HUD monoespaciado encima
de todo; este va por otro lado.

| Token | Hex | Uso |
|---|---|---|
| Pasto | `#5a7a48` / franjas `#61834e` | fondo, con franjas de corte de pasto |
| Asfalto | `#4f5357` | la pista |
| Pintura | `#eef0ec` | líneas de borde y casillas de la largada |
| Pianito | `#c9412f` | pianitos rojo y blanco en las curvas |
| Hoja de tiempos | `#eceff1` | panel lateral |
| Tinta | `#1f2428` / secundaria `#5d666d` | texto del panel |
| Mejor auto | `#257de0` | auto líder, su línea en el gráfico y el checkpoint que sigue |
| Promedio | `#8a9399` | serie secundaria del gráfico |

- **Tipografía:** Barlow Medium (de la familia de los carteles de ruta, licencia libre OFL),
  incluida en `autos/fonts/` para que se vea igual en cualquier compu. Reemplazó a Bahnschrift,
  que solo viene con Windows; `theme.Font` le da el mismo renglón. Jerarquía por tamaño, no
  por colores.
- **Layout:** pista a la izquierda, panel de 340 px a la derecha, texto alineado a la izquierda.
- **Lo llamativo es la pista** (pianitos, largada a cuadros, franjas de pasto). El panel es
  sobrio: sin mayúsculas sostenidas, sin separadores con puntos, sin numeritos decorativos.
- **Gráfico** (etapa 4): mejor y promedio por generación, líneas de 2 px, grilla de 1 px suave,
  leyenda y etiqueta al final de cada línea. Paleta validada con el script de dataviz.
- **Red en vivo** (etapa 4): pesos positivos en azul y negativos en naranja, grosor según fuerza;
  neuronas rellenas según cuánto se activan.

## Lo que queda para quien construye
- Las coordenadas exactas de los circuitos (que no se crucen y que dos tramos de pista no queden
  a menos de un ancho de distancia).
- Los valores iniciales de las perillas, ajustados a ojo hasta que manejar con el teclado se
  sienta bien.

## Notas de la revisión de la etapa 1 (para las etapas que siguen)
- **Etapa 3:** con el pedal en sigmoide (0 a 1) el cerebro no puede frenar, solo soltar; el
  piloto automático sí frena. Decidir con Lucas si el pedal pasa a tanh (-1 a 1).
- **Etapa 4:** usar `best_progress` (muestras en orden) como fitness, o checkpoints más una
  fracción: con checkpoints enteros habría muchos empates en las primeras generaciones.
- **Etapa 4:** el cronómetro de vuelta vive en `drive.py` (que importa Pygame); moverlo a la
  lógica para que `train.py` sin ventana lo pueda usar.
- **Etapa 4:** un auto lento puede girar en círculo sin chocar (radio de unos 28 px): no suma
  progreso, pero muere recién por `stall_seconds`.
- Pendiente menor: `fps` y `dt` son perillas separadas; con `--set fps=30` el juego va en
  cámara lenta.

## Notas de la revisión de la etapa 2 (para las etapas que siguen)
- **Etapa 3:** un auto chocado lee todo 0, igual que "pared encima". No pasar a los muertos por
  el cerebro (enmascararlos), en vez de confiar en esos 0.
- **Etapa 3:** los sensores miran solo las paredes del tramo de cada auto (según `progress`).
  Si se reubica un auto a mano, actualizar también su `progress`.
- Con 200 autos vivos, `read_sensors` tarda unos 5 ms por tic (la física, unos 4 ms).

## Lo que se decidió al construir la etapa 3 (6/12/2026)
- **La red en vivo pasó a la etapa 3** (estaba en la 4): es la etapa del cerebro y es la mejor
  forma de verlo por dentro. Columnas "ve", "opina" y "decide"; pesos y neuronas con el mismo
  código (azul suma, naranja resta, validado con el script de dataviz). La etapa 4 la reusa.
- **Pedal:** quedó como perilla `pedal_activation` (`sigmoid` de fábrica, `tanh` frena). Con
  `tanh`, la mitad de los cerebros al azar frena en la largada y se queda quieta. **Decidido
  (6/12/2026): la etapa 4 entrena con `sigmoid`**, porque no desperdicia la mitad de la
  población en autos quietos. `tanh` queda como experimento de la etapa 5.
- **La tanda** (`autos/race.py`, clase `Race`) es la generación de la etapa 4: corre sin
  ventana con `run()`. Orden de cada tic: moverse, comisario (`stall_seconds`), mirar, pensar.
  Pensar va al final para que rayos, entradas y decisiones del panel sean del mismo instante.
- Un cerebro hecho a mano con 3 números (diagonal derecha menos diagonal izquierda, al volante;
  pedal al 50%) da vueltas sin chocar: hay un test. La pista es fácil para estos sensores:
  en la mitad de las tandas de 200 cerebros al azar, alguno ya da la vuelta de casualidad.

## Notas de la revisión de la etapa 3 (para las etapas que siguen)
- **Etapa 4:** `Race` guarda los cerebros por referencia. Armar cada generación nueva con
  `Brains.select` (copia) y nunca mutar en el lugar los de la tanda en curso.
- **Etapa 4:** con `sigmoid` la evolución no puede aprender a frenar en una curva, solo a
  soltar (el rozamiento le saca casi la mitad de la velocidad por segundo). Si las vueltas
  quedan lentas, probar `tanh`.
- `Race._think` copia los pesos de los vivos en cada tic (`select`). Con 200 autos tarda
  0.16 ms (la física y los rayos, unos 8 ms cada uno): no hace falta optimizarlo.

## Lo que se decidió al construir la etapa 4 (6/12/2026)
- **Puntaje en vueltas**, a partir de `best_progress` (muestras de pista pasadas en orden): más
  fino que los checkpoints enteros, así casi no hay empates. La tanda dura lo mismo para todos,
  así que entre los que no chocan gana el más rápido sin premiar la velocidad aparte.
- **Élite al frente** de la generación nueva (el auto 0 es el campeón). Como la simulación es
  determinista, la élite repite su puntaje: la curva del mejor nunca baja (hay un test).
- **Cruce por asesor entero** (una neurona oculta con sus pesos de entrada, su sesgo y sus pesos
  hacia el volante y el pedal), no por número suelto: no rompe neuronas que funcionaban.
- **Tandas sin dibujar en varios núcleos** (`ParallelRaces`, `multiprocessing.Pool`): cada tic
  con 200 autos vivos tarda unos 10 ms (rayos 5 ms, choques 3.5 ms), así que en un solo núcleo
  una generación de 45 s tardaba unos 30 s. Repartida en 6 núcleos, unos 10 s, y da exactamente
  lo mismo (hay un test). Lo usan `--headless` y la tecla T (turbo).
- **Sin velocidades x2 o x4** en la ventana: el cálculo no da para ir mucho más rápido que el
  tiempo real en un solo núcleo. El turbo reemplaza eso.
- **Panel:** la red del primero quedó en 160 px de alto (eran 228) para que entre el gráfico. El
  gris del promedio (`AVERAGE`) es a propósito poco saturado (serie de contexto): el script de
  dataviz lo marca en "chroma", pero pasa contraste, daltonismo y visión normal contra el azul.
- **La pista resultó fácil para estos sensores:** en la generación 2 el mejor ya da casi 5
  vueltas en 45 s (vuelta de 8.9 s; a velocidad máxima por la línea del medio serían 9.0 s:
  corta camino por adentro de las curvas). Lo que tarda es que aprenda toda la población.

## Lo que se decidió al construir la etapa 5 (6/12/2026)
- **El campeón es una copia aparte** (`Evolution.champion`), no "el auto 0": así también existe
  con `elite=0`. Cambia solo si alguien lo supera, y queda anotada la generación en que lo hizo.
- **Se guarda solo, en cada mejora** (`checkpoints/p01/campeon.npz`, perilla `--save`), con o
  sin ventana. Se descartó una tecla G: no entraba en el panel y es fácil olvidarse.
- **Formato:** `.npz` sin pickle con los 4 arrays y una ficha JSON con todas las perillas, la
  generación, el puntaje y la mejor vuelta. Al cargar se usan las perillas del campeón; con
  `--set` se le puede cambiar el auto (avisa qué cambió), pero no su forma (`n_rays`,
  `hidden_neurons`) ni su pedal.
- **La pista nueva, Costanera:** sentido horario (curvas a la derecha, al revés que el Parque),
  recta larga arriba que termina en horquilla. Curva más cerrada: radio de 54 px.
- **El examen** (`champion.py`): el campeón solo, una tanda de 45 s, en ventana o sin ventana
  (dan lo mismo). Sobre el asfalto, la **trazada**: azul con el acelerador, naranja frenando
  (`TRAIL_GAS` y `TRAIL_BRAKE`, validados con el script de dataviz contra el asfalto).
- **Lo que se midió** (`experimentos/p01_pedal.md`): a 320 px/s los campeones van siempre a
  fondo y pasan la Costanera; a 450 px/s cada uno se aprende su pista y choca en la otra. El
  freno (`tanh`) no ganó nada y la población aprende más lento: el pedal de fábrica sigue
  siendo `sigmoid`. Y apareció **sobreajuste**: en la semilla oficial (0), desde la generación
  29 los campeones son más rápidos en el Parque y chocan en la Costanera (en las semillas 1 y 2,
  no). El campeón oficial (gen. 29) es uno de esos: se dejó así, porque muestra el problema.
- **Para después:** elegir al campeón por cómo le va en una pista que no se usa para entrenar
  (como los datos de validación del Proyecto 2), o entrenar en las dos pistas a la vez.
