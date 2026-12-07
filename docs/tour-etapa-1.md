# Tour de la etapa 1: la pista y el auto

Una ficha por pieza. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la controla y
qué síntoma da si anda mal.

## 1. La pista (`autos/track.py`, `Track.from_points`)
- **Qué hace:** como marcar una ruta en un mapa con 23 alfileres y pasar un hilo suave por
  todos. Ese hilo es la línea central; el asfalto es todo lo que queda a medio ancho del hilo,
  para cada lado. Sobre el hilo se marcan mojones cada 8 px (las "muestras") y cada 12 mojones
  un checkpoint.
- **Recibe → devuelve:** 23 puntos de control (`tracks.py`) → una línea de 360 muestras, las
  dos paredes y 30 checkpoints.
- **Perillas:** `track_width`, `sample_spacing`, `checkpoint_every`. La forma, en `tracks.py`.
- **Síntoma si anda mal:** en una curva muy cerrada para lo ancha que es la pista, la pared de
  adentro se pliega y se cruza sola; y si dos tramos pasan muy cerca, el asfalto de uno toca
  el del otro. En los dos casos el programa no arranca y dice qué perilla bajar (probá
  `--set track_width=110`).

## 2. ¿Está en el asfalto? (`Track.on_track` y `distance_to_center`)
- **Qué hace:** el perro con correa. Cada esquina del auto está atada a la línea central con
  una correa que mide medio ancho de pista. Si alguna esquina la estira de más, chocó. La
  correa solo se engancha en el tramo de pista donde está el auto (unos 15 mojones para cada
  lado): así no puede cortar camino aunque otra parte del circuito pase cerca, y con 200
  autos la cuenta es 7 veces más rápida que mirar la pista entera.
- **Recibe → devuelve:** puntos (las 4 esquinas de cada auto) → sí o no para cada uno.
- **Perillas:** `track_width`, y el tamaño del auto: `car_length`, `car_width`.
- **Síntoma si anda mal:** autos que mueren "sin tocar la pared" en el dibujo: las medidas del
  auto o de la pista no coinciden con lo que se ve.

## 3. La física del auto (`autos/car.py`, `Cars.step`)
- **Qué hace:** un autito a fricción. El pedal empuja, el rozamiento siempre frena un poco y el
  volante solo dobla si hay velocidad: quieto no puede girar en el lugar. Todos los autos
  viven en una planilla (una fila por auto) que se actualiza entera de una vez: con 1 auto o
  con 200, el mismo código.
- **Recibe → devuelve:** volante y pedal de cada auto, de -1 a 1 → no devuelve nada: actualiza
  la planilla (posición, rumbo, velocidad, vivo y progreso).
- **Perillas:** `max_speed`, `acceleration`, `brake`, `drag`, `max_turn_rate`, `turn_speed_ref`.
- **Síntoma si anda mal:** "se sale en todas las curvas aunque frene" → `max_turn_rate` bajo.
  "Gira como un trompo apenas arranca" → `turn_speed_ref` muy bajo.
- **Detalle:** el reloj avanza siempre de a 1/60 de segundo, con o sin ventana. Por eso en la
  etapa 4 entrenar sin ventana (rápido) va a dar exactamente lo mismo que mirarlo.

## 4. El progreso y los checkpoints (`Track.advance`, `Cars.best_progress`)
- **Qué hace:** los mojones de la ruta. Cada auto recuerda en qué mojón está y, en cada tic,
  busca solo entre los mojones cercanos (6 para adelante y 6 para atrás con las perillas de fábrica). Así nunca "salta" a otro tramo
  de pista que pase cerca. Lo más lejos que llegó (`best_progress`) no baja aunque retroceda.
- **Recibe → devuelve:** posición nueva y progreso anterior de cada auto → progreso nuevo.
- **Perilla:** `checkpoint_every`.
- **Síntoma si anda mal:** en la etapa 4 este número va a ser el puntaje de cada auto. Si un
  auto sumara progreso sin avanzar de verdad (dando vueltas en el lugar), la evolución
  premiaría esa trampa. Por eso cuenta lo más lejos que llegó, en orden.

## 5. El piloto automático (`autos/autopilot.py`)
- **Qué hace:** un instructor con reglas fijas: "mirá un poco más adelante sobre la línea del
  medio y apuntá ahí; si viene una curva cerrada, frená antes". No aprende nada.
- **Para qué sirve:** prueba que la pista se puede completar con esta física (hay un test que
  le hace dar dos vueltas) y es la vara para comparar al cerebro de la etapa 3.
- **Ojo:** hace trampa. Sabe dónde está la línea central y cuánto doblan las curvas que vienen.
  El cerebro solo va a tener 5 rayos y la velocidad.
- **Perillas:** `look_ahead`, `CORNER_MARGIN` (arriba de `autopilot.py`).
- **Síntoma si anda mal:** si choca, la pista o la física quedaron imposibles de manejar.

## 6. El dibujo (`autos/render.py`, `autos/theme.py`)
- **Qué hace:** el fondo (pasto, asfalto, pianitos, largada) se pinta una sola vez, como una
  foto. En cada cuadro solo se pegan encima los autos y el panel. Los autos ya vienen girados
  cada 2 grados, listos para pegar.
- **Recibe → devuelve:** el estado de los autos y los datos del panel → la imagen en pantalla.
- **Perillas:** los colores en `theme.py`; las medidas del dibujo, arriba de `render.py`.
  Ninguna cambia cómo maneja nadie.
- **Síntoma si anda mal:** si se pone lento con muchos autos, el problema suele estar acá, no en
  la física.

## Perillas para tocar (con el piloto automático, una vuelta)
| Comando | Qué pasa | Por qué |
|---|---|---|
| base | 16.2 s, tope 230 km/h | la primera vuelta sale parado; las siguientes, lanzadas, dan 15.4 s, siempre igual: reglas fijas y reloj fijo |
| `--set max_turn_rate=2` | 24.4 s | dobla menos, así que frena mucho más antes de cada curva |
| `--set drag=2` | 22.6 s, tope 94 km/h | el rozamiento le gana al motor antes de llegar al máximo |
| `--set max_speed=450` | 16.2 s, igual que antes | las rectas son cortas: nunca llega a la velocidad tope |
