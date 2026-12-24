# Guía en castellano

El README está en inglés (es la cara del proyecto para empleadores). Esta guía tiene lo mismo
que hace falta para usarlo, en castellano: cómo correrlo, las teclas, los archivos y las perillas.

## Correrlo
Con Python 3.13, parado en la carpeta del proyecto:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; en Mac o Linux: source .venv/bin/activate
pip install -r requirements.txt
```

```bash
python train.py                  # la evolución, en vivo
python train.py --headless       # 30 generaciones sin ventana: tabla y gráfico en runs/p01/
python train.py --set mutation_rate=0.3   # tocar perillas
python champion.py               # el campeón en la pista que no vio (si no entrenaste uno, el que viene en champions/)
python champion.py --headless    # su examen en todas las pistas, sin ventana
python champion.py --track parque    # en la pista donde aprendió
python overfit.py                # el sobreajuste: cada campeón nuevo, examinado en la pista nueva
python watch.py                  # tandas de 200 cerebros al azar
python drive.py                  # manejás vos
python drive.py --autopilot      # maneja el piloto automático de reglas
python -m pytest -q              # tests
python web/build.py --serve      # la demo web, en http://127.0.0.1:8000
```

La demo web es `train.py` en el navegador: está publicada en https://lucas-arce6.github.io/neuroevolution-cars/
La página que la rodea (`web/page/`) está en inglés y tiene un botón para verla en castellano; con los 200
larga un auto ya entrenado, en amarillo, que no compite. `web/build.py` la arma con pygbag (Python compilado a WebAssembly) y, en el repo público, GitHub
la arma y la publica sola en cada push (`.github/workflows/demo.yml`). En el navegador hay un
solo núcleo, así que el turbo va más lento que en la compu: cerca de la generación 10, unos 22 s
por generación (en vivo, 46).

Teclas de `train.py`: Espacio pausa; T prende o apaga el turbo (las generaciones corren
enteras en varios núcleos, sin dibujarse); V muestra u oculta los rayos del primero; C, los
checkpoints; Esc sale. Cada vez que aparece un campeón nuevo (el mejor cerebro hasta ahora),
`train.py` lo guarda solo en `checkpoints/p01/campeon.npz` (con `--save` se elige otro archivo).

Teclas de `champion.py`: P lo prueba en otra pista; R lo larga de nuevo; Espacio pausa; V y C,
rayos y checkpoints; Esc sale. Sobre el asfalto queda su trazada: azul con el acelerador,
naranja frenando (solo puede frenar si aprendió con `--set pedal_activation=tanh`).

Teclas de `watch.py`: R larga otra tanda con cerebros nuevos; Espacio pausa; V muestra u oculta
los rayos del primero; C, los checkpoints; Esc sale.

Teclas de `drive.py`: flechas o WASD para acelerar, frenar y girar; R vuelve a la largada; C
muestra u oculta los checkpoints; V, los rayos; P prende o apaga el piloto automático; Esc sale.

## Cómo está armado
| Archivo | Qué hace |
|---|---|
| `autos/config.py` | Todas las perillas en un solo lugar (`Config`). |
| `autos/tracks.py` | Los circuitos: Parque (donde aprenden) y Costanera (la pista nueva, al revés: curvas a la derecha). |
| `autos/track.py` | La pista: línea central suavizada, paredes, checkpoints, "¿está en el asfalto?" y progreso. |
| `autos/car.py` | La física de N autos a la vez (velocidad, rumbo, choques, progreso). |
| `autos/autopilot.py` | Un piloto de reglas escritas a mano: prueba que la pista se puede completar. |
| `autos/sensors.py` | Los sensores: 5 rayos que miden la distancia a la pared, de 0 (pegado) a 1 (libre). |
| `autos/brain.py` | El cerebro: una red neuronal chica por auto (6 entradas, 8 neuronas, volante y pedal), calculada para todos a la vez. |
| `autos/race.py` | Una tanda: los autos se mueven, miran y piensan; el comisario saca a los que no avanzan; el cronómetro anota la mejor vuelta de cada uno. |
| `autos/evolution.py` | La evolución: puntaje, élite, torneo, cruce y mutación; generación tras generación, y tandas sin dibujar en varios núcleos. |
| `autos/report.py` | Tablas (CSV) y gráficos (PNG): la evolución y el sobreajuste, en castellano o inglés. |
| `autos/storage.py` | Guarda y carga el campeón: su cerebro y las perillas con las que aprendió, en un `.npz`. |
| `autos/lang.py` | Los textos de la pantalla en inglés (`python train.py --lang en`). |
| `autos/theme.py`, `autos/render.py` | El dibujo: colores, tipografía, pista, autos, rayos y hoja de tiempos. |
| `autos/render_race.py` | El dibujo de la tanda: 200 autos y la red del que va primero, en vivo. |
| `autos/render_evolution.py` | El panel de la evolución: la generación en curso, el gráfico de todas y la red del primero. |
| `autos/render_exam.py` | El dibujo del examen: la trazada sobre el asfalto y la hoja de tiempos del campeón. |
| `drive.py` | El programa de las etapas 1 y 2: manejar y ver los sensores. |
| `watch.py` | El programa de la etapa 3: tandas de cerebros al azar, una atrás de otra. |
| `train.py` | El programa de la etapa 4: la evolución en vivo (con turbo) o sin ventana; guarda el campeón. |
| `champion.py` | El programa de la etapa 5: el examen del campeón, solo en cualquier pista. |
| `overfit.py` | Etapa 6: el sobreajuste medido. Examina a cada campeón nuevo en la pista que no vio. |
| `record.py` | Etapa 6: graba los GIF del README con el mismo dibujo de los programas (necesita ffmpeg). |
| `web/` | Etapa 6: la demo web (`main.py`), la página que la rodea (`page/`) y cómo se arma con pygbag (`build.py`). |
| `champions/` | Dos campeones guardados: el de la generación 29 (el sobreajustado) y el de la 17. |
| `docs/` | El diseño, el plan y el tour de cada etapa, los experimentos (`experiments/`) y las imágenes (`media/`). |

La lógica nunca importa Pygame (hay un test que lo controla): así se puede entrenar sin
ventana, repartiendo los autos entre varios núcleos del procesador.

## Perillas más útiles (`autos/config.py`)
| Perilla | Qué cambia |
|---|---|
| `max_speed` | Velocidad tope. Más alta: las curvas cerradas piden frenar antes. |
| `max_turn_rate` | Cuánto dobla con el volante a fondo. Más baja: el auto "no dobla" y se sale. |
| `drag` | Rozamiento. Más alto: suelta el acelerador y frena enseguida. |
| `track_width` | Ancho del asfalto. Más angosto: más difícil. Muy ancho: las curvas cerradas no entran y el programa avisa. |
| `checkpoint_every` | Cada cuánto hay un checkpoint (lo que va a premiar la evolución). |
| `n_rays` | Cuántos rayos tiene el auto (5). Más rayos: ve más detalle, pero el cerebro tiene más entradas. |
| `ray_spread` | Qué tan abierto es el abanico, en grados (180: de costado a costado). |
| `ray_length` | Hasta dónde ve cada rayo (200 px). Corto: se entera tarde de las curvas. |
| `n_cars` | Cuántos autos corren en cada tanda (200). Más autos: más chances de que alguno tenga suerte. |
| `hidden_neurons` | Cuántas neuronas tiene la capa del medio del cerebro (8). |
| `weight_scale` | Qué tan fuertes nacen los pesos al azar (1). Chico: todos manejan tibio y parecido; grande: todo a fondo. |
| `pedal_activation` | `sigmoid` (de fábrica): el cerebro acelera o suelta. `tanh`: también puede frenar. |
| `track_name` | En qué pista aprende (`parque`, de fábrica) o `costanera`. |
| `stall_seconds` | Cuánto aguanta el comisario a un auto sin checkpoint nuevo antes de sacarlo (5 s). |
| `race_seconds` | Cuánto dura una tanda como mucho (45 s). |
| `elite` | Cuántos de los mejores pasan intactos a la generación siguiente (10). Con 0, lo mejor se puede perder. |
| `tournament_size` | Cuántos autos se sortean en cada torneo para ser padre (3). Más grande: solo los mejores tienen hijos. |
| `mutation_rate` | Qué parte de los números de cada hijo muta (0.1 = 1 de cada 10). |
| `mutation_strength` | Cuánto cambia cada número que muta (0.3). |
| `generations` | Cuántas generaciones entrena `train.py --headless` (30). |
| `workers` | En cuántos núcleos corren las tandas sin dibujar (6). Con 1, todo en uno solo. |
