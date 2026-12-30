# Neuroevolution cars

**200 cars learn to drive with a tiny neural network and a genetic algorithm, written from scratch in NumPy.**

By **Lucas Arce** · [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [Live demo](https://lucas-arce6.github.io/neuroevolution-cars/) · [Resumen en español](#resumen-en-español)

- **It works:** in generation 1 no car completes a lap; by generation 20, 155 of 200 do.
- **What I found:** a faster champion can be a worse driver. The one from generation 29 wins on its
  own track and crashes after 6.5 seconds on a track it never saw; the one from generation 17 drives
  the whole run. That's overfitting, and nothing in the training curve warned me.

![Generation 1 next to generation 30 of the same training run: on the left, 200 random brains crash within seconds; on the right, the evolved population laps the circuit](docs/media/gen1-vs-gen30.gif)

*Left: generation 1, 200 random brains. Right: generation 30 of the same run. Same track, same
physics, same start. The only thing that changed is the 74 numbers inside each brain.*

**[▶ Watch it learn in your browser](https://lucas-arce6.github.io/neuroevolution-cars/)**: the real Python code, running in
WebAssembly. Nothing to install. A car that already learned drives along from the first second, so
you can see where the other 200 are heading. Pick any of the 30 generations of my training run and
it races again, live.

## What it does

- **Every car has its own brain:** a neural network with 6 inputs (5 distance rays and its
  speed), 8 hidden neurons and 2 outputs (steering and throttle). 74 numbers in total, no
  libraries: the forward pass for all 200 cars is a couple of NumPy matrix products.
- **A genetic algorithm breeds better drivers:** the 10 best cars pass unchanged to the next
  generation (elitism), parents are picked by tournament, children mix their parents' hidden
  neurons (crossover) and get small random changes (mutation).
- **Fitness that can't be gamed:** a car scores by how far it gets along the track *in order*,
  so spinning in circles earns nothing, and a marshal removes any car that stops making progress.
- **You can watch it think:** the side panel shows the generation, a live chart of the best and
  average car, and the leader's network firing in real time (blue adds, orange subtracts).
- **Fast and reproducible:** training without a window runs each generation on all CPU cores
  (about 7 s on average with 6 cores, instead of about 30 s on one) and gives exactly the same
  result as watching it, for the same seed.
- **The champion takes an exam:** the best brain is saved and dropped, alone, on a track it has
  never seen. That's where it gets interesting (see [Results](#results)).

![The training window: the track with 200 cars on the left and, on the right, the generation, the chart of every generation so far and the leading car's network live](docs/media/training-window.png)

*The training window at generation 13 (`python train.py --lang en`; it's in Spanish by default).*

## Results

### The population learns, not just the best car

![Learning curve: laps in 45 seconds per generation, best car and population average, over 30 generations](docs/media/learning-curve.png)

In generation 1 no car completes a lap and 188 of 200 crash. In generation 2 the best car
already laps the circuit (8.95 s): this track is easy for these sensors, and one round of
selection and mutation is enough for one lucky brain. What takes time is the rest of the
population: 33 cars complete a lap in generation 5, 122 in generation 10 and 155 in
generation 20.

### More generations made a faster car and a worse driver

![Each new champion of one training run: on its own track it keeps getting faster; on a track it never saw, the champions from generation 5 to 26 drive the full 45 seconds, and from generation 29 on most of them crash within 7 seconds](docs/media/overfitting.png)

![The champion of generation 29 and the champion of generation 17, alone on the Costanera circuit, which neither of them saw while learning: the first one crashes on the way out of the second hairpin, the second one keeps going](docs/media/champions-costanera.gif)

*Costanera, a track neither of them saw while learning. Left: the champion of generation 29
crashes 6.5 s in. Right: the champion of generation 17 keeps going.*

Every time a new champion appeared, `overfit.py` dropped it on Costanera, a new circuit that
runs the other way (right-hand corners, which the training track barely has). From generation
5 to 26, every champion drives the full 45 seconds there. From generation 29 on, the champions
keep getting faster on their own track (a lap of 8.43 s at generation 26, 8.27 s at generation
40), and most of them crash on the new one, always on the way out of a right-hand corner.

That's **overfitting**: memorizing the exam instead of learning the subject. Evolution can't
notice, because it only ever sees one track. It didn't happen in every run (with seeds 1 and 2,
the last champions, from generations 40 and 38, still pass), but when it happens, nothing in
the training curve warns you. The fix is the same as in any machine learning project: pick the champion on a track
that isn't used for training (a validation set), or train on several tracks.

### A brake didn't help

A throttle that can brake (`tanh`, from -1 to 1) against one that can only accelerate or let go
(`sigmoid`, 0 to 1), in 22 trainings (two car speeds, both tracks, several seeds): the
champions with brakes did the same laps and the same lap times, and barely used the brake (0 to
8% of the time). The population learned *slower*: with the faster car, half of the cars
completed a lap by generation 12 to 18 with the brake (in one run, never), against 7 to 11
without it. A pedal that can brake can
also be pressed wrong, and one bad mutation leaves a child braking. All the numbers are in
[`docs/experiments/p01_pedal.md`](docs/experiments/p01_pedal.md) (in Spanish).

## How it works

| Decision | Why |
|---|---|
| The track is geometry (a smoothed centerline and a width), not a picture | Collisions, rays and progress are exact and testable, and fast enough for 200 cars × 5 rays in NumPy |
| One brain per row: the weights of the whole population live in a few arrays | One forward pass computes all 200 decisions at once |
| Fitness = progress along the centerline, in order | Circling, or going backwards, scores nothing |
| Crossover swaps whole hidden neurons (input weights, bias and output weights) | Swapping single numbers breaks neurons that already worked |
| Fixed time step (1/60 s) and one seeded random generator | Training without a window gives exactly the same evolution as watching it (there's a test) |
| Generations run on all cores with `multiprocessing` when there's nothing to draw | 30 s per generation on one core, about 7 s on six; same result (there's a test) |
| The logic never imports Pygame (a test checks it) | It can train headless and in parallel; drawing is a separate layer |
| The champion is saved as `.npz` without pickle, plus a JSON card with every setting | Loading a file can't run code, and the champion drives exactly as on the day it was saved |

### The web demo: same code, a browser, one core

The [web demo](https://lucas-arce6.github.io/neuroevolution-cars/) is `train.py` running in the browser with
[pygbag](https://github.com/pygame-web/pygbag), which ships CPython and Pygame compiled to
WebAssembly. Measured in Chromium on my desktop (Intel i7-8700), the simulation ran as fast as
native Python, but drawing a frame took 22 ms: more than the 16 ms a frame gets at 60 fps, so
the race ran in slow motion. I measured each part before changing anything: the track was 85%
of the frame. Two changes brought drawing down to 3.3 ms, and a third keeps the race in real
time on slower computers:

- **Paint what doesn't move once.** The track, the checkpoints and the cars that are out of the
  race become one backdrop, converted to the screen's pixel format. Each frame copies it and
  draws only the cars still racing. A test checks the result matches the original renderer.
- **Draw each label once.** The panel drew about 45 texts per frame and almost none changed
  between frames, so each rendered text is kept and reused. (Today the page around the race writes
  them: Python only draws the track.)
- **Two clocks.** The race always steps 1/60 s at a time. If a frame comes late, the race takes
  two steps and the screen draws once, so it keeps real time on a slower computer and the
  results don't change.

A visitor who stays half a minute would only see generation 1 crash, and training has to run on one
core there: a browser has no processes. So the page skips the wait in two ways:

- **Any generation, right away.** The page keeps the scoreboard of my training run (how far each of
  the 200 cars got in each of the 30 generations, 8 KB compressed), not the 6,000 brains (3.5 MB).
  With the same seed and the same scores, the genetic algorithm breeds exactly the same children, so
  the page can rebuild generation 20 without racing the 19 before it. A test checks they drive the same.
- **A car that already learned.** The champion of generation 17 starts with them, in yellow: it doesn't
  compete or breed, it just shows what a trained brain looks like.

The page around the race (`web/page/`) is in English and Spanish. It draws the leader's network, the
generations and the buttons; Python runs the race and tells it what is going on.

## Run it

Python 3.13.

```bash
git clone https://github.com/Lucas-Arce6/neuroevolution-cars.git
cd neuroevolution-cars
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

python train.py --lang en       # watch evolution live (T: turbo, trains without drawing)
python train.py --headless      # 30 generations without a window: table, chart and champion
python champion.py              # the included champion, on the track it never saw
python champion.py --track parque   # ... and on its own track
python overfit.py --lang en     # reproduce the overfitting chart (3 to 6 minutes)
python drive.py                 # drive it yourself with the arrow keys
python -m pytest -q             # the tests
python web/build.py --serve     # the web demo, on http://127.0.0.1:8000
```

Every setting lives in one `Config` dataclass and can be changed from the command line:

```bash
python train.py --set mutation_rate=0.3 --set n_cars=50
python train.py --set pedal_activation=tanh     # give the brains a brake
python champion.py --set max_speed=360          # same brain, faster car: it crashes
```

| Program | Keys |
|---|---|
| `train.py` | Space pause · T turbo · V rays · C checkpoints · Esc quit |
| `champion.py` | P next track · R restart · Space pause · V rays · C checkpoints |
| `drive.py` | Arrows or WASD drive · P autopilot · R restart · V rays · C checkpoints |

## Project structure

| File | What it does |
|---|---|
| `autos/config.py` | Every setting in one place |
| `autos/track.py`, `autos/tracks.py` | The circuits: centerline, walls, checkpoints, "is it on the asphalt?", progress |
| `autos/car.py` | Physics for N cars at once (speed, heading, crashes) |
| `autos/sensors.py` | 5 rays measuring the distance to the walls, from 0 (touching) to 1 (clear) |
| `autos/brain.py` | The neural network, for the whole population at once |
| `autos/race.py` | One race: cars move, look and think; the marshal; the lap timer |
| `autos/evolution.py` | Fitness, elitism, tournament, crossover, mutation; races on several cores |
| `autos/storage.py` | Save and load the champion |
| `autos/report.py` | CSV tables and charts |
| `autos/render*.py`, `autos/theme.py` | Everything that draws (Pygame) |
| `autos/lang.py` | The texts on screen, in English |
| `train.py`, `champion.py`, `overfit.py`, `drive.py`, `watch.py` | The programs |
| `record.py` | Renders the GIFs in this README with the same drawing code (needs ffmpeg) |
| `web/` | The browser version (`main.py`), the scoreboard of the training run (`tape.py`), the page around it (`page/`) and the build with pygbag (`build.py`) |
| `champions/` | Two saved champions: generation 29 (the overfitted one) and generation 17 |
| `docs/` | Design document, stage plans and code tours (in Spanish) |
| `tests/` | 302 tests with pytest |

## Stack

Python 3.13 · NumPy · Pygame · Matplotlib · pytest · ruff · GitHub Actions · pygbag
(WebAssembly) on GitHub Pages. No machine learning framework: the network and the genetic
algorithm are plain NumPy, so you can see every number.

## How I built it

I built this with [Claude Code](https://claude.com/claude-code) as my pair programmer, the way
I'd run a project in a team: I set the goal and the design, made the decisions (how fitness
works, what crossover swaps, what to measure and when to stop), ran the experiments and read the
results. Claude Code wrote the code from that design, test first, and an independent review
agent checked every stage before it was merged. The design document, the plan of each stage and
a tour of the code are in [`docs/`](docs/).

What I learned:

- A neural network is a committee of small "advisors" (the hidden neurons); evolution doesn't
  need to understand them, only to keep the committees that drive further.
- The fitness function *is* the specification. Reward distance and they spin in circles; reward
  progress in order and they learn to drive.
- Elitism is the insurance that keeps the best; mutation is the price of trying something new.
- A score on the training track says nothing about a new track: you need a held-out test.
- Determinism (fixed time step, one seeded generator) turns "it seemed to work" into a test.

## Author

Lucas Arce, from Argentina. [LinkedIn](https://www.linkedin.com/in/arce-lucas) · [GitHub](https://github.com/Lucas-Arce6)

My other projects:

- [digit-lens](https://github.com/Lucas-Arce6/digit-lens): draw a digit and see what a convolutional network sees (PyTorch, FastAPI, SQL)
- [rl-vs-evolution-cars](https://github.com/Lucas-Arce6/rl-vs-evolution-cars): the same car trained by evolution and by reinforcement learning (PPO)
- [quixote-gpt](https://github.com/Lucas-Arce6/quixote-gpt): a small GPT written from scratch that learned to write from *Don Quixote*

## Resumen en español

**Autos que aprenden a manejar.** 200 autos vistos desde arriba, cada uno con una red neuronal
chica de cerebro (74 números, en NumPy puro), aprenden a dar vueltas a un circuito
con un algoritmo genético: los mejores pasan intactos, los padres se eligen por torneo y los
hijos mezclan neuronas de sus padres y mutan un poco. El puntaje es cuánto avanzan por la pista
en orden, así que girar en círculos no suma.

**Qué salió.** En la generación 1 ningún auto completa una vuelta; en la 20, 155 de 200. Y el
hallazgo más interesante: el campeón de la generación 29 es el más rápido en su pista, pero en
una pista que nunca vio choca a los 6.5 segundos, mientras que el de la generación 17 la recorre
entera. Es sobreajuste: se aprendió su pista en vez de aprender a manejar. Un freno no ayudó:
la población aprendió más lento.

**Probalo sin instalar nada:** [la demo web](https://lucas-arce6.github.io/neuroevolution-cars/) es el mismo código de Python corriendo
en el navegador (WebAssembly), con un auto ya entrenado que larga con los demás. Podés elegir
cualquiera de las 30 generaciones de mi entrenamiento y verla correr de nuevo, en castellano o en
inglés. Para que no fuera en cámara lenta, medí cuánto tardaba cada
parte del dibujo y pinté una sola vez lo que no se mueve: dibujar cada cuadro pasó de 22 a
3,3 ms.

**Cómo correrlo.** Los mismos comandos de [Run it](#run-it). Las teclas, los archivos y todas
las perillas, en castellano: [`docs/guia.md`](docs/guia.md). Las ventanas, los comentarios del
código y los documentos de `docs/` también están en castellano.

**Cómo lo hice.** Con Claude Code como compañero de programación: yo definí el objetivo, el
diseño y las decisiones, corrí los experimentos y leí los resultados; Claude Code escribió el
código con tests, y un agente revisor independiente revisó cada etapa.

## License

[MIT](LICENSE). The bundled fonts, Barlow (`autos/fonts/`) by The Barlow Project Authors and
Archivo (`web/page/fonts/`) by The Archivo Project Authors, are under the
[SIL Open Font License 1.1](autos/fonts/OFL.txt).
