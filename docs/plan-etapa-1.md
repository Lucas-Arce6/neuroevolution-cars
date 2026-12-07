# Etapa 1: pista y auto manejado con el teclado (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa) tarea por tarea. Los pasos
> usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** un circuito de día dibujado con Pygame y un auto que se maneja con las flechas, con
física arcade, choques contra los bordes y progreso por checkpoints.

**Arquitectura:** paquete `autos/` con la lógica en NumPy (sin Pygame) y el dibujo aparte
(`render.py`, `theme.py`). Un script `drive.py` une todo. Un piloto automático de reglas sirve de
test de que la pista se puede completar y de referencia para comparar con el cerebro (etapa 3).

**Stack:** Python 3.13, NumPy 2.5, Pygame 2.6, pytest.

**Spec:** `proyectos/p01_autos/docs/diseno.md`

## Restricciones globales
- Todo dentro de `proyectos/p01_autos/` (autocontenido). Nada importa de `modulos/`.
- La lógica (`config.py`, `track.py`, `tracks.py`, `car.py`, `autopilot.py`) no importa Pygame.
- Paso de tiempo fijo `dt = 1/60`. Semillas con `np.random.default_rng`.
- Perillas solo en el dataclass `Config`. Rutas con `pathlib`.
- Tests `tests/test_p01_<tema>.py`. Código en inglés, comentarios y docstrings en español.
- Sin dependencias nuevas. Ruff limpio (`ruff check .`, `ruff format .`).
- Colores y fuente salen de `theme.py` (tokens de la dirección visual del diseño).

## Foco de revisión
1. Auto a velocidad máxima en la curva más cerrada: el progreso no salta muestras ni se pierde
   (búsqueda local con ventana suficiente). Test en la tarea 3.
2. Auto quieto con el volante a fondo: no gira en el lugar. Test en la tarea 3.
3. Auto muerto: no se mueve ni suma progreso aunque se le sigan mandando comandos. Test en la tarea 3.
4. Perilla mal escrita en `--set` (campo inexistente o valor que no es número): error claro en
   español, no un traceback. Test en la tarea 1.
5. Pista cuyas paredes se pliegan en una curva cerrada o con dos tramos demasiado cerca: lo
   detectan los tests de la pista para cada circuito de `TRACKS`. Test en la tarea 2.

---

### Task 1: Config y esqueleto del paquete

**Archivos:**
- Crear: `proyectos/p01_autos/autos/__init__.py` (docstring corto), `autos/config.py`,
  `proyectos/p01_autos/conftest.py` (vacío, con comentario: hace que los tests encuentren `autos`)
- Test: `proyectos/p01_autos/tests/test_p01_config.py`

**Interfaces:**
- Produce: `Config` (dataclass congelado) y `Config.with_overrides(pairs: list[str]) -> Config`.

Campos y valores iniciales de `Config`:
`window_width=1280, window_height=800, panel_width=340, fps=60, dt=1/60, track_name="parque",
track_width=80.0, sample_spacing=8.0, checkpoint_every=12, car_length=22.0, car_width=11.0,
max_speed=320.0 (px/s), acceleration=260.0, brake=520.0, drag=0.6 (por segundo),
max_turn_rate=3.2 (rad/s), turn_speed_ref=90.0 (px/s), meters_per_pixel=0.2, seed=0`.

- [ ] **Paso 1: tests que fallan**
```python
def test_overrides_parse_each_field_type():
    cfg = Config.with_overrides(["track_width=60", "track_name=otra", "fps=30"])
    assert cfg.track_width == 60.0 and cfg.track_name == "otra" and cfg.fps == 30
    assert Config().track_width == 80.0  # el original no cambia


def test_override_unknown_field_says_which():
    with pytest.raises(ValueError, match="no existe"):
        Config.with_overrides(["track_widht=60"])


def test_override_bad_value_says_which():
    with pytest.raises(ValueError, match="track_width"):
        Config.with_overrides(["track_width=ancho"])
```
- [ ] **Paso 2:** `python -m pytest proyectos/p01_autos -q` falla (no existe `autos`).
- [ ] **Paso 3:** implementar. `with_overrides` convierte con el tipo del valor por defecto
  (`type(getattr(Config(), name))`) y usa `dataclasses.replace`. Formato inválido sin `=` también
  da `ValueError` en español.
- [ ] **Paso 4:** los tests pasan.
- [ ] **Paso 5:** commit `P1 etapa 1: Config y esqueleto del paquete`.

### Task 2: la pista

**Archivos:**
- Crear: `autos/tracks.py` (`TRACKS: dict[str, list[tuple[float, float]]]`, puntos de control en
  coordenadas del área de pista de 940 × 800, empezando en mitad de una recta), `autos/track.py`
- Test: `tests/test_p01_track.py`

**Interfaces:**
- Consume: `Config`.
- Produce: `Track` con atributos `center (S, 2)`, `tangent (S, 2)` unitario, `normal (S, 2)`,
  `left (S, 2)`, `right (S, 2)`, `width: float`, `curvature (S,)` con signo,
  `checkpoints (K,) int` (índices de muestra), y:
  - `Track.from_name(name: str, cfg: Config) -> Track` y `Track.from_points(points, cfg) -> Track`
  - `Track.n_samples -> int` (propiedad)
  - `Track.start_pose() -> tuple[float, float, float]` (x, y, rumbo en radianes)
  - `Track.distance_to_center(points: (P, 2)) -> (P,)` distancia mínima a la línea central
    (a sus segmentos, no solo a las muestras), contra toda la pista
  - `Track.on_track(points: (P, 2)) -> (P,) bool` = distancia ≤ ancho / 2
  - `Track.advance(xy: (N, 2), progress: (N,) int) -> (N,) int` progreso nuevo (ver abajo)
  - `Track.gate(k: int) -> (2, 2)` extremos del checkpoint k (de pared a pared)

Algoritmo de la línea central: Catmull-Rom cerrado por los puntos de control (20 sub-puntos por
tramo) y después re-muestreo cada `sample_spacing` píxeles de largo de curva. Normal = tangente
girada 90°. `left = center + normal * width/2`, `right = center - normal * width/2`.

`advance`: el progreso es un contador sin vuelta (vuelta 2 = `S + índice`). Para cada auto se
miran las muestras desde `progress - 6` hasta `progress + 6` (módulo S), se toma la más cercana
y se devuelve `progress + desplazamiento`. Nunca busca en toda la pista: así un auto no "salta"
a otro tramo cercano.

- [ ] **Paso 1: tests que fallan** (los de pista corren para cada nombre de `TRACKS`)
```python
def test_samples_are_evenly_spaced(name):  # incluye el tramo último → primero
    gaps = np.linalg.norm(np.roll(t.center, -1, 0) - t.center, axis=1)
    assert np.allclose(gaps, cfg.sample_spacing, rtol=0.05)


def test_walls_stay_half_width_from_center(name):  # las paredes no se pliegan
    for wall in (t.left, t.right):
        assert np.allclose(t.distance_to_center(wall), cfg.track_width / 2, atol=1.0)


def test_separate_stretches_never_touch(name):
    # muestras a más de 3 anchos de pista de recorrido están a más de 1.2 anchos en línea recta
    ...
    assert dist[far_along_track].min() >= 1.2 * cfg.track_width


def test_checkpoints_cover_the_lap(name):
    assert len(t.checkpoints) == t.n_samples // cfg.checkpoint_every
    assert t.checkpoints[0] == 0 and np.all(np.diff(t.checkpoints) == cfg.checkpoint_every)


def test_on_track_center_yes_far_away_no():
    assert t.on_track(t.center).all()
    assert not t.on_track(t.center + t.normal * cfg.track_width).any()


def test_advance_follows_forward_and_backward_motion():
    p = np.array([0])
    xy = t.center[[5]]
    assert t.advance(xy, p)[0] == 5
    assert t.advance(t.center[[t.n_samples - 3]], p)[0] == -3  # para atrás desde la largada


def test_start_pose_points_along_the_track():
    x, y, h = t.start_pose()
    assert (x, y) == pytest.approx(tuple(t.center[0]))
    assert (np.cos(h), np.sin(h)) == pytest.approx(tuple(t.tangent[0]))
```
- [ ] **Paso 2:** fallan.
- [ ] **Paso 3:** implementar `track.py` y diseñar `"parque"` en `tracks.py`: una recta larga de
  largada, una horquilla, una chicana y curvas rápidas. Ajustar los puntos hasta que pasen los
  tests de forma (paredes y tramos separados).
- [ ] **Paso 4:** pasan.
- [ ] **Paso 5:** commit `P1 etapa 1: pista con línea central, paredes y checkpoints`.

### Task 3: los autos (física, choques y progreso)

**Archivos:**
- Crear: `autos/car.py`
- Test: `tests/test_p01_car.py`

**Interfaces:**
- Consume: `Config`, `Track`.
- Produce: `Cars` (dataclass de arrays, una fila por auto): `x, y, heading, speed` (float),
  `alive` (bool), `progress, best_progress` (int), y:
  - `Cars.at_start(n: int, track: Track) -> Cars`
  - `Cars.step(steer: (N,), pedal: (N,), track: Track, cfg: Config) -> None` (en el lugar)
  - `Cars.corners(cfg) -> (N, 4, 2)` en orden adelante-izq, adelante-der, atrás-der, atrás-izq
  - `Cars.checkpoints_passed(cfg) -> (N,) int` = `best_progress // checkpoint_every`
  - `Cars.laps(track) -> (N,) int` = `best_progress // track.n_samples`

`step`, solo para autos vivos, en este orden:
1. recortar volante y pedal a [-1, 1];
2. velocidad += (pedal × `acceleration` si pedal ≥ 0, si no pedal × `brake`) × dt;
   velocidad -= `drag` × velocidad × dt; recortar a [0, `max_speed`];
3. rumbo += volante × `max_turn_rate` × min(1, velocidad / `turn_speed_ref`) × dt
   (volante positivo = gira a la derecha en pantalla);
4. mover según rumbo y velocidad;
5. `progress = track.advance(...)`, `best_progress = max(best_progress, progress)`;
6. si alguna esquina queda fuera de la pista: `alive = False`, `speed = 0`.

- [ ] **Paso 1: tests que fallan**
```python
def test_full_pedal_reaches_but_never_exceeds_max_speed()   # en una pista recta larga de prueba
def test_releasing_the_pedal_slows_down()
def test_braking_stops_without_going_backwards()            # speed >= 0 siempre
def test_stopped_car_cannot_turn_in_place()                 # speed 0, steer 1, 60 pasos: rumbo igual
def test_positive_steer_turns_right_on_screen()             # rumbo crece
def test_corners_have_car_size()                            # lados de car_length y car_width
def test_car_driving_into_the_wall_dies_and_stays_still()   # muerto: x, y, progreso congelados
def test_progress_at_max_speed_through_tightest_curve()     # vaivén sobre la curva más cerrada: el
                                                            # progreso coincide con el índice real
def test_many_cars_move_like_one_car_each()                 # 3 autos juntos == 3 por separado
```
Para los tests de física se usa una pista recta de prueba (`Track.from_points` con un óvalo muy
alargado) definida en el mismo archivo de test.
- [ ] **Paso 2:** fallan.
- [ ] **Paso 3:** implementar `car.py`.
- [ ] **Paso 4:** pasan.
- [ ] **Paso 5:** commit `P1 etapa 1: autos con física arcade, choques y progreso`.

### Task 4: piloto automático de reglas

**Archivos:**
- Crear: `autos/autopilot.py`
- Test: `tests/test_p01_autopilot.py`

**Interfaces:**
- Consume: `Cars`, `Track`, `Config`.
- Produce: `autopilot(cars: Cars, track: Track, look_ahead: int = 6) -> tuple[(N,), (N,)]`
  (volante, pedal). Apunta a la muestra `progress + look_ahead`; volante proporcional al ángulo
  que falta (recortado); pedal a fondo si el ángulo es chico, freno suave si es grande.

- [ ] **Paso 1: test que falla**
```python
def test_autopilot_completes_two_laps_without_crashing(name):   # cada pista de TRACKS
    # simular hasta 120 s de juego: el auto sigue vivo y laps(track) >= 2
```
- [ ] **Paso 2:** falla. **Paso 3:** implementar. **Paso 4:** pasa.
- [ ] **Paso 5:** commit `P1 etapa 1: piloto automático de reglas (referencia y test de la pista)`.

### Task 5: dibujo (tema, pista, autos y panel)

**Archivos:**
- Crear: `autos/theme.py` (colores RGB de la tabla del diseño, `font(size: int) -> pygame.font.Font`
  con `SysFont("bahnschrift")` y respaldo a la de Pygame), `autos/render.py`
- Test: `tests/test_p01_render.py` (pone `SDL_VIDEODRIVER=dummy` antes de importar Pygame)

**Interfaces:**
- Consume: `Track`, `Cars`, `Config`.
- Produce:
  - `DriveHud` (dataclass): `speed_kmh: float, speed_fraction: float, lap: int, checkpoint: int,
    n_checkpoints: int, crashes: int, lap_time: float, best_lap: float | None, crashed: bool,
    autopilot: bool`
  - `Renderer(surface, track, cfg)` con `draw(cars, hud, show_checkpoints: bool) -> None`.
    El fondo de la pista se dibuja una sola vez en una Surface y se reusa.

Qué dibuja: pasto con franjas de corte; asfalto (cuadriláteros por tramo + círculos en las
uniones); líneas blancas de borde; pianitos rojo y blanco en el lado de adentro de las curvas con
radio menor a 3 anchos de pista; largada a cuadros en la muestra 0; checkpoints como líneas
blancas tenues y el próximo del auto en el azul del mejor auto; auto como rectángulo con
parabrisas oscuro adelante y anillo claro de 2 px; panel "hoja de tiempos" a la derecha con
velocidad (barra + km/h), vuelta, checkpoint k de K, choques, tiempo de vuelta y mejor vuelta,
mensaje si chocó, y teclas. Textos en minúscula inicial, sin mayúsculas sostenidas.

- [ ] **Paso 1: tests que fallan**
```python
def test_frame_draws_grass_asphalt_and_panel():
    renderer.draw(cars, hud, show_checkpoints=True)
    assert surface.get_at(grass_point)[:3] in (theme.GRASS, theme.GRASS_STRIPE)
    assert surface.get_at(asphalt_point)[:3] == theme.ASPHALT   # punto del asfalto sin auto ni líneas
    assert surface.get_at(panel_point)[:3] == theme.PANEL

def test_logic_modules_do_not_import_pygame():
    # importar config, track, tracks, car y autopilot en un proceso nuevo sin pygame en sys.modules
```
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan.
- [ ] **Paso 5:** captura con `drive.py --screenshot` (tarea 6) y revisión visual contra la
  dirección del diseño; ajustar lo que se vea de plantilla.
- [ ] **Paso 6:** commit `P1 etapa 1: dibujo de pista, auto y panel`.

### Task 6: el programa para manejar

**Archivos:**
- Crear: `proyectos/p01_autos/drive.py`, `proyectos/p01_autos/README.md` (castellano por ahora:
  cómo correrlo, teclas, perillas; el inglés va en la etapa de publicarlo)

**Interfaces:**
- Consume: todo lo anterior.
- CLI: `python proyectos/p01_autos/drive.py [--set campo=valor ...] [--autopilot]
  [--screenshot RUTA --seconds N]`. Con `--screenshot` corre sin ventana `N` segundos de juego
  (con el piloto automático), guarda un PNG y sale.

Teclas: flechas o WASD (acelerar, frenar, girar), R (volver a la largada), C (mostrar u ocultar
checkpoints), P (piloto automático sí/no), Esc (salir). Cronómetro de vuelta y mejor vuelta.

- [ ] **Paso 1:** implementar.
- [ ] **Paso 2:** `SDL_VIDEODRIVER=dummy python proyectos/p01_autos/drive.py --screenshot
  runs/p01/etapa1.png --seconds 8` termina sin error y la imagen muestra el auto en la pista.
- [ ] **Paso 3:** suite completa `python -m pytest -q` y `ruff check .` limpios.
- [ ] **Paso 4:** revisión con el agente `revisor`; aplicar lo que corresponda.
- [ ] **Paso 5:** commit `P1 etapa 1: programa para manejar con el teclado` y push.
