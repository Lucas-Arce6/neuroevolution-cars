# Tour de la etapa 6: publicarlo

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![La generación 1 al lado de la generación 30 de la misma evolución](media/gen1-vs-gen30.gif)

## La idea en una línea
Pasar del **taller a la vidriera**. El proyecto ya andaba; ahora tiene que poder verlo,
correrlo y creerle alguien que no estuvo en el taller: un empleador que entra al repo cinco
minutos. Para eso, cada número del README sale de un programa que cualquiera puede repetir, y
cada GIF sale del mismo dibujo del programa, no de un editor de video.

## 1. El examen de cada campeón (`overfit.py`)
- **Qué hace:** entrena igual que `train.py --headless` y, cada vez que aparece un campeón
  nuevo, le toma el examen de la etapa 5 en la pista que nunca vio. Es el alumno que practica
  siempre con los mismos 20 ejercicios: cada semana los resuelve más rápido, y la pregunta es
  si también le salen ejercicios nuevos.
- **Recibe → devuelve:** las perillas (semilla y cuántas generaciones; de fábrica, 40) → una
  fila por campeón nuevo (en qué generación apareció, vueltas en su pista, vueltas en la otra y
  cómo terminó), en `runs/p01/sobreajuste.csv`, y el gráfico.
- **No cambia la evolución:** el examen se toma aparte, con una copia del campeón. Hay un test
  que compara los campeones con y sin examen, y con la semilla 0 da exactamente la tabla de la
  etapa 5 (el de la generación 29 choca a los 6.5 s).
- **Perillas:** `--set seed=1` (otra evolución), `--set generations=60`, `--lang en`.
- **Síntoma si anda mal:** "sin gráfico: ningún campeón completó una vuelta" → las tandas son
  muy cortas (`race_seconds`) o hay muy pocos autos para que alguno dé la vuelta.

## 2. El gráfico del sobreajuste (`report.save_overfit_chart`)
- **Qué hace:** dos gráficos chicos uno arriba del otro, con las mismas generaciones abajo.
  Arriba, las vueltas en su pista: suben de a poquito. Abajo, las vueltas en la pista nueva:
  4.8 (llegó al final) o casi 0 (chocó, con anillo rojo).
- **Por qué dos y no uno con dos escalas:** con dos escalas en un mismo gráfico, el que lo lee
  compara alturas que no se pueden comparar. Dos gráficos con su propia escala no engañan.
- **Por qué escalones:** un campeón sigue siéndolo hasta que aparece uno mejor. Entre la
  generación 17 y la 24, el campeón es el mismo: la línea queda plana.
- **El cartelito** ("gen. 29: chocó a los 6.5 s") lo pone solo: el primer choque después de la
  racha más larga de campeones que pasaban. Ahí empieza el problema.
- **Síntoma si anda mal:** el cartelito señala un choque de las primeras generaciones → hubo
  una racha más larga antes; mirá la tabla.

## 3. El camarógrafo (`record.py`)
- **Qué hace:** graba los GIF y el video. Es el camarógrafo de una transmisión: no toca la
  carrera, solo elige qué cámara mostrar. Usa los mismos renderers de `train.py` y
  `champion.py` y la misma simulación (misma semilla, mismo resultado), y le pasa cada cuadro a
  ffmpeg, que arma el archivo.
- **Las tres tomas:**
  - `hero`: la generación 1 al lado de la 30, largando a la vez (el GIF de arriba del README).
  - `training`: la ventana entera, unos segundos de las generaciones 1, 3, 10 y 30 (el video
    para LinkedIn).
  - `champions`: el campeón de la 29 y el de la 17 solos en la Costanera: uno choca, el otro
    sigue.
- **El truco del GIF chico:** una sola paleta de 256 colores para toda la toma (si cada cuadro
  tuviera la suya, titilaría) y, en cada cuadro, solo se guarda el rectángulo que cambió. Por
  eso 200 autos durante 10 segundos pesan 1.5 MB.
- **Perillas:** en `Take`, los cuadros por segundo (`fps`) y el ancho final (`width`).
- **Síntomas si anda mal:** "No encuentro ffmpeg" → `winget install ffmpeg` y abrir otra
  terminal. El GIF pesa demasiado → bajar `fps` o `width`.

## 4. El campeón que viene con el repo (`champions/` y `pick_brain`, en `champion.py`)
- **Qué hace:** alguien que clona el repo no tiene `checkpoints/` (no está en git). En vez de
  un error, `champion.py` usa el campeón oficial que viene incluido (`parque-gen29.npz`) y
  avisa. También viene el de la generación 17, el que pasa la Costanera.
- **Perilla:** `--brain champions/parque-gen17.npz` para examinar al otro.
- **Síntoma si anda mal:** "No pude arrancar: no hay ningún campeón" → se pidió un archivo con
  `--brain` que no existe (solo el de fábrica tiene reemplazo).

## 5. La copia limpia (`herramientas/exportar.py`)
- **Qué hace:** arma la carpeta del repo público en `publico/neuroevolution-cars/`. Es una
  mudanza con inventario: solo se lleva lo que está **commiteado**, así nunca se cuelan cachés,
  checkpoints ni cosas a medio hacer. Le suma los resúmenes de experimentos del proyecto.
- **Cada vez que se exporta de nuevo:** borra todo menos el `.git` de la copia y vuelve a
  copiar. Lo que se borró en el taller, se borra en el repo público.
- **Síntoma si anda mal:** un cambio no aparece en la copia → no lo commiteaste en el taller.

## 6. El control automático (`.github/workflows/tests.yml`)
- **Qué hace:** en el repo público, cada push corre `ruff` y todos los tests en una máquina de
  GitHub con Linux, sin pantalla. Es la VTV: cualquiera que entra al repo ve la tilde verde.
- **Síntoma si anda mal:** cruz roja en GitHub → se abre el paso que falló y se lee qué test o
  qué línea.

## 7. El README
- **Qué tiene, en orden:** el GIF de la generación 1 contra la 30 (lo que se entiende en 5
  segundos), qué hace, resultados con números, cómo funciona (cada decisión con su porqué),
  cómo correrlo, la estructura, el stack, cómo lo construí y un resumen en castellano.
- **Regla:** cada número sale de un programa del repo (`train.py`, `overfit.py`, los
  experimentos). Si cambia el código, se corren de nuevo y se actualiza el README.

## 8. La demo web (`web/main.py`, `web/build.py`)
- **Qué hace:** la ventana de `train.py`, en el navegador. pygbag trae Python y Pygame
  compilados a WebAssembly (el "idioma" que entienden los navegadores), así que corre el mismo
  código, sin reescribirlo. Lo que cambia: un solo núcleo (no hay procesos), no guarda archivos
  y no hay tecla Esc.
- **Recibe → devuelve:** las teclas (Espacio, T, V, C) → un cuadro por vez en el navegador. En
  la consola del navegador (F12) escribe cada 5 segundos a qué velocidad va la carrera.
- **El problema que tuvo:** el dibujo tardaba 22 ms por cuadro y un cuadro tiene 16 ms (a 60
  por segundo): la carrera iba en cámara lenta. Antes de tocar nada se midió cada parte: la
  pista era el 85%. Dos arreglos bajaron el dibujo a 3,3 ms (medido en Chromium, en la compu
  de Lucas) y un tercero hace que la carrera no se atrase en una compu más lenta:
  - **El telón** (`EvolutionRenderer`): lo que no se mueve (pista, checkpoints y los autos que
    quedaron fuera) se pinta una vez en el fondo, como el decorado de un teatro. En cada cuadro
    solo se dibujan los autos que corren. Un test compara el cuadro con el del dibujo de antes.
  - **El sello** (`theme.Font`): cada texto del panel se dibuja una vez y se estampa las veces
    que haga falta.
  - **Dos relojes** (`SimClock`): la carrera siempre avanza de a 1/60 s. Si un cuadro se
    atrasó, se dan dos pasos y se dibuja una vez, como el relator que resume dos jugadas para no
    quedarse atrás. La carrera da exactamente lo mismo.
- **Perillas:** `MAX_STEPS` (cuántos pasos puede ponerse al día por cuadro) y `TURBO_REDRAW`
  (en turbo, cada cuánto se redibuja).
- **Síntomas si anda mal:** en la consola, "carrera al 60%" → la compu no llega ni con dos
  pasos por cuadro: subir `MAX_STEPS` o bajar `n_cars`. La página no arranca → F12 y mirar el
  error en rojo (lo más común: un import de algo que no existe en el navegador).

