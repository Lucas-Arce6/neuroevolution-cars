# Tour de la etapa 4: la evolución

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![La generación 13: casi todos dan la vuelta. En el panel, el gráfico de las generaciones y la red del que va primero](etapa4.png)

## La idea en una línea
Un **criadero de pilotos**. Cada generación corre una tanda. Los que llegan más lejos tienen
más hijos, y cada hijo se parece a sus padres con alguna novedad. Nadie le enseña a manejar a
nadie: generación tras generación, eso alcanza.

## 1. El puntaje (`autos/evolution.py`, `fitness`)
- **Qué hace:** es la tabla de posiciones. Mide hasta dónde llegó cada auto por la pista, en
  orden, en vueltas: 0.5 es media vuelta, 2.25 son dos vueltas y un cuarto.
- **No se puede hacer trampa:** el avance cuenta solo pasando por la pista en orden (como los
  checkpoints, pero más fino, así casi no hay empates). Girar en círculos o ir para atrás no
  suma nada. Y como la tanda dura lo mismo para todos, entre los que no chocan gana el más
  rápido: no hace falta premiar la velocidad aparte.
- **Recibe → devuelve:** cómo terminó la tanda → un puntaje por auto (200 números).
- **Síntoma si anda mal:** autos que "ganan" haciendo algo raro (dar vueltas en el lugar,
  quedarse quietos). Si pasa, el puntaje premia otra cosa que la buscada.

## 2. La élite (`next_generation`, perilla `elite`)
- **Qué hace:** los 10 mejores renuevan contrato tal cual, sin cruce ni mutación. Van
  primeros en la generación nueva: el auto 0 es el campeón de la anterior.
- **Por qué importa:** la tanda siempre arranca igual, así que el campeón vuelve a hacer
  exactamente lo mismo. Por eso **la curva azul del gráfico nunca baja**: lo mejor que se
  encontró no se pierde nunca.
- **Síntoma si anda mal:** con `elite=0`, el mejor de una generación puede tener hijos peores
  que él y la curva azul baja de a ratos.

## 3. El torneo (`tournament`, perilla `tournament_size`)
- **Qué hace:** elige a los padres. Para cada uno se sacan 3 autos de un sombrero y gana el de
  mejor puntaje. Los buenos ganan seguido; alguno del montón a veces cae en un torneo flojo y
  también es padre. Eso mantiene variedad.
- **Recibe → devuelve:** los puntajes → los números de auto de los padres elegidos.
- **Síntoma si anda mal:** muy chico (1 = padres al azar), nadie aprende: es como la etapa 3,
  pura suerte. Muy grande, todos son hijos de los mismos dos o tres y la población se vuelve
  toda igual (si esos se equivocan en una curva, se equivocan todos).

## 4. El cruce (`crossover`)
- **Qué hace:** el hijo arma su comité con **asesores enteros** de la mamá y del papá. Por cada
  asesor se tira una moneda y se lo lleva completo, con todo lo que lo define: lo que mira de
  cada sensor, su manía (sesgo) y cuánto lo escuchan el volante y el pedal.
- **Por qué asesores enteros:** mezclar números sueltos rompería a un asesor que andaba bien,
  mitad de un padre y mitad del otro. Así, cada asesor del hijo ya funcionó en alguien.
- **Recibe → devuelve:** dos grupos de cerebros (mamás y papás) → un hijo por pareja, en
  arrays nuevos (nunca comparte memoria con los padres: hay un test).

## 5. La mutación (`mutate`, perillas `mutation_rate` y `mutation_strength`)
- **Qué hace:** a 1 de cada 10 números del hijo le da un empujoncito al azar, para un lado o
  para el otro (de tamaño 0.3, más o menos). Es la única forma de que aparezca algo que ningún
  padre tenía.
- **Recibe → devuelve:** los cerebros de los hijos → los mismos con algunos números cambiados
  (copias nuevas).
- **Síntoma si anda mal:** muy poca, la población se estanca (todos iguales, nadie prueba nada
  nuevo). Mucha, los hijos salen tan distintos de los padres que se pierde lo aprendido: el
  promedio no sube aunque el mejor sea bueno.

## 6. Generación tras generación (`Evolution`)
- **Qué hace:** corre la tanda, le pone puntaje a cada auto, anota cómo le fue a la generación
  (el mejor, el promedio, cuántos dieron la vuelta, la mejor vuelta) y arma la siguiente.
- **Misma semilla, misma evolución:** todo el azar (los cerebros de la generación 1, los
  torneos, las monedas del cruce, las mutaciones) sale de un solo sorteo. Correrla de nuevo
  da exactamente lo mismo (hay un test).

## 7. El cronómetro (`Race._time_laps`)
- **Qué hace:** cuando un auto cruza la largada, anota cuánto tardó esa vuelta y se queda con
  la mejor. Antes vivía en `drive.py`; ahora está en la tanda, así funciona sin ventana.

## 8. Entrenar sin dibujar, en varios núcleos (`ParallelRaces` y el turbo)
- **Qué hace:** como abrir varias cajas en el súper. Los autos no se chocan entre sí, así que
  da exactamente lo mismo correr los 200 juntos que 6 grupos de 33 al mismo tiempo, cada grupo
  en un núcleo del procesador (hay un test que compara). Con 200 autos vivos, una generación
  tarda unos 10 segundos en vez de 45.
- **Dónde se usa:** en `train.py --headless` y en la tecla **T** (turbo) de la ventana: las
  generaciones corren sin dibujarse y el gráfico se va llenando.
- **Perilla:** `workers` (cuántos núcleos; con 1, todo en uno solo).

## 9. El panel (`autos/render_evolution.py`)
- **Arriba:** la generación en curso: cuántos siguen en carrera y el reloj de la tanda.
- **El gráfico:** una línea por generación terminada. **Azul**: hasta dónde llegó el mejor.
  **Gris**: el promedio de los 200. Abajo, cuántos dieron la vuelta en la última y la vuelta
  más rápida de todas.
- **Cómo se lee:** el azul dice si alguien ya sabe manejar; el gris, si **la población entera**
  aprendió. Que el gris se acerque al azul es la evolución haciendo su trabajo.
- **Abajo:** la red del que va primero, igual que en la etapa 3.

## Lo que se ve al correrlo
30 generaciones de 200 autos, sin ventana (`train.py --headless`, 4 min 47 s en 6 núcleos):

![El mejor y el promedio de cada generación, en vueltas](etapa4-grafico.png)

| Generación | El mejor | El promedio | Dieron la vuelta | Mejor vuelta |
|---|---|---|---|---|
| 1 | 0.76 | 0.04 | 0 de 200 | ninguna |
| 2 | 4.86 | 0.12 | 4 de 200 | 0:09.0 |
| 5 | 5.01 | 0.69 | 33 de 200 | 0:08.8 |
| 10 | 5.12 | 3.06 | 122 de 200 | 0:08.6 |
| 20 | 5.15 | 4.07 | 155 de 200 | 0:08.5 |
| 30 | 5.25 | 3.76 | 142 de 200 | 0:08.4 |

- **Generación 1:** pura suerte, como la etapa 3. Casi todos chocan en la primera curva.
- **Generación 2:** cuatro hijos ya dan la vuelta, y el mejor hace casi 5 vueltas en 45
  segundos. La curva azul pega el salto enseguida: para estos 5 rayos, esta pista es fácil.
- **De la 3 a la 11:** lo que sube es la gris. Los hijos de los buenos son buenos, y en cada
  generación hay más: de 14 a 138 autos que dan la vuelta.
- **Desde la 11:** el promedio se queda entre 3.5 y 4.1 vueltas y, en cada generación, uno de
  cada cuatro choca. Son hijos a los que una mutación les arruinó una curva: el precio de
  seguir probando cosas nuevas.
- **La mejor vuelta baja de 9.0 a 8.4 segundos.** A velocidad máxima por la línea del medio
  serían 9.0: aprendieron a cortar por adentro de las curvas, como un piloto. Nadie se lo
  enseñó.

## Perillas para tocar
En VS Code, **Autos: evolución con perillas (--set)** pregunta los argumentos: escribí, por
ejemplo, `--set tournament_size=1`. Se pueden poner varias: `--set elite=0 mutation_rate=0.01`.
Con **T** (turbo) las generaciones pasan rápido y el gráfico se llena solo.

Lo medido: 15 generaciones con cada perilla, todo lo demás igual y la misma semilla
(`runs/p01/perillas.log`). "La mitad da la vuelta" es la primera generación en que al menos
100 de 200 autos completan una vuelta: cuanto antes, más rápido aprende la población.

| Perilla | La mitad da la vuelta en la gen. | Promedio (gen. 11 a 15) | Lo que se ve |
|---|---|---|---|
| Como viene (torneo de 3, mutación 0.1 de 0.3, élite 10) | 9 | 3.6 vueltas | La referencia. |
| `tournament_size=1` | nunca | 0.4 | Padres al azar: nadie aprende. La línea gris queda pegada al piso. |
| `tournament_size=10` | **5** | 3.7 | El doble de rápido al principio: casi solo los mejores tienen hijos. Llega al mismo techo. |
| `mutation_rate=0.01` | 8 | **4.1** | Casi no muta: menos hijos arruinados, chocan menos. En esta pista alcanza. |
| `mutation_rate=0.5` | 12 | 3.0 | Mutan la mitad de los números: muchos hijos salen peores que sus padres. |
| `mutation_strength=1.5` | 14 | 2.3 | Empujones 5 veces más grandes: lo aprendido se rompe al pasar a los hijos. La más lenta. |
| `elite=0` | 9 | 3.6 | El promedio no cambia, pero el azul baja dos veces (de 5.03 a 5.00 y de 5.10 a 5.09). |
| `n_cars=50` | 8 (25 de 50) | 4.0 | Una generación tarda la mitad. En esta pista fácil, 50 autos alcanzan. |

Cómo leerlo:
- **Con una sola semilla, menos de media vuelta de diferencia puede ser suerte.** Lo que sí es
  claro: sin selección no hay evolución (`tournament_size=1`), y mutar mucho (más seguido o más
  fuerte) frena el aprendizaje.
- **El torneo es el acelerador.** Más grande, más presión: la población copia a los mejores
  enseguida. El costo no se ve en esta pista: si todos son hijos de los mismos, todos tienen el
  mismo defecto. En una pista más difícil (etapa 5) eso puede trabar la evolución.
- **La mutación es el precio de seguir probando.** Con 0.01 chocan menos y el promedio queda más
  alto, porque la pista es fácil y no hace falta inventar nada nuevo. En una pista con una curva
  que nadie sabe tomar, sin mutación nadie la aprendería.
- **La élite es un seguro.** Sin ella, el mejor puede perder un poco de una generación a otra.
  Acá casi no se nota porque hay muchos hijos parecidos al campeón; en una pista difícil, donde
  el mejor es uno solo, se puede perder lo más valioso.

Tres para probar en la ventana, mirando el gráfico:
1. `--set tournament_size=1`: la gris no despega. Es la etapa 3 repetida 15 veces.
2. `--set tournament_size=10`: la gris sube como un cohete y se aplana antes.
3. `--set mutation_strength=1.5`: la gris sube despacio y a los saltos.
