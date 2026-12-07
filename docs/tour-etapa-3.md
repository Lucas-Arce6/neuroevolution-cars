# Tour de la etapa 3: el cerebro

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![Una tanda de 200 cerebros al azar y, en el panel, la red del que va primero](etapa3.png)

## La idea en una línea
Cada auto tiene un **comité**: 8 asesores miran lo que ven los sensores y opinan, y dos
decisores los escuchan y mueven el volante y el pedal. Los criterios de cada uno son números
sorteados. Nadie aprende nada todavía: es pura suerte.

## 1. Las entradas (`autos/brain.py`, `brain_inputs`)
- **Qué hace:** arma lo que le llega al comité: los 5 rayos (de 0 = pared encima a 1 = libre)
  y la velocidad, pasada también a 0-1 (0 = quieto, 1 = velocidad máxima). Seis números.
- **Recibe → devuelve:** lo que leen los rayos y la velocidad de cada auto → una tabla de
  200 autos × 6 números.
- **Perilla:** `n_rays` (más rayos, más entradas: con 9 rayos son 10 números).
- **Síntoma si anda mal:** si la velocidad entrara en píxeles por segundo (hasta 320) en vez de
  0-1, taparía a los rayos: todos los cerebros reaccionarían solo a la velocidad.

## 2. Los pesos (`Brains`, `Brains.random`)
- **Qué hace:** son los criterios del comité, guardados en dos planillas por auto, como la W
  de `m01`. La de los asesores tiene 8 filas (uno por asesor) y 6 columnas (una por entrada).
  La de los decisores, 2 filas (volante y pedal) y 8 columnas (una por asesor). Más un sesgo
  por neurona, su "manía de siempre". En total, **74 números por auto**: eso es el cerebro.
- **Al azar:** cada número sale de un sorteo centrado en 0. Mitad positivos y mitad negativos.
- **Recibe → devuelve:** cuántos autos y la semilla → los 200 cerebros. Misma semilla, mismos
  cerebros (hay un test).
- **Perillas:** `hidden_neurons` (cuántos asesores), `weight_scale` (qué tan fuertes nacen los
  números).
- **Síntoma si anda mal:** si nacen muy chicos, todos manejan tibio y parecido (ver perillas).

## 3. Pensar: el forward pass (`Brains.think`)
- **Qué hace:** el comité en acción. Cada asesor multiplica cada entrada por su peso, suma
  todo, le agrega su sesgo y opina de -1 a 1 (tanh): es la neurona de `m01`. Después cada
  decisor hace lo mismo con las 8 opiniones. El volante sale con tanh (-1 izquierda, +1
  derecha) y el pedal con sigmoide (0% a 100%).
- **Los 200 de una vez:** no recorre auto por auto: apila las 200 planillas y hace todas las
  cuentas juntas con NumPy. Tarda 0.16 milésimas de segundo; la física y los rayos tardan
  unas 50 veces más.
- **Recibe → devuelve:** 200 × 6 números → las opiniones (200 × 8) y las decisiones (200 × 2).
- **Síntoma si anda mal:** que un auto use la planilla de otro. Un test compara la cuenta de
  los 200 juntos con la cuenta lenta, auto por auto y neurona por neurona: tienen que dar igual.

## 4. El pedal: sigmoide o tanh (`pedal_activation`)
- **Qué hace:** decide si el cerebro puede frenar. Con `sigmoid` (de fábrica) el pedal va de
  0 a 1: acelera más o menos, y para frenar solo puede soltar (el rozamiento le saca casi la
  mitad de la velocidad por segundo). Con `tanh` va de -1 a 1: los negativos son freno.
- **Síntoma con tanh:** en la largada el auto está quieto, y un cerebro que "frena" se queda
  ahí para siempre. Como los pesos son mitad positivos y mitad negativos, más o menos la mitad
  de los autos no arranca nunca, hasta que el comisario los saca.

## 5. La tanda (`autos/race.py`, `Race.step`)
- **Qué hace:** como una tanda de karting de alquiler. Salen todos juntos y, en cada tic de
  reloj (1/60 de segundo): se mueven con lo que decidieron, pasa el comisario, miran sus
  rayos y piensan qué hacer en el tic siguiente.
- **Los que quedan afuera no piensan:** un auto chocado lee todo 0 ("pared encima"). No pasa
  por el cerebro: no tiene sentido preguntarle qué hacer.
- **Recibe → devuelve:** 200 cerebros, la pista y las perillas → una tanda que avanza de a un
  tic. `run()` la corre entera sin dibujar: en la etapa 4, cada generación va a ser una tanda.
- **Perillas:** `n_cars` (cuántos autos), `race_seconds` (cuánto dura como mucho: 45 s).
- **Síntoma si anda mal:** autos chocados que se siguen moviendo, o una tanda que no termina.

## 6. El comisario (`Race._marshal`)
- **Qué hace:** saca de carrera al que pasa `stall_seconds` (5 s) sin llegar a un checkpoint
  nuevo. Atrapa a los estacionados y a los que dan vueltas en círculo sin avanzar. Sin él, un
  solo auto quieto haría durar la tanda hasta el final.
- **En el panel:** "Chocaron" (pared) y "Sin avanzar" (los sacó el comisario).
- **Síntoma si anda mal:** muy alto, las tandas se estiran con autos que no hacen nada; muy
  bajo, saca a autos lentos que iban bien.

## 7. El que va primero (`Race._update_leader`)
- **Qué hace:** elige qué auto muestra el panel: el vivo que más avanzó. Para no saltar de
  cerebro en cada cuadro cuando dos van parejos, cambia solo si otro lo pasa por más de 3
  puntos de pista (un auto y algo) o si choca.
- **Síntoma si anda mal:** la red del panel que cambia de golpe a cada rato.

## 8. La red en vivo (`autos/render_race.py`, `BrainDiagram`)
- **Cómo se lee:** tres columnas. **Ve**: las 6 entradas, con su número. **Opina**: los 8
  asesores. **Decide**: volante y pedal, con lo que eligieron.
- **Líneas (los pesos):** azul suma y naranja resta. Cuanto más gruesa y más fuerte, más pesa.
  No cambian durante la tanda: el cerebro no aprende mientras maneja.
- **Círculos (las neuronas):** se rellenan según cuánto se activan. Azul si dan positivo,
  naranja si dan negativo, gris claro si están casi en 0. Esto sí cambia en cada cuadro.

## 9. El cerebro hecho a mano (test en `tests/test_p01_race.py`)
Un cerebro con **3 números** puestos a mano da vueltas sin chocar: un asesor que resta lo que
ve la diagonal izquierda y suma lo que ve la derecha ("doblá hacia donde hay más lugar"), un
volante que le hace caso y el pedal al 50%. Prueba que con estos 6 sensores alcanza para
manejar: en la etapa 4 la evolución tiene que encontrar números así sola.

## Perillas para tocar
En VS Code: *Autos: cerebros al azar con perillas (--set)* y escribís lo de la primera columna.
Los números salen de 10 tandas de 200 autos con cada perilla.

| Comando | Sin pasar el 1er checkpoint | Sin avanzar | Tandas donde alguien dio la vuelta | Qué muestra |
|---|---|---|---|---|
| base | 81% | 8% | 5 de 10 | la mayoría choca enseguida; en la mitad de las tandas, alguno tiene suerte |
| `--set weight_scale=0.2` | 44% | 0% | 0 de 10 | pesos finitos: todos manejan tibio y parecido (volante casi derecho), y todos se van contra la pared en el mismo lugar. Tandas de 5 s |
| `--set weight_scale=4` | 87% | 41% | 9 de 10 | todo a fondo: muchos pedales en 0 (estacionados) y volantes clavados. Los pocos que sirven doblan decidido y dan la vuelta |
| `--set pedal_activation=tanh` | 91% | 63% | 1 de 10 | el pedal frena: más de la mitad no arranca nunca y el comisario los saca a los 5 s |
| `--set n_cars=20` | 82% | 8% | 1 de 10 | menos billetes de lotería: casi nunca aparece uno con suerte |
| `--set n_cars=1000` | 82% | 8% | 10 de 10 | más billetes: siempre hay alguno (unos 6 por tanda) que da la vuelta |

La perilla `hidden_neurons` casi no cambia nada con cerebros al azar (con 2 asesores, 5 de
10 tandas, igual que con 8). Va a importar en la etapa 5, cuando la evolución los ajuste.
