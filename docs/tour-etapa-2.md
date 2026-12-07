# Tour de la etapa 2: los sensores

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![Los rayos en la pista y el abanico del panel](etapa2.png)

## 1. El abanico de rayos (`autos/sensors.py`, `ray_angles`)
- **Qué hace:** como los bigotes de un gato. Del auto salen 5 rayos en abanico: uno a la
  izquierda (-90°), uno en diagonal a la izquierda (-45°), uno adelante (0°) y los mismos dos a
  la derecha. Los rayos giran con el auto: siempre miden "desde el punto de vista del piloto".
- **Recibe → devuelve:** las perillas → 5 ángulos, de izquierda a derecha.
- **Perillas:** `n_rays` (cuántos), `ray_spread` (qué tan abierto es el abanico, en grados).
- **Síntoma si anda mal:** si el abanico es muy cerrado (`ray_spread=90`), el auto no ve las
  paredes de los costados y en la etapa 3 se va a "pegar" a una sin darse cuenta.

## 2. Medir la distancia (`read_sensors`)
- **Qué hace:** un puntero láser y un alambrado. Las paredes son postes (uno cada 8 px). Para
  cada rayo se fija de qué lado de la línea del láser cae cada poste: donde dos postes seguidos
  quedan de lados distintos, el alambre entre ellos cruza el rayo. De esos cruces vale el más
  cercano por delante del auto: ahí pega.
- **Solo mira su tramo:** cada auto mira los postes de su pedazo de pista (hasta dos largos de
  rayo para adelante y para atrás), no los de todo el circuito. Así, con 200 autos tarda unos
  5 milésimos de segundo por tic, la mitad que mirando todo. Un test lo compara con otra forma
  de medir (caminar a oscuras con un bastón que dice a cuánto está la pared) en 2000 rayos al
  azar, con distintas perillas.
- **Recibe → devuelve:** los autos (posición, rumbo y en qué tramo está cada uno) → una tabla
  con una fila por auto y una columna por rayo: 200 autos × 5 rayos = 1000 números.
- **Perilla:** `ray_length` (hasta dónde ve cada rayo: 200 px, dos anchos y medio de pista).
- **Síntoma si anda mal:** un rayo que atraviesa la pared y sigue de largo en el dibujo, o un
  número que no baja cuando el auto se acerca a la pared.

## 3. De píxeles a un número de 0 a 1 (normalizar)
- **Qué hace:** como pasar una nota de 0-200 a 0-1. La distancia en píxeles se divide por el
  largo del rayo: 0 es la pared encima y 1 es "nada en 200 px". Es lo mismo que hicimos en
  `m01` con las entradas de la neurona: el cerebro aprende mejor si todas sus entradas están
  en la misma escala.
- **Recibe → devuelve:** distancias en píxeles → 5 números de 0 a 1.
- **Síntoma si anda mal:** si `ray_length` es muy largo, todos los números quedan chiquitos y
  parecidos (con 400 px, en plena curva: 0.10, 0.13, 0.34, 0.15, 0.10); si es muy corto, casi
  todos dan 1 y el auto se entera tarde de las curvas.

## 4. Sensores apagados al chocar
- **Qué hace:** un auto chocado lee todo 0 y no se calcula: "tiene los ojos cerrados". En la
  etapa 4, con 200 autos, cada choque ahorra trabajo.
- **Síntoma si anda mal:** autos chocados que siguen mostrando rayos.

## 5. El dibujo (`autos/render.py`: `Renderer._draw_rays` y `SensorFan`)
- **En la pista:** una línea celeste del centro del auto hasta donde pega cada rayo. Punto
  lleno: pegó en la pared. Anillo vacío: llegó a su largo sin tocar nada. La tecla V los
  muestra u oculta.
- **En el panel, "Lo que ven los sensores":** el auto mirando para arriba con sus rayos, cada
  uno tan largo como lo que mide (1 llega al arco), y al lado su número. **Esos 5 números
  (más la velocidad) son todo lo que va a ver el cerebro en la etapa 3.** El piloto
  automático no los usa: hace trampa mirando la línea central.

## Perillas para tocar
Números en dos lugares: la largada (recta, centrado) y una curva a la derecha (el piloto
automático a los 5.3 s).

| Comando | Largada | Curva | Qué muestra |
|---|---|---|---|
| base | 0.20 0.29 1.00 0.27 0.20 | 0.20 0.26 0.69 0.31 0.20 | adelante libre en la recta; en la curva, la pared a 138 px |
| `--set n_rays=9` | 9 números | aparece un 0.98 a -22° | más rayos ven huecos que 5 no ven, pero el cerebro tiene más entradas que ajustar |
| `--set ray_length=80` | 0.50 0.73 1.00 0.69 0.50 | adelante 1.00 | "corto de vista": no ve la curva que viene |
| `--set ray_length=400` | 0.10 0.15 0.81 0.14 0.10 | adelante 0.34 | ve lejos, pero todos los números se achican y se parecen |
| `--set ray_spread=90` | rayos a -45°…45° | | ya no ve las paredes de los costados |
