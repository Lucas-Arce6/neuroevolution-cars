"""Colores y tipografía: un circuito de día visto desde un dron y la hoja de tiempos del box.

Todos los colores salen de acá; ningún otro archivo escribe un color a mano.
"""

from pathlib import Path

import pygame

# --- Escena --------------------------------------------------------------------------------
GRASS = (0x5A, 0x7A, 0x48)  # pasto
GRASS_STRIPE = (0x61, 0x83, 0x4E)  # franjas de corte del pasto, un tono más claro
ASPHALT = (0x4F, 0x53, 0x57)
PAINT = (0xEE, 0xF0, 0xEC)  # líneas blancas de borde y casillas de la largada
KERB = (0xC9, 0x41, 0x2F)  # pianitos (alternan con PAINT)
LINE_DARK = (0x23, 0x27, 0x2B)  # casillas oscuras de la largada
GLASS = (0x1E, 0x2A, 0x36)  # parabrisas

# --- Autos ---------------------------------------------------------------------------------
LEADER = (0x25, 0x7D, 0xE0)  # el auto que manejás, o el que va primero en la tanda
# El auto ya entrenado de la demo web: amarillo, como el auto de seguridad de las carreras.
PACE = (0xF5, 0xC5, 0x18)
CAR_CRASHED = (0x9A, 0xA1, 0xA6)
CAR_FIELD = (0xD4, 0xD9, 0xDD)  # etapa 3: el resto de los autos de la tanda, claros y sin borde
GHOST_ALPHA = 110  # etapa 3: los autos fuera de carrera quedan semitransparentes en la pista
RAY = (0x7F, 0xB1, 0xE5)  # rayos sobre el asfalto: el azul del auto, más claro para que se lea
# Etapa 5: la trazada del campeón sobre el asfalto. Azul = acelerador (o soltándolo), naranja =
# freno: el mismo código que la red (azul suma, naranja resta), más claro para que se lea sobre
# el asfalto. Par validado con el script de dataviz contra el asfalto: contraste 3:1, se
# distinguen con daltonismo. (Su chequeo de "luminosidad" es para fondos casi negros; sobre un
# gris medio manda el contraste.)
TRAIL_GAS = (0x6F, 0xB0, 0xFF)
TRAIL_BRAKE = (0xFF, 0x9A, 0x45)

# --- Panel (hoja de tiempos) ---------------------------------------------------------------
PANEL = (0xEC, 0xEF, 0xF1)
INK = (0x1F, 0x24, 0x28)  # texto principal
INK_SOFT = (0x5D, 0x66, 0x6D)  # etiquetas y texto secundario
RULE = (0xD3, 0xD8, 0xDC)  # líneas finas que separan bloques del panel
METER_TRACK = (0xCC, 0xE3, 0xFD)  # fondo de la barra de velocidad: el azul, mucho más claro
ALERT = (0xDC, 0x3C, 0x3D)  # aviso de choque (siempre con texto, nunca solo el color)
AVERAGE = (0x6B, 0x74, 0x7A)  # etapa 4: línea del promedio (gris con contraste 3:1 en el panel)

# --- La red en vivo (etapa 3) --------------------------------------------------------------
# Azul = positivo (suma) y naranja = negativo (resta), en pesos y en neuronas. Par validado con
# el script de dataviz sobre el panel: se distinguen con daltonismo y los dos tienen contraste
# 3:1 contra el fondo.
POSITIVE = LEADER
NEGATIVE = (0xC8, 0x66, 0x1A)
NODE_RING = (0x8A, 0x93, 0x99)  # borde de las neuronas: se ven aunque estén apagadas

# --- Tipografía ----------------------------------------------------------------------------
# Barlow (licencia libre OFL, en autos/fonts/ con su licencia): una tipografía de carteles de
# ruta, como la DIN. Viene con el proyecto, así se ve igual en Windows, Mac, Linux y la web.
# Reemplazó a Bahnschrift (la DIN de Windows), que en las otras compus no existe.
FONT_FILE = Path(__file__).parent / "fonts" / "Barlow-Medium.ttf"
TEXT_MEMORY = 512  # cuántos textos ya dibujados recuerda cada tamaño de letra (ver Font.render)
_fonts: dict[int, "Font"] = {}


class Font:
    """Barlow con el renglón de Bahnschrift, para que el panel quede igual que siempre.

    Las dos tienen las letras del mismo alto y del mismo ancho, pero Barlow deja más aire
    arriba de las mayúsculas: su renglón mide 1.2 veces el tamaño, y el de Bahnschrift, 1. Todo
    el panel está medido con ese renglón de 1, así que acá se le recorta el aire de más. Es como
    recortar el margen de arriba de una foto: la persona queda igual, solo ocupa menos lugar.
    Si una letra usa ese aire (la tilde de una Á mayúscula), ahí no se recorta.

    Tiene lo que usa el dibujo de una fuente de Pygame: render, size, get_height y get_ascent.

    Además recuerda los textos que ya dibujó (como un sello: se hace una vez y se estampa las
    veces que haga falta). El panel escribe unos 45 textos por cuadro y casi todos se repiten
    de un cuadro al otro ("En carrera", "de 200", los números que no cambiaron); dibujar letras
    es lo más caro del panel, y en el navegador (la demo web) cuesta el triple.
    """

    def __init__(self, size: int):
        self._font = pygame.font.Font(str(FONT_FILE), size)
        self._extra = max(0, self._font.get_height() - size)  # el aire que sobra arriba
        self._ascent = self._font.get_ascent() - self._extra  # lo que queda arriba de la base
        self._images: dict[tuple, pygame.Surface] = {}  # los textos ya dibujados

    def _cut(self, text: str) -> int:
        """Cuántos píxeles de arriba se recortan para este texto."""
        tallest = max((m[3] for m in self._font.metrics(text) or [] if m), default=0)
        if tallest <= self._ascent:
            return self._extra
        return max(0, self._font.get_ascent() - tallest)  # deja lugar para la tilde

    def render(self, text: str, antialias: bool, color, background=None) -> pygame.Surface:
        """El texto dibujado. Si ya se dibujó igual, devuelve el de antes: no hay que modificarlo
        (pintarlo o hacerlo transparente lo cambiaría en todos los lugares donde aparece).
        """
        key = (text, antialias, tuple(color), None if background is None else tuple(background))
        image = self._images.get(key)
        if image is None:
            if len(self._images) >= TEXT_MEMORY:  # muchos números distintos: se empieza de nuevo
                self._images.clear()
            image = self._images[key] = self._draw(text, antialias, color, background)
        return image

    def _draw(self, text: str, antialias: bool, color, background) -> pygame.Surface:
        image = self._font.render(text, antialias, color, background)
        cut = self._cut(text)
        if cut == 0 or image.get_width() == 0:
            return image
        return image.subsurface((0, cut, image.get_width(), image.get_height() - cut)).copy()

    def size(self, text: str) -> tuple[int, int]:
        width, height = self._font.size(text)
        return width, height - self._cut(text)

    def get_height(self) -> int:
        return self._font.get_height() - self._extra

    def get_ascent(self) -> int:
        """Cuánto hay de la parte de arriba del renglón a la línea de base (donde se apoyan)."""
        return self._ascent


def font(size: int) -> Font:
    """La fuente del panel en un tamaño. Se carga una sola vez por tamaño.

    Cuando Pygame se cierra (pygame.quit), las fuentes cargadas quedan inservibles y usarlas
    cuelga el programa. Por eso, al cargar la primera, se le pide a Pygame que vacíe la
    lista cuando se cierre: la próxima vez se cargan de nuevo.
    """
    if size not in _fonts:
        if not _fonts:
            pygame.register_quit(_fonts.clear)
        pygame.font.init()
        _fonts[size] = Font(size)
    return _fonts[size]
