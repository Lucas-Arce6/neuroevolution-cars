"""Colores y tipografía: un circuito de día visto desde un dron y la hoja de tiempos del box.

Todos los colores salen de acá; ningún otro archivo escribe un color a mano.
"""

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
# Bahnschrift es la DIN de los carteles de ruta y viene con Windows. Si no está (Linux, Mac o
# la versión web), Pygame usa su fuente por defecto.
FONT_NAME = "bahnschrift"
_fonts: dict[tuple[int, bool], pygame.font.Font] = {}


def font(size: int, bold: bool = False) -> pygame.font.Font:
    """La fuente del panel en un tamaño. Se carga una sola vez por tamaño.

    Cuando Pygame se cierra (pygame.quit), las fuentes cargadas quedan inservibles y usarlas
    cuelga el programa. Por eso, al cargar la primera, se le pide a Pygame que vacíe la
    lista cuando se cierre: la próxima vez se cargan de nuevo.
    """
    key = (size, bold)
    if key not in _fonts:
        if not _fonts:
            pygame.register_quit(_fonts.clear)
        pygame.font.init()
        _fonts[key] = pygame.font.SysFont(FONT_NAME, size, bold=bold)
    return _fonts[key]
