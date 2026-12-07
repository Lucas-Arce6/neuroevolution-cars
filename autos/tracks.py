"""Los circuitos: unos pocos puntos de control cada uno, en orden de carrera.

Coordenadas en píxeles dentro del área de pista (940 × 800, el resto es el panel).
El primer punto es la largada: conviene que caiga en mitad de una recta.
"""

TRACKS: dict[str, list[tuple[float, float]]] = {
    # Recta larga de largada abajo, chicana izquierda-derecha subiendo por la derecha,
    # horquilla que baja al centro y curvas rápidas a la izquierda. Sentido antihorario.
    # Curva más cerrada: radio de 52 px (las paredes aguantan hasta 40, medio ancho).
    "parque": [
        (300, 700),
        (480, 705),
        (650, 695),
        (775, 650),
        (840, 560),
        (830, 470),
        (770, 410),
        (765, 330),
        (815, 250),
        (805, 150),
        (710, 100),
        (600, 125),
        (525, 230),
        (480, 370),
        (390, 425),
        (305, 370),
        (295, 240),
        (240, 125),
        (135, 135),
        (95, 270),
        (140, 410),
        (110, 555),
        (170, 665),
    ],
    # Etapa 5, la pista nueva: ningún auto la vio mientras aprendía. Va en sentido horario
    # (al revés que el Parque), así que casi todas las curvas son a la derecha. Recta larga
    # arriba (la costanera), horquilla a la derecha, una "C" hacia la izquierda, otra horquilla
    # abajo y una chicana subiendo por la izquierda. Curva más cerrada: radio de 54 px.
    "costanera": [
        (260, 110),
        (460, 100),
        (660, 110),
        (790, 140),
        (850, 215),
        (815, 290),
        (720, 305),
        (610, 290),
        (520, 330),
        (500, 430),
        (560, 520),
        (690, 540),
        (820, 580),
        (850, 680),
        (760, 740),
        (560, 735),
        (380, 700),
        (300, 610),
        (210, 560),
        (120, 510),
        (85, 400),
        (125, 300),
        (110, 205),
        (160, 125),
    ],
}
