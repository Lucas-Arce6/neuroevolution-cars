"""El idioma de la ventana: castellano (el de siempre) o inglés, para quien mira de afuera.

Analogía: el subtitulado de una película. La película (la carrera) es la misma; cambia solo la
hoja con los textos. En el código, cada texto de la pantalla sigue escrito en castellano y pasa
por `tr`, que lo devuelve tal cual o busca su versión en inglés en la tabla EN.

Los números van aparte, con llaves: `tr("Generación {n}", n=7)` → "Generation 7". Así la tabla
tiene un renglón por frase y no uno por número.

Perilla: `use("en")` o `use("es")`, antes de crear los dibujos (los que se hacen una sola vez, como
las leyendas, guardan el idioma con el que se dibujaron: para cambiarlo hay que crearlos de nuevo).
Síntoma si anda mal: un cartel que quedó en castellano con el resto en inglés: le falta su
renglón en EN (hay un test que lo busca).
"""

LANGUAGES = ("es", "en")

EN = {
    # El reloj y las teclas (render.py)
    "todavía no": "not yet",
    "Espacio": "Space",
    "pausa": "pause",
    "salir": "quit",
    # La red en vivo (render_race.py)
    "recto": "straight",
    "izq. {v}": "left {v}",
    "der. {v}": "right {v}",
    "frena {v}": "brake {v}",
    "ve": "sees",
    "opina": "weighs",
    "decide": "acts",
    "vel.": "speed",
    "volante": "steering",
    "pedal": "throttle",
    "suma": "adds",
    "resta": "subtracts",
    "más gruesa, más pesa": "thicker: stronger",
    # La evolución (render_evolution.py)
    "turbo: entrenar sin dibujar": "turbo: train without drawing",
    "rayos y checkpoints": "sensors and checkpoints",
    "Entrenando sin dibujar": "Training without drawing",
    "Generación {n} en marcha": "Generation {n} is running",
    "el mejor": "best car",
    "el promedio": "average",
    "generación": "generation",
    "Aparece al terminar la generación 1": "Starts after generation 1",
    "Generación {n}": "Generation {n}",
    "Circuito {track}, {n} autos": "{track} circuit, {n} cars",
    "En carrera": "Still racing",
    "Tiempo, de {t}": "Time, of {t}",
    "de {n}": "of {n}",
    "{a} de {n}": "{a} of {n}",
    "Chocaron {n}": "Crashed: {n}",
    "Sin avanzar {n}": "Stuck: {n}",
    "Vueltas por generación": "Laps per generation",
    "Dieron la vuelta": "Finished a lap",
    "Mejor vuelta": "Best lap",
    "El cerebro del que va primero": "The leader's brain",
    "En pausa.": "Paused.",
    "Espacio para seguir.": "Space to go on.",
    "Terminó la generación {n}.": "Generation {n} is over.",
    "Nuevo campeón: quedó guardado.": "New champion.",
    "Ya largan sus hijos.": "Its children start now.",
    "Turbo: corre en {n} núcleos a la vez.": "Turbo: running on {n} cores.",
    "Turbo: entrena sin dibujar.": "Turbo: training without drawing.",
    "T para volver a mirar.": "T to watch again.",
    "Turbo apagado: termina esta generación": "Turbo off: finishing this generation",
    "y después se ve en vivo.": "and then back to live.",
}

_current = "es"


def use(language: str) -> None:
    """Elige el idioma de los textos que se dibujen de acá en adelante."""
    global _current
    if language not in LANGUAGES:
        raise ValueError(f'"{language}" no es un idioma de la ventana: {" o ".join(LANGUAGES)}')
    _current = language


def current() -> str:
    return _current


def tr(text: str, **values) -> str:
    """El texto en el idioma elegido, con sus números puestos.

    Si a una frase le falta la traducción, queda en castellano: un cartel sin traducir es feo,
    pero una ventana que se cierra por un cartel es peor.
    """
    template = EN.get(text, text) if _current == "en" else text
    return template.format(**values) if values else template
