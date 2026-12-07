"""El historial de una evolución, guardado para mirarlo después: tablas (CSV) y gráficos (PNG).

Dos gráficos, hechos con matplotlib para que queden como imagen (sirven para el README):
- `save_chart`: el del panel (el mejor y el promedio de cada generación, en vueltas).
- `save_overfit_chart` (etapa 6): cada campeón nuevo en su pista y en la que nunca vio.

Los textos de los gráficos están en castellano y en inglés (`lang="en"`, para el README).
"""

import csv
import math
from pathlib import Path

from autos import theme
from autos.evolution import GenerationStats

COLUMNS = [
    "generacion",
    "mejor_vueltas",
    "promedio_vueltas",
    "mejor_vuelta_s",
    "dieron_la_vuelta",
    "chocaron",
    "sin_avanzar",
    "duro_s",
]

LANGUAGES = ("es", "en")
TEXTS = {
    "es": {
        "generation": "generación",
        "laps": "vueltas",
        "best": "el mejor",
        "mean": "el promedio",
        "overfit_title": "¿Más generaciones, mejor piloto?",
        "overfit_subtitle": "Cada campeón nuevo de una evolución (semilla {seed}), "
        "solo durante {seconds:g} s en cada pista",
        "home": "Vueltas en {track}, donde aprendió",
        "away": "Vueltas en {track}, una pista que nunca vio",
        "crashed": "chocó",
        "first_crash": "gen. {generation}: chocó a los {time:.1f} s",
        "champion_generation": "generación en que apareció el campeón",
    },
    "en": {
        "generation": "generation",
        "laps": "laps",
        "best": "best car",
        "mean": "population average",
        "overfit_title": "More generations, better driver?",
        "overfit_subtitle": "Every new champion of one training run (seed {seed}), "
        "alone for {seconds:g} s on each track",
        "home": "Laps on {track}, the track it trained on",
        "away": "Laps on {track}, a track it never saw",
        "crashed": "crashed",
        "first_crash": "gen {generation}: crashed after {time:.1f} s",
        "champion_generation": "generation in which the champion appeared",
    },
}


def save_csv(history: list[GenerationStats], path: Path) -> None:
    """Una fila por generación. Sin mejor vuelta (nadie dio una): la celda queda vacía."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for s in history:
            lap = f"{s.best_lap:.2f}" if math.isfinite(s.best_lap) else ""
            writer.writerow(
                [
                    s.generation,
                    f"{s.best:.3f}",
                    f"{s.mean:.3f}",
                    lap,
                    s.lapped,
                    s.crashed,
                    s.stalled,
                    f"{s.seconds:.1f}",
                ]
            )


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


INK, SOFT, RULE, PANEL = (_hex(c) for c in (theme.INK, theme.INK_SOFT, theme.RULE, theme.PANEL))


def _pyplot():
    """matplotlib sin ventana (solo dibuja en el archivo), con la tipografía del panel (Barlow)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_manager.fontManager.addfont(str(theme.FONT_FILE))  # la de autos/fonts, no una de la compu
    # Solo viene el peso Medium: todo el texto lo pide (si no, matplotlib avisa por cada título).
    plt.rcParams["font.family"] = "Barlow"
    for key in ("font.weight", "axes.titleweight", "axes.labelweight", "figure.titleweight"):
        plt.rcParams[key] = "medium"
    return plt


def _quiet_axes(ax) -> None:
    """Grilla y ejes discretos: lo que se lee son las curvas, no el marco."""
    ax.set_facecolor(PANEL)
    ax.grid(axis="y", color=RULE, linewidth=1)
    ax.tick_params(colors=SOFT, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)


def _end_label(ax, x: float, y: float, color: str, text: str) -> None:
    """Punto al final de una curva (con anillo del color del fondo) y su valor al lado."""
    ax.plot(
        x,
        y,
        "o",
        color=color,
        markersize=7,
        markeredgecolor=PANEL,
        markeredgewidth=2,
        clip_on=False,  # el punto del final no se corta contra el borde
    )
    ax.annotate(
        text, (x, y), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=10
    )


def save_chart(history: list[GenerationStats], path: Path, title: str, lang: str = "es") -> None:
    """El gráfico del mejor y el promedio por generación, con los colores del panel."""
    plt = _pyplot()
    text = TEXTS[lang]
    generations = [s.generation for s in history]
    best = [s.best for s in history]
    mean = [s.mean for s in history]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor(PANEL)
    _quiet_axes(ax)
    for values, color, name in (
        (mean, _hex(theme.AVERAGE), text["mean"]),
        (best, _hex(theme.LEADER), text["best"]),
    ):
        ax.plot(
            generations,
            values,
            color=color,
            linewidth=2,
            label=name,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        _end_label(ax, generations[-1], values[-1], color, f"{values[-1]:.1f}")

    ax.set_title(title, loc="left", color=INK, fontsize=13, pad=12)
    ax.set_xlabel(text["generation"], color=SOFT)
    ax.set_ylabel(text["laps"], color=SOFT)
    ax.set_ylim(bottom=0)
    ax.set_xlim(1, max(2, generations[-1]))
    handles, labels = ax.get_legend_handles_labels()
    # El mejor primero en la leyenda, como en el panel (se dibuja último para que quede arriba).
    ax.legend(handles[::-1], labels[::-1], frameon=False, loc="lower right", labelcolor=SOFT)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PANEL)
    plt.close(fig)


def first_crash_after_streak(exams: list):
    """El primer campeón que choca después de la racha más larga de campeones que pasaron.

    Es donde empieza el sobreajuste: hasta ahí, cada campeón nuevo pasaba la pista que no vio.
    None si nadie choca después de una racha (o si nunca pasó ninguno).
    """
    best_streak, streak, answer = 0, 0, None
    for exam in exams:
        if not exam.away.crashed:
            streak += 1
        elif streak:
            if streak > best_streak:
                best_streak, answer = streak, exam
            streak = 0
    return answer


def save_overfit_chart(exams: list, path: Path, cfg, lang: str = "es") -> None:
    """El sobreajuste en un gráfico: cada campeón nuevo, en su pista (arriba) y en otra (abajo).

    exams: los `ChampionExam` de overfit.py, uno por campeón nuevo. Se dejan afuera los que no
    completaron ni una vuelta en su pista (el de la generación 1, cerebros al azar): en la
    misma escala aplastarían todo lo demás.

    Dos gráficos chicos con la misma generación abajo, no uno con dos escalas: arriba se ve
    que en su pista cada campeón es un poco mejor; abajo, si eso le sirve en otra pista.
    Un campeón sigue siéndolo hasta que aparece otro mejor: por eso las líneas son escalones.
    Cada choque lleva un anillo rojo (el de la pantalla del examen) y la palabra "chocó" en
    la leyenda: nunca solo el color.
    """
    plt = _pyplot()
    text = TEXTS[lang]
    exams = [e for e in exams if e.home_laps >= 1]
    if not exams:
        raise ValueError("ningún campeón completó una vuelta en su pista: no hay nada que graficar")
    last = max(cfg.generations, exams[-1].generation)
    xs = [e.generation for e in exams] + [last]  # el último escalón llega hasta el final
    home_name = cfg.track_name.capitalize()
    away_name = exams[0].away.track_name.capitalize()
    home_color, away_color, alert = _hex(theme.AVERAGE), _hex(theme.LEADER), _hex(theme.ALERT)

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 5.6), dpi=150, sharex=True, gridspec_kw={"height_ratios": [1, 1.3]}
    )
    fig.patch.set_facecolor(PANEL)
    panels = (
        (top, [e.home_laps for e in exams], home_color, text["home"].format(track=home_name)),
        (bottom, [e.away.laps for e in exams], away_color, text["away"].format(track=away_name)),
    )
    for ax, values, color, label in panels:
        _quiet_axes(ax)
        ax.step(xs, values + values[-1:], where="post", color=color, linewidth=2)
        ax.plot(
            xs[:-1],
            values,
            "o",
            color=color,
            markersize=6,
            markeredgecolor=PANEL,
            markeredgewidth=1.5,
            zorder=3,
        )
        ax.set_title(label, loc="left", color=INK, fontsize=11, pad=8)
        _end_label(ax, last, values[-1], color, f"{values[-1]:.2f}")

    crashes = [e for e in exams if e.away.crashed]
    if crashes:
        bottom.plot(
            [e.generation for e in crashes],
            [e.away.laps for e in crashes],
            "o",
            markersize=14,
            markerfacecolor="none",
            markeredgecolor=alert,
            markeredgewidth=2,
            zorder=4,
            clip_on=False,  # el anillo de la última generación no se corta contra el borde
            label=text["crashed"],
        )
        # La leyenda a la derecha del título: no tapa ningún escalón.
        bottom.legend(
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1, 1.0),
            labelcolor=SOFT,
            borderaxespad=0,
            handletextpad=0.3,
        )
        first = first_crash_after_streak(exams)
        if first is not None:
            bottom.annotate(
                text["first_crash"].format(generation=first.generation, time=first.away.time),
                (first.generation, first.away.laps),
                xytext=(-16, 30),
                textcoords="offset points",
                ha="right",
                color=INK,
                fontsize=10,
                arrowprops={"arrowstyle": "-", "color": SOFT, "linewidth": 1},
            )

    low = min(e.home_laps for e in exams)
    top.set_ylim(math.floor(low * 4) / 4, math.ceil(max(e.home_laps for e in exams) * 4) / 4)
    bottom.set_ylim(0, math.ceil(max(e.away.laps for e in exams)) + 0.5)
    bottom.set_xlim(1, last)
    bottom.set_xlabel(text["champion_generation"], color=SOFT)
    # Título y subtítulo como texto suelto, ubicados por su renglón (va="baseline"): así no
    # dependen de cuánto aire deja arriba la fuente, y tight_layout no les reserva lugar doble.
    fig.text(0.02, 0.948, text["overfit_title"], ha="left", va="baseline", color=INK, fontsize=14)
    fig.text(
        0.02,
        0.917,
        text["overfit_subtitle"].format(seed=cfg.seed, seconds=cfg.race_seconds),
        ha="left",
        va="baseline",
        color=SOFT,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=PANEL)
    plt.close(fig)
