r"""Etapa 6: ¿más generaciones, mejor piloto? El sobreajuste, medido de punta a punta.

Entrena igual que `train.py --headless` y, cada vez que aparece un campeón nuevo, le toma el
examen de `champion.py` en la pista que nunca vio. Así se ve si cada campeón es mejor piloto
o solo se aprendió mejor su pista. Es el experimento de la sección 4 de
`experimentos/p01_pedal.md`, ahora como programa: cualquiera lo puede repetir.

Analogía: un alumno que se prepara para un examen con los mismos 20 ejercicios. Cada semana
los resuelve más rápido; la pregunta es si también le salen ejercicios nuevos.

Correr (desde la carpeta neural_networks, con el entorno .venv activado):
    python proyectos/p01_autos/overfit.py                      # 40 generaciones, semilla 0
    python proyectos/p01_autos/overfit.py --set seed=1         # otra semilla
    python proyectos/p01_autos/overfit.py --lang en            # el gráfico en inglés (README)

Guarda la tabla (sobreajuste.csv) y el gráfico (sobreajuste.png) en runs/p01/. Con 6 núcleos
tarda de 3 a 6 minutos (medido: 3 min con la compu libre).
"""

import argparse
import csv
import math
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # sin el saludo de Pygame en cada núcleo

from autos import report
from autos.config import Config
from autos.evolution import Evolution, ParallelRaces
from autos.render import format_lap_time
from autos.track import Track
from champion import ExamResult, default_track, how_it_ended, run_exam

OUT_DIR = Path("runs/p01")
GENERATIONS = 40  # más que las 30 de train.py: en la semilla 0, el sobreajuste aparece en la 29


@dataclass(frozen=True)
class ChampionExam:
    """Un campeón nuevo: cómo le fue en su pista (con lo que ganó) y en la que no vio."""

    generation: int  # en qué generación apareció
    home_laps: float  # vueltas en su pista: su puntaje de la evolución
    home_best_lap: float  # su vuelta más rápida en su pista (infinito si no dio ninguna)
    away: ExamResult  # el examen en la pista nueva


def exam_each_champion(track: Track, cfg: Config, report_each: bool = True) -> list[ChampionExam]:
    """Entrena `cfg.generations` generaciones y examina a cada campeón nuevo en la pista nueva.

    Es la misma evolución que `train.py` (misma semilla, mismo resultado): lo único que se
    agrega es el examen, que no cambia nada de la evolución.
    """
    evolution = Evolution(track, cfg)
    runner = ParallelRaces(cfg)
    exams: list[ChampionExam] = []
    try:
        for _ in range(cfg.generations):
            stats = evolution.close_generation(runner.run(evolution.race.brains))
            champion = evolution.champion
            if champion.generation != stats.generation:
                continue  # el campeón de antes sigue invicto: ya tiene su examen
            away = run_exam(champion, cfg, default_track(champion))
            exams.append(ChampionExam(champion.generation, champion.score, champion.best_lap, away))
            if report_each:
                print(format_row(exams[-1]), flush=True)
    finally:
        runner.close()
    return exams


# --- Sin ventana: una línea por campeón -----------------------------------------------------

HEADER = "Generación   Su pista: vueltas, mejor vuelta   Pista nueva: vueltas, cómo terminó"


def format_row(exam: ChampionExam) -> str:
    lap = format_lap_time(exam.home_best_lap) if math.isfinite(exam.home_best_lap) else "-"
    return (
        f"{exam.generation:>10}   {exam.home_laps:>17.2f}, {lap:>11}   "
        f"{exam.away.laps:>19.2f}, {how_it_ended(exam.away)}"
    )


COLUMNS = [
    "generacion",
    "vueltas_su_pista",
    "mejor_vuelta_su_pista_s",
    "pista_nueva",
    "vueltas_pista_nueva",
    "choco",
    "termino_a_los_s",
]


def save_csv(exams: list[ChampionExam], path: Path) -> None:
    """Una fila por campeón nuevo. Sin vuelta completa en su pista: la celda queda vacía."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for e in exams:
            lap = f"{e.home_best_lap:.2f}" if math.isfinite(e.home_best_lap) else ""
            writer.writerow(
                [
                    e.generation,
                    f"{e.home_laps:.3f}",
                    lap,
                    e.away.track_name,
                    f"{e.away.laps:.3f}",
                    int(e.away.crashed),
                    f"{e.away.time:.1f}",
                ]
            )


# --- El programa ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="El sobreajuste, medido: cada campeón nuevo, examinado en la pista que no vio."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla de Config, por ejemplo --set seed=1",
    )
    parser.add_argument(
        "--out", type=Path, default=OUT_DIR, help="carpeta de la tabla y el gráfico"
    )
    parser.add_argument(
        "--lang", choices=report.LANGUAGES, default="es", help="idioma del gráfico (es o en)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[ChampionExam]:
    args = parse_args(argv)
    try:
        # De fábrica 40 generaciones (no las 30 de train.py), salvo que se pida otra cosa.
        cfg = Config.with_overrides(args.set, base=replace(Config(), generations=GENERATIONS))
        track = Track.from_name(cfg.track_name, cfg)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None

    print(
        f"Entrenando {cfg.generations} generaciones en {cfg.track_name.capitalize()} "
        f"(semilla {cfg.seed}). Cada campeón nuevo rinde el examen en la pista que no vio."
    )
    print(HEADER)
    start = time.perf_counter()
    exams = exam_each_champion(track, cfg)
    minutes, seconds = divmod(round(time.perf_counter() - start), 60)
    save_csv(exams, args.out / "sobreajuste.csv")
    if any(e.home_laps >= 1 for e in exams):
        report.save_overfit_chart(exams, args.out / "sobreajuste.png", cfg, args.lang)
        print(f"Listo en {minutes} min {seconds} s. Tabla y gráfico en {args.out}")
    else:  # con tandas muy cortas nadie completa una vuelta: no hay nada que graficar
        print(
            f"Listo en {minutes} min {seconds} s. Tabla en {args.out} (sin gráfico: ningún "
            "campeón completó una vuelta en su pista)"
        )
    return exams


if __name__ == "__main__":
    main()
