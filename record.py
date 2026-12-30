r"""Etapa 6: graba los GIF y el video del README con el mismo dibujo de los programas, sin ventana.

Nada de edición aparte: cada cuadro sale de los mismos renderers que se ven al correr
train.py y champion.py, y la simulación es la misma (misma semilla, mismo resultado). Este
programa solo elige qué mostrar y se lo pasa a ffmpeg, que arma el GIF o el MP4.

Tres tomas y una foto:
- hero: la generación 1 (cerebros al azar) al lado de la 30, largando a la vez.
- training: la ventana entera de train.py, saltando de generación en generación (en
  video).
- champions: el campeón de la generación 29 y el de la 17 en la Costanera, la pista que
  ninguno vio: el primero choca y el segundo sigue (el sobreajuste, en imagen). Usa los dos
  campeones de champions/ (semilla 0): `--set` no los cambia.
- preview: la imagen que muestran LinkedIn y compañía cuando alguien comparte el link de la demo.
  Es la única con texto en inglés, porque el link se manda a gente de afuera.

Para los GIF y el video hace falta ffmpeg (en Windows: `winget install ffmpeg`). Correr desde la carpeta
del repo, con el entorno .venv activado:
    SDL_VIDEODRIVER=dummy python record.py              # todo
    SDL_VIDEODRIVER=dummy python record.py hero         # una sola
Guarda todo en docs/media/ (se elige otra carpeta con --out).
"""

import argparse
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # sin el saludo de Pygame en cada núcleo

import pygame

from autos import theme
from autos.config import Config
from autos.evolution import Evolution, ParallelRaces
from autos.race import Race
from autos.render import STRIPE_WIDTH
from autos.render_evolution import EvolutionRenderer
from autos.render_exam import CRASHED, ExamRenderer
from autos.render_race import RaceRenderer
from autos.storage import load_champion
from autos.track import Track
from champion import Exam
from train import Train

HERE = Path(__file__).parent
OUT_DIR = HERE / "docs" / "media"
CHAMPIONS = HERE / "champions"  # los campeones que vienen con el repo (ver README)

GAP = 12  # separación entre las dos pistas de una toma doble, del color del panel
CHIP_PAD = (14, 8)  # margen interno de la etiqueta de cada pista (horizontal, vertical)
CHIP_MARGIN = 18  # distancia de la etiqueta al borde de la pista
CHIP_FONT = 30  # tamaño de letra de la etiqueta, antes de achicar la toma
CRASH_RING = (26, 3)  # el anillo de choque de la toma de campeones: radio y grosor, en píxeles


@dataclass(frozen=True)
class Take:
    """Una toma: qué archivo sale, cuántos cuadros por segundo y a qué ancho final."""

    name: str
    fps: int  # cuadros por segundo del archivo (la simulación siempre corre a 60 tics)
    width: int  # ancho final en píxeles (el alto sale de la proporción)


HERO = Take("gen1-vs-gen30.gif", fps=20, width=1100)
TRAINING = Take("training.mp4", fps=30, width=1280)
CHAMPIONS_TAKE = Take("champions-costanera.gif", fps=20, width=1100)
PREVIEW = "preview.png"
PREVIEW_SIZE = (1200, 630)  # la medida que piden las vistas previas de los links
PREVIEW_MARGIN = 36  # aire entre la pista y el texto de la vista previa
# El pasto de la demo web (web/main.py) y lo que ahí se escribe encima: la imagen que se comparte y el
# video del portfolio son la misma pista que se ve al abrirla.
LAWN = ((0x2F, 0x4C, 0x27), (0x35, 0x55, 0x2C))
CHALK, CHALK_SOFT = (0xF3, 0xFB, 0xF7), (0xCF, 0xDC, 0xCB)
PREVIEW_TEXT = (  # (renglón, tamaño de letra, color, espacio que deja arriba)
    ("200 cars", 68, CHALK, 0),
    ("learn to drive", 68, CHALK, 4),
    ("A tiny neural network and a", 28, CHALK_SOFT, 34),
    ("genetic algorithm, written", 28, CHALK_SOFT, 8),
    ("from scratch in NumPy.", 28, CHALK_SOFT, 8),
    ("Lucas Arce", 28, CHALK, 34),
)


# --- Escribir el archivo -------------------------------------------------------------------


def ffmpeg_command(path: Path, size: tuple[int, int], fps: int, ffmpeg: str = "ffmpeg") -> list:
    """La orden para ffmpeg: recibe cuadros RGB crudos por la entrada y escribe GIF o MP4.

    GIF: una paleta de 256 colores calculada sobre toda la toma (así no titila de un cuadro a
    otro) y, en cada cuadro, solo se guarda el rectángulo que cambió: es lo que mantiene
    chico un GIF con 200 autos. MP4: H.264 en yuv420p, el formato que acepta cualquier red.
    """
    width, height = size
    head = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    head += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    if path.suffix == ".gif":
        palette = (
            "split[a][b];[a]palettegen=max_colors=256:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
        )
        return [*head, "-filter_complex", palette, "-loop", "0", str(path)]
    if path.suffix == ".mp4":
        h264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p"]
        return [*head, *h264, "-movflags", "+faststart", str(path)]
    raise ValueError(f"{path.name}: solo sé escribir .gif y .mp4")


def find_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit(
            "No encuentro ffmpeg. En Windows: winget install ffmpeg (y abrí otra terminal)"
        )
    return ffmpeg


def write(frames: Iterator[pygame.Surface], path: Path, take: Take, ffmpeg: str) -> int:
    """Achica cada cuadro al ancho de la toma y se lo pasa a ffmpeg. Devuelve cuántos fueron.

    Si ffmpeg se corta a mitad de camino (un filtro que su versión no tiene, el disco lleno),
    escribirle da BrokenPipeError: se espera a que termine y se avisa con lo que dijo ffmpeg,
    en vez de dejar el proceso colgado.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    process = None
    count = 0
    try:
        for frame in frames:
            if process is None:  # el tamaño sale del primer cuadro
                size = scaled_size(frame.get_size(), take.width)
                command = ffmpeg_command(path, size, take.fps, ffmpeg)
                process = subprocess.Popen(command, stdin=subprocess.PIPE)
            small = pygame.transform.smoothscale(frame, size) if size != frame.get_size() else frame
            process.stdin.write(pygame.image.tobytes(small, "RGB"))
            count += 1
    except BrokenPipeError:
        pass  # ffmpeg ya terminó: abajo se ve con qué código
    finally:
        if process is not None:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            code = process.wait()
            if code != 0:
                raise RuntimeError(f"ffmpeg falló al escribir {path} (código {code})")
    if count == 0:
        raise RuntimeError(f"la toma de {path.name} no tiene ningún cuadro")
    return count


def scaled_size(size: tuple[int, int], width: int) -> tuple[int, int]:
    """El tamaño achicado a `width` de ancho, con alto par (el MP4 no acepta impares)."""
    w, h = size
    if w <= width:
        return w - w % 2, h - h % 2
    height = round(h * width / w)
    return width - width % 2, height - height % 2


# --- Piezas de dibujo ----------------------------------------------------------------------


def track_view(surface: pygame.Surface, cfg: Config) -> pygame.Surface:
    """Solo la pista (sin el panel de la derecha), como una copia aparte."""
    width = cfg.window_width - cfg.panel_width
    return surface.subsurface((0, 0, width, cfg.window_height)).copy()


@contextmanager
def mown(lawn: tuple) -> Iterator[None]:
    """Mientras dura, el pasto se pinta de estos dos tonos (el de cada franja)."""
    before = theme.GRASS, theme.GRASS_STRIPE
    theme.GRASS, theme.GRASS_STRIPE = lawn
    try:
        yield
    finally:
        theme.GRASS, theme.GRASS_STRIPE = before


def draw_chip(surface: pygame.Surface, text: str) -> pygame.Rect:
    """Una etiqueta arriba a la izquierda: un rectángulo del color del panel con el texto.

    Lleva solo "Gen 1", "Gen 30": se lee igual en castellano y en inglés.
    """
    image = theme.font(CHIP_FONT).render(text, True, theme.INK)
    rect = image.get_rect(topleft=(CHIP_MARGIN + CHIP_PAD[0], CHIP_MARGIN + CHIP_PAD[1]))
    chip = rect.inflate(2 * CHIP_PAD[0], 2 * CHIP_PAD[1])
    pygame.draw.rect(surface, theme.PANEL, chip, border_radius=6)
    surface.blit(image, rect)
    return chip


def side_by_side(left: pygame.Surface, right: pygame.Surface) -> pygame.Surface:
    """Dos pistas una al lado de la otra, separadas por una franja del color del panel."""
    width = left.get_width() + GAP + right.get_width()
    both = pygame.Surface((width, max(left.get_height(), right.get_height())))
    both.fill(theme.PANEL)
    both.blit(left, (0, 0))
    both.blit(right, (left.get_width() + GAP, 0))
    return both


# --- Las tomas -----------------------------------------------------------------------------


def evolve(cfg: Config, generations: int) -> Evolution:
    """Una evolución que ya corrió `generations` generaciones (sin dibujar, en varios núcleos)."""
    evolution = Evolution(Track.from_name(cfg.track_name, cfg), cfg)
    runner = ParallelRaces(cfg)
    try:
        evolution.run_generations(generations, runner)
    finally:
        runner.close()
    return evolution


def hero_frames(cfg: Config, late: int = 30, seconds: float = 10.0, fps: int = HERO.fps):
    """La generación 1 al lado de la generación `late`: las dos tandas largan a la vez."""
    track = Track.from_name(cfg.track_name, cfg)
    first = Race(Evolution(track, cfg).race.brains, track, cfg)  # misma semilla: la misma gen. 1
    later = evolve(cfg, late - 1).race
    races = ((first, "Gen 1"), (later, f"Gen {late}"))
    canvas = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = RaceRenderer(canvas, track, cfg)
    every = round(1 / (fps * cfg.dt))  # cada cuántos tics se guarda un cuadro
    for tick in range(round(seconds / cfg.dt)):
        if tick % every == 0:
            views = []
            for race, label in races:
                leader = race.leader
                renderer.draw_scene(race.cars, leader, race.readings[leader], False, True)
                view = track_view(canvas, cfg)
                draw_chip(view, label)
                views.append(view)
            yield side_by_side(*views)
        for race, _ in races:
            race.step()


def training_frames(cfg: Config, live=((1, 8.0), (3, 4.0), (10, 4.0), (30, 9.0)), fps=30):
    """La ventana de train.py, en vivo unos segundos de algunas generaciones.

    live: pares (generación, segundos en pantalla). Las generaciones del medio corren enteras
    sin dibujar; cada una que se muestra, después de unos segundos en pantalla, se termina
    sin dibujar (da lo mismo: la simulación no depende del dibujo).
    """
    track = Track.from_name(cfg.track_name, cfg)
    session = Train(track, cfg, save_path=None)
    canvas = pygame.Surface((cfg.window_width, cfg.window_height))
    renderer = EvolutionRenderer(canvas, track, cfg)
    every = round(1 / (fps * cfg.dt))
    try:
        for generation, seconds in live:
            while session.evolution.generation < generation:
                session.train(1, report_each=False)
            for tick in range(round(seconds / cfg.dt)):
                if tick % every == 0:
                    renderer.draw(session.race.cars, session.hud(), False, True)
                    yield canvas
                session.evolution.step()
            session.close_generation(session.runner.run(session.evolution.race.brains))
    finally:
        session.close()


def champions_frames(
    left: Path, right: Path, track_name: str = "costanera", seconds: float = 14.0, fps: int = 20
):
    """Dos campeones guardados, cada uno solo en la misma pista, largando a la vez."""
    exams = []
    for path in (left, right):
        champion = load_champion(path)
        exam = Exam(champion, champion.cfg, track_name)
        canvas = pygame.Surface((champion.cfg.window_width, champion.cfg.window_height))
        renderer = ExamRenderer(canvas, exam.track, replace(champion.cfg, track_name=track_name))
        exams.append((exam, renderer, canvas, f"Gen {champion.generation}"))
    cfg = exams[0][0].cfg
    every = round(1 / (fps * cfg.dt))
    for tick in range(round(seconds / cfg.dt) + 1):
        if tick % every == 0:
            views = []
            for exam, renderer, canvas, label in exams:
                renderer.draw(exam.race.cars, exam.hud(), exam.trail, show_checkpoints=False)
                view = track_view(canvas, exam.cfg)
                if exam.state() == CRASHED:  # el anillo del examen, más grande: la toma se achica
                    center = (exam.race.cars.x[0], exam.race.cars.y[0])
                    pygame.draw.circle(view, theme.ALERT, center, *CRASH_RING)
                draw_chip(view, label)
                views.append(view)
            yield side_by_side(*views)
        for exam, *_ in exams:
            exam.tick()


def preview_image(cfg: Config, generation: int = 12, seconds: float = 4.0) -> pygame.Surface:
    """La pista con una generación que ya maneja y, al lado, qué es y quién lo hizo."""
    track = Track.from_name(cfg.track_name, cfg)
    race = evolve(cfg, generation - 1).race
    for _ in range(round(seconds / cfg.dt)):
        race.step()
    canvas = pygame.Surface((cfg.window_width, cfg.window_height))
    leader = race.leader
    with mown(LAWN):
        RaceRenderer(canvas, track, cfg).draw_scene(
            race.cars, leader, race.readings[leader], False, True
        )
    view = track_view(canvas, cfg)
    # El pasto sigue a la derecha de la pista, con las mismas franjas, y ahí va el texto.
    full_width = round(PREVIEW_SIZE[0] * view.get_height() / PREVIEW_SIZE[1])
    lawn = pygame.Surface((full_width, view.get_height()))
    for x in range(0, full_width, STRIPE_WIDTH):
        lawn.fill(LAWN[x // STRIPE_WIDTH % 2], (x, 0, STRIPE_WIDTH, view.get_height()))
    lawn.blit(view, (0, 0))
    image = pygame.transform.smoothscale(lawn, PREVIEW_SIZE)
    height = PREVIEW_SIZE[1]
    width = round(view.get_width() * height / view.get_height())
    lines = [
        (theme.font(size).render(text, True, ink), gap) for text, size, ink, gap in PREVIEW_TEXT
    ]
    y = (height - sum(line.get_height() + gap for line, gap in lines)) // 2
    for line, gap in lines:
        image.blit(line, (width + PREVIEW_MARGIN, y + gap))
        y += gap + line.get_height()
    return image


def save_last(frames: Iterator[pygame.Surface], path: Path) -> None:
    """Corre todos los cuadros y guarda solo el último, como PNG."""
    last = None
    for last in frames:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(last, str(path))


# --- El programa ---------------------------------------------------------------------------

TAKES = ("hero", "training", "champions", "preview")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Graba los GIF y el video del README (etapa 6).")
    parser.add_argument("takes", nargs="*", help=f"qué tomas: {', '.join(TAKES)} (todas, si no)")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="carpeta donde guardarlas")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="CAMPO=VALOR",
        help="cambiar una perilla de Config, por ejemplo --set seed=1",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    takes = args.takes or list(TAKES)
    try:
        unknown = [take for take in takes if take not in TAKES]
        if unknown:
            raise ValueError(f"no hay una toma {unknown[0]!r}. Las que hay: {', '.join(TAKES)}")
        cfg = Config.with_overrides(args.set)
    except ValueError as error:
        raise SystemExit(f"No pude arrancar: {error}") from None
    ffmpeg = find_ffmpeg() if set(takes) != {"preview"} else ""  # la foto no lo necesita
    pygame.init()
    try:
        for take in takes:
            start = time.perf_counter()
            if take == "preview":
                path = args.out / PREVIEW
                path.parent.mkdir(parents=True, exist_ok=True)
                pygame.image.save(preview_image(cfg), str(path))
                count = 1
            elif take == "hero":
                path = args.out / HERO.name
                count = write(hero_frames(cfg), path, HERO, ffmpeg)
            elif take == "training":
                path = args.out / TRAINING.name
                count = write(training_frames(cfg), path, TRAINING, ffmpeg)
            else:
                pair = (CHAMPIONS / "parque-gen29.npz", CHAMPIONS / "parque-gen17.npz")
                path = args.out / CHAMPIONS_TAKE.name
                count = write(champions_frames(*pair), path, CHAMPIONS_TAKE, ffmpeg)
                still = args.out / "champions-costanera.png"
                save_last(champions_frames(*pair, seconds=45.0, fps=1), still)
                print(f"Y el final de la tanda, quieto, en {still}")
            took = time.perf_counter() - start
            kb = path.stat().st_size / 1024
            print(f"{path}: {count} cuadros, {kb:,.0f} KB, en {took:.0f} s")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
