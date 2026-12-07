r"""Arma la demo web con pygbag: junta solo lo que corre en el navegador y lo empaqueta.

pygbag empaqueta la carpeta entera donde está main.py. La del proyecto tiene tests, GIFs y
documentos que el navegador no usa (y que harían más lenta la descarga), así que primero se
arma una carpeta aparte con lo justo: el paquete `autos` (con su fuente), `train.py` (la
clase Train) y `web/main.py`. Después pygbag la convierte en una página: `build/web/`, con un
index.html y un .apk (un zip con el código) que se suben tal cual a cualquier hosting estático.

Correr desde la carpeta neural_networks, con el entorno .venv activado:
    python proyectos/p01_autos/web/build.py           # arma proyectos/p01_autos/build/web
    python proyectos/p01_autos/web/build.py --serve   # la arma y la sirve en localhost:8000
La primera vez pygbag baja su motor (Python compilado a WebAssembly) y lo guarda en caché.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent  # proyectos/p01_autos
BUILD = PROJECT / "build"  # fuera de git
APP = BUILD / "autos-web"  # la carpeta que empaqueta pygbag (su nombre es el del .apk)
TITLE = "Neuroevolution cars"


def stage(into: Path = APP) -> list[str]:
    """Copia a `into` lo que necesita el navegador. Devuelve las rutas copiadas.

    Lo de antes se borra (lo que se sacó del proyecto no tiene que quedar en la página),
    salvo `build/`, donde pygbag deja la página armada y su caché de lo que bajó de internet.
    Por las dudas, solo vacía una carpeta que ya es una demo armada (tiene main.py) o que
    está dentro de build/: nunca otra carpeta por error.
    """
    mine = into.resolve().is_relative_to(BUILD.resolve()) or (into / "main.py").is_file()
    if into.exists() and any(into.iterdir()) and not mine:
        raise ValueError(f"{into} no es una demo armada: no la vacío")
    for old in into.glob("*") if into.exists() else []:
        if old.name == "build":
            continue
        if old.is_dir():
            shutil.rmtree(old)
        else:
            old.unlink()
    sources = [p for p in (PROJECT / "autos").rglob("*") if p.is_file()]
    sources = [p for p in sources if "__pycache__" not in p.parts]
    sources.append(PROJECT / "train.py")
    copied = []
    for source in sources:
        relative = source.relative_to(PROJECT)
        (into / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, into / relative)
        copied.append(relative.as_posix())
    shutil.copy2(PROJECT / "web" / "main.py", into / "main.py")
    copied.append("main.py")
    return sorted(copied)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Arma la demo web con pygbag.")
    parser.add_argument("--serve", action="store_true", help="servirla en localhost:8000")
    args = parser.parse_args(argv)
    copied = stage()
    print(f"Junté {len(copied)} archivos en {APP}")
    # --ume_block 0: arranca sola, sin esperar un clic (pygbag lo pide por si hay sonido; acá
    # no hay).
    command = [sys.executable, "-m", "pygbag", "--title", TITLE, "--ume_block", "0"]
    command += [] if args.serve else ["--build"]
    subprocess.run([*command, str(APP)], check=True)
    if not args.serve:
        print(f"Lista en {APP / 'build' / 'web'}")


if __name__ == "__main__":
    main()
