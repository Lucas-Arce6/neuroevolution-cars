"""Configuración de pytest para el Proyecto 1.

Que este archivo exista hace que pytest agregue esta carpeta al path: así los tests pueden hacer
`import autos`.
"""

import pytest


@pytest.fixture(autouse=True)
def run_in_a_scratch_folder(tmp_path, monkeypatch):
    """Cada test corre parado en su propia carpeta temporal.

    Los programas guardan en rutas relativas a donde se los corre (`checkpoints/p01/campeon.npz`,
    `runs/p01/`). Sin esto, un test que entrena sin `--save` pisaba el campeón de verdad con uno
    de prueba (20 autos, tandas de 2 segundos).
    """
    monkeypatch.chdir(tmp_path)
