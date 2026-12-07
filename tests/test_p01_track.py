"""Tests de la pista: forma de los circuitos, choques contra el borde y progreso."""

import math

import numpy as np
import pytest

from autos.config import Config
from autos.track import Track
from autos.tracks import TRACKS

CFG = Config()


@pytest.fixture(scope="module", params=sorted(TRACKS))
def track(request):
    """Cada test que usa `track` corre una vez por circuito de TRACKS."""
    return Track.from_name(request.param, CFG)


@pytest.fixture(scope="module")
def circle():
    """Una pista circular de radio 200 alrededor de (470, 400), recorrida en sentido horario."""
    angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)  # muchos puntos: casi un círculo
    points = np.stack([470 + 200 * np.cos(angles), 400 + 200 * np.sin(angles)], axis=1)
    return Track.from_points(points, CFG)


# --- Forma de cada circuito ----------------------------------------------------------------


def test_samples_are_evenly_spaced(track):
    # np.roll(..., -1) pone cada punto al lado del siguiente: incluye el tramo último -> primero
    gaps = np.linalg.norm(np.roll(track.center, -1, axis=0) - track.center, axis=1)
    assert np.allclose(gaps, CFG.sample_spacing, rtol=0.05)


def test_walls_stay_half_width_from_center(track):
    # Si una pared se "pliega" en una curva muy cerrada, sus puntos quedan más cerca del centro.
    for wall in (track.left, track.right):
        assert np.allclose(track.distance_to_center(wall), CFG.track_width / 2, atol=1.0)


def test_separate_stretches_never_touch(track):
    c = track.center
    n = len(c)
    straight_line = np.linalg.norm(c[:, None] - c[None], axis=2)
    i = np.arange(n)
    steps = np.abs(i[:, None] - i[None])
    along_track = np.minimum(steps, n - steps) * CFG.sample_spacing
    far_along_track = along_track > 3 * CFG.track_width
    assert straight_line[far_along_track].min() >= 1.2 * CFG.track_width


def test_checkpoints_cover_the_lap(track):
    assert track.n_samples % CFG.checkpoint_every == 0  # también parejos al cruzar la largada
    assert len(track.checkpoints) == track.n_samples // CFG.checkpoint_every
    assert track.checkpoints[0] == 0
    assert np.all(np.diff(track.checkpoints) == CFG.checkpoint_every)


def test_gate_spans_wall_to_wall(track):
    gate = track.gate(1)
    assert np.linalg.norm(gate[0] - gate[1]) == pytest.approx(CFG.track_width)
    assert gate.mean(axis=0) == pytest.approx(track.center[track.checkpoints[1]])


def test_start_pose_points_along_the_track(track):
    x, y, heading = track.start_pose()
    assert (x, y) == pytest.approx(tuple(track.center[0]))
    assert (np.cos(heading), np.sin(heading)) == pytest.approx(tuple(track.tangent[0]))


# --- Asfalto o pasto -----------------------------------------------------------------------


def test_on_track_center_yes_just_past_the_wall_no(track):
    assert track.on_track(track.center).all()
    just_outside = CFG.track_width * 0.6  # 8 px más allá de cada pared
    assert not track.on_track(track.center + track.normal * just_outside).any()
    assert not track.on_track(track.center - track.normal * just_outside).any()


def test_distance_to_center_on_a_known_circle(circle):
    middle_of_circle = np.array([[470.0, 400.0]])
    assert circle.distance_to_center(middle_of_circle)[0] == pytest.approx(200, abs=1.5)
    assert not circle.on_track(middle_of_circle)[0]


def test_curvature_is_positive_when_turning_right(circle):
    # Sentido horario en pantalla = doblar siempre a la derecha. Curvatura = 1 / radio.
    assert np.allclose(circle.curvature, 1 / 200, rtol=0.05)


def test_left_wall_is_on_the_drivers_left(circle):
    # Girando a la derecha todo el tiempo, la pared izquierda es la de afuera del círculo.
    middle = np.array([470.0, 400.0])
    outer = np.linalg.norm(circle.left - middle, axis=1)
    inner = np.linalg.norm(circle.right - middle, axis=1)
    assert np.all(outer > inner)


# --- Progreso ------------------------------------------------------------------------------


def test_advance_follows_forward_and_backward_motion(track):
    at_start = np.array([0])
    assert track.advance(track.center[[5]], at_start)[0] == 5
    assert track.advance(track.center[[track.n_samples - 3]], at_start)[0] == -3
    almost_a_lap = np.array([track.n_samples - 2])
    assert track.advance(track.center[[1]], almost_a_lap)[0] == track.n_samples + 1


def test_advance_never_jumps_to_a_far_stretch(track):
    # Aunque el auto aparezca en otra parte de la pista, el progreso solo se mueve un poco.
    far_away = track.center[[track.n_samples // 2]]
    assert abs(track.advance(far_away, np.array([0]))[0]) <= track.search_window


def test_unknown_track_name_lists_the_options():
    with pytest.raises(ValueError, match="parque"):
        Track.from_name("monza", CFG)


# --- Pistas que no se pueden armar ---------------------------------------------------------


def pinched_points(waist: float) -> np.ndarray:
    """Un "maní": dos lóbulos y una cintura donde los tramos de arriba y abajo se acercan.

    Las curvas son suaves (las paredes no se pliegan), pero en la cintura los dos tramos
    quedan a 2 × waist de distancia.
    """
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return np.stack([470 + 300 * np.cos(a), 400 + (waist + 130 * np.cos(a) ** 2) * np.sin(a)], 1)


def test_too_wide_for_the_tightest_curve_is_rejected():
    with pytest.raises(ValueError, match="track_width"):
        Track.from_name("parque", Config(track_width=110))


def test_stretches_too_close_are_rejected():
    with pytest.raises(ValueError, match="se tocan"):
        Track.from_points(pinched_points(waist=40), CFG)  # tramos a 80 px con pista de 80
    Track.from_points(pinched_points(waist=50), CFG)  # a 100 px alcanza


# --- Choque mirando solo el tramo propio ---------------------------------------------------


def test_on_track_near_ignores_other_stretches(track):
    # Un punto en el medio de otro tramo: es asfalto, pero no el del auto que está en la largada.
    other_stretch = track.center[[track.n_samples // 2]][None]  # (1 auto, 1 punto, 2)
    assert track.on_track(other_stretch[0]).all()
    assert not track.on_track_near(other_stretch, np.array([0])).any()


def test_on_track_near_matches_global_on_own_stretch(track):
    idx = np.arange(0, track.n_samples, 7)
    offsets = np.array([-0.6, -0.45, 0.0, 0.45, 0.6]) * CFG.track_width
    points = track.center[idx][:, None] + track.normal[idx][:, None] * offsets[None, :, None]
    near = track.on_track_near(points, idx)
    everywhere = track.on_track(points.reshape(-1, 2)).reshape(near.shape)
    assert np.array_equal(near, everywhere)


def test_search_window_grows_with_finer_samples():
    fine = Config(sample_spacing=2.0)
    track = Track.from_name("parque", fine)
    assert track.search_window >= math.ceil(3 * fine.max_speed * fine.dt / fine.sample_spacing)
