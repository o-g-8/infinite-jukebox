import numpy as np
import pytest

from renderer import BlockRenderer, equal_power_crossfade

SR = 1000
# (segment précédent, segment cible), indices à partir de 0
NATURAL = [(0, 1), (3, 4), (6, 7)]
JUMPS = [(0, 5), (6, 2), (7, 0), (2, 2)]
ALL_TRANSITIONS = NATURAL + JUMPS


# --------------------------------------------------------------------------
# Durée du fondu
# --------------------------------------------------------------------------

def test_le_fondu_a_la_duree_demandee(ramp_audio, segments):
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=100, sr=SR)
    assert r.fade_samples == 100


def test_le_fondu_est_plafonne_au_quart_du_plus_court_segment(ramp_audio, segments):
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=5000, sr=SR)
    assert r.fade_samples == 250  # 1000 // 4


def test_le_plus_court_segment_fixe_le_plafond(ramp_audio):
    segments = [(1000, 2000), (2000, 2400), (2400, 3400)]  # le plus court : 400
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=500, sr=SR)
    assert r.fade_samples == 100  # 400 // 4


@pytest.mark.parametrize("requested", [0, -50])
def test_pas_de_fondu_si_la_demande_est_nulle_ou_negative(ramp_audio, segments, requested):
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=requested, sr=SR)
    assert r.fade_samples == 0


# --------------------------------------------------------------------------
# Propriétés des blocs
# --------------------------------------------------------------------------

@pytest.mark.parametrize("previous,target", ALL_TRANSITIONS)
def test_un_bloc_a_exactement_la_duree_de_son_segment(renderer, segments, previous, target):
    start, end = segments[target]
    assert len(renderer.next_block(previous, target)) == end - start


@pytest.mark.parametrize("previous,target", ALL_TRANSITIONS)
def test_le_temps_fort_est_toujours_a_la_position_fade(renderer, segments, previous, target):
    # Dans l'audio « rampe », la valeur d'un échantillon est sa position source.
    block = renderer.next_block(previous, target)
    assert block[renderer.fade_samples, 0] == segments[target][0]


@pytest.mark.parametrize("previous,target", NATURAL)
def test_suite_naturelle_sans_fondu(renderer, segments, previous, target):
    start, end = segments[target]
    fade = renderer.fade_samples
    block = renderer.next_block(previous, target)
    assert np.array_equal(block[:, 0], np.arange(start - fade, end - fade))


@pytest.mark.parametrize("previous,target", JUMPS)
def test_le_corps_d_un_saut_est_la_source_non_modifiee(renderer, segments, previous, target):
    start, end = segments[target]
    fade = renderer.fade_samples
    block = renderer.next_block(previous, target)
    assert np.array_equal(block[fade:, 0], np.arange(start, end - fade))


@pytest.mark.parametrize("previous,target", JUMPS)
def test_le_fondu_melange_la_queue_et_la_tete(renderer, ramp_audio, segments, previous, target):
    fade = renderer.fade_samples
    previous_end = segments[previous][1]
    start = segments[target][0]
    tail = ramp_audio[previous_end - fade:previous_end][:, None]
    head = ramp_audio[start - fade:start][:, None]
    block = renderer.next_block(previous, target)
    assert np.allclose(block[:fade], equal_power_crossfade(tail, head))


def test_enchainement_naturel_sans_trou_ni_repetition(renderer, segments):
    fade = renderer.fade_samples
    blocks = [renderer.first_block(0)] + [renderer.next_block(i, i + 1) for i in range(3)]
    played = np.concatenate(blocks)[:, 0]
    assert np.array_equal(played, np.arange(0, segments[3][1] - fade))


def test_apres_un_saut_le_bloc_suivant_reprend_la_ou_le_precedent_s_est_arrete(renderer, segments):
    fade = renderer.fade_samples
    jump = renderer.next_block(0, 5)
    natural = renderer.next_block(5, 6)
    assert jump[-1, 0] == segments[5][1] - fade - 1
    assert natural[0, 0] == segments[5][1] - fade


# --------------------------------------------------------------------------
# Premier bloc
# --------------------------------------------------------------------------

def test_premier_bloc_avec_introduction(renderer, segments):
    block = renderer.first_block(0)
    fade = renderer.fade_samples
    assert block[0, 0] == 0                                   # tout début du fichier
    assert len(block) == segments[0][1] - fade


def test_premier_bloc_sans_introduction(ramp_audio, segments):
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=100, sr=SR, include_intro=False)
    block = r.first_block(0)
    assert block[0, 0] == segments[0][0]
    assert len(block) == (segments[0][1] - segments[0][0]) - r.fade_samples


# --------------------------------------------------------------------------
# Cas limites
# --------------------------------------------------------------------------

def test_marge_de_silence_avant_le_debut_du_fichier():
    audio = np.arange(4100, dtype=np.float32) + 1.0           # jamais nul
    segments = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]
    r = BlockRenderer(audio, segments, crossfade_ms=100, sr=SR)
    fade = r.fade_samples
    block = r.next_block(2, 0)                                # la « tête » précède le fichier
    tail = audio[3000 - fade:3000][:, None]
    silence = np.zeros_like(tail)
    assert np.allclose(block[:fade], equal_power_crossfade(tail, silence))


def test_trou_entre_segments_le_fondu_est_applique(ramp_audio):
    segments = [(1000, 2000), (2100, 3000), (3000, 4000)]     # 100 échantillons écartés
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=100, sr=SR)
    assert r.is_contiguous(0, 1) is False
    assert r.is_contiguous(1, 2) is True
    block = r.next_block(0, 1)
    assert len(block) == 900
    assert block[r.fade_samples, 0] == 2100


def test_is_contiguous(renderer):
    assert renderer.is_contiguous(0, 1)
    assert not renderer.is_contiguous(0, 2)
    assert not renderer.is_contiguous(3, 2)


def test_sans_fondu_le_segment_est_joue_en_entier(ramp_audio, segments):
    r = BlockRenderer(ramp_audio, segments, crossfade_ms=0, sr=SR)
    assert np.array_equal(r.next_block(0, 5)[:, 0], np.arange(6000, 7000))
    assert np.array_equal(r.first_block(0)[:, 0], np.arange(0, 2000))


def test_stereo_les_deux_canaux_sont_conserves(ramp_audio, segments):
    stereo = np.stack([ramp_audio, -ramp_audio])              # forme (canaux, échantillons)
    r = BlockRenderer(stereo, segments, crossfade_ms=100, sr=SR)
    block = r.next_block(0, 1)
    assert r.channels == 2
    assert block.shape == (1000, 2)
    assert np.array_equal(block[:, 1], -block[:, 0])


def test_mono_donne_une_seule_colonne(renderer):
    block = renderer.next_block(0, 1)
    assert renderer.channels == 1
    assert block.shape == (1000, 1)
    assert block.dtype == np.float32


# --------------------------------------------------------------------------
# Fondu à puissance constante
# --------------------------------------------------------------------------

def test_le_fondu_commence_sur_la_queue_et_finit_sur_la_tete():
    n = 1000
    tail = np.ones((n, 1), dtype=np.float32)
    head = np.full((n, 1), 5.0, dtype=np.float32)
    out = equal_power_crossfade(tail, head)
    assert abs(out[0, 0] - 1.0) < 0.01
    assert abs(out[-1, 0] - 5.0) < 0.01


def test_la_puissance_des_poids_est_constante():
    n = 500
    ones = np.ones((n, 1), dtype=np.float32)
    zeros = np.zeros_like(ones)
    weight_tail = equal_power_crossfade(ones, zeros)
    weight_head = equal_power_crossfade(zeros, ones)
    assert np.allclose(weight_tail ** 2 + weight_head ** 2, 1.0, atol=1e-5)


def test_la_queue_s_eteint_et_la_tete_monte():
    n = 200
    ones = np.ones((n, 1), dtype=np.float32)
    zeros = np.zeros_like(ones)
    assert np.all(np.diff(equal_power_crossfade(ones, zeros)[:, 0]) < 0)
    assert np.all(np.diff(equal_power_crossfade(zeros, ones)[:, 0]) > 0)


def test_le_fondu_conserve_la_forme_stereo():
    tail = np.ones((50, 2), dtype=np.float32)
    head = np.zeros((50, 2), dtype=np.float32)
    assert equal_power_crossfade(tail, head).shape == (50, 2)