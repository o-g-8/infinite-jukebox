"""Fixtures partagées par les tests.

On travaille avec une fréquence factice de 1000 Hz et un audio « rampe » dont
chaque échantillon vaut sa propre position dans le fichier. On peut ainsi
savoir exactement d'où vient chaque échantillon d'un bloc, et repérer sans
ambiguïté un trou, une répétition ou un décalage.
"""

import numpy as np
import pytest

from renderer import BlockRenderer

SR = 1000          # fréquence factice (Hz)
FADE_MS = 100      # soit 100 échantillons à 1000 Hz
N_SEGMENTS = 8


@pytest.fixture
def segments():
    """8 segments contigus de 1000 échantillons : (1000, 2000), (2000, 3000), ..."""
    return [(1000 * (i + 1), 1000 * (i + 2)) for i in range(N_SEGMENTS)]


@pytest.fixture
def ramp_audio():
    """Audio mono dont chaque échantillon vaut sa position (exact en float32)."""
    return np.arange(10_000, dtype=np.float32)


@pytest.fixture
def renderer(ramp_audio, segments):
    return BlockRenderer(ramp_audio, segments, crossfade_ms=FADE_MS, sr=SR)