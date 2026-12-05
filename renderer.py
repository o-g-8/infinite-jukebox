from __future__ import annotations

import numpy as np


def equal_power_crossfade(tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    """Fondu à puissance constante entre deux blocs (échantillons, canaux)."""
    n = tail.shape[0]
    t = ((np.arange(n, dtype=np.float32) + 0.5) / n)[:, None]
    return tail * np.cos(t * np.pi / 2.0) + head * np.sin(t * np.pi / 2.0)


class BlockRenderer:
    """Fabrique l'audio de chaque segment, fondu terminé sur la frontière.

    Le fondu se fait ENTIÈREMENT AVANT la frontière de battement : on mélange
    la fin de l'ancien segment avec la fin de ce qui précède la cible, puis le
    corps de la cible démarre pile sur son temps fort, à volume plein.
    Ainsi, un seul temps fort est audible : celui de la cible. (Un fondu
    centré sur la frontière ferait entendre le temps fort de l'ancien
    segment ET celui de la cible en même temps.)

    Le bloc d'un segment t a exactement la durée du segment (e_t - s_t), ce
    qui conserve la grille rythmique. Invariant : après chaque bloc, le flux a
    joué la source jusqu'à (fin du segment - F), F étant la durée du fondu.
      - saut    : fondu(audio[e_prev - F : e_prev], audio[s_t - F : s_t])
                  puis audio[s_t : e_t - F] ;
      - naturel : audio[s_t - F : e_t - F], sans fondu (déjà continu).
    """

    def __init__(self, audio_playback: np.ndarray, segments, crossfade_ms: int, sr: int,
                 include_intro: bool = True):
        self.include_intro = include_intro
        if audio_playback.ndim == 1:
            audio_playback = audio_playback[np.newaxis, :]
        audio = np.ascontiguousarray(audio_playback.T, dtype=np.float32)  # (n, ch)

        shortest = min(end - start for start, end in segments)
        requested = int(sr * max(0, crossfade_ms) / 1000)
        self.fade = max(0, min(requested, shortest // 4))
        self.pad = self.fade

        self.segments = segments
        self.channels = audio.shape[1]
        # Marge de silence pour pouvoir lire avant le début du fichier.
        self.audio = np.pad(audio, ((self.pad, self.pad), (0, 0)))

    @property
    def fade_samples(self) -> int:
        return self.fade

    def _slice(self, a: int, b: int) -> np.ndarray:
        return self.audio[self.pad + a: self.pad + b]

    def first_block(self, target: int) -> np.ndarray:
        start, end = self.segments[target]
        # Si on joue le premier segment, on démarre au tout début du fichier
        # (l'introduction avant le premier battement est conservée).
        if self.include_intro and target == 0:
            start = 0
        return self._slice(start, end - self.fade)

    def is_contiguous(self, previous: int, target: int) -> bool:
        """Vrai si `target` prolonge exactement `previous` dans le fichier.

        On ne peut pas se fier aux indices (previous + 1) : des segments
        trop courts ont pu être écartés, laissant un trou entre deux voisins.
        """
        return self.segments[target][0] == self.segments[previous][1]

    def next_block(self, previous: int, target: int) -> np.ndarray:
        start, end = self.segments[target]
        fade = self.fade

        if fade == 0:
            return self._slice(start, end)
        if self.is_contiguous(previous, target):
            return self._slice(start - fade, end - fade)

        prev_end = self.segments[previous][1]
        tail = self._slice(prev_end - fade, prev_end)
        head = self._slice(start - fade, start)
        crossfaded = equal_power_crossfade(tail, head)
        body = self._slice(start, end - fade)
        return np.concatenate([crossfaded, body], axis=0)