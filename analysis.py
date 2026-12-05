from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
from scipy.spatial.distance import cdist

ANALYSIS_SR = 22050
HOP_LENGTH = 512
N_MFCC = 20
N_FFT = 2048


def load_audio(path: Path, analysis_sr: int = ANALYSIS_SR):
    """Charge l'audio à sa fréquence d'origine pour la lecture.

    L'analyse n'ayant pas besoin d'une grande qualité,
    elle travaille sur une copie mono rééchantillonnée à `analysis_sr`.

    Renvoie : audio_playback (1 ou 2 canaux, fréquence native), playback_sr,
    audio_mono (pour l'analyse), analysis_sr.
    """
    audio, native_sr = librosa.load(path, sr=None, mono=False)

    if audio.ndim == 1:
        playback_audio = audio
        mono_native = audio
    else:
        # Plus de 2 canaux : on passe en mono.
        if audio.shape[0] > 2:
            playback_audio = librosa.to_mono(audio)
            mono_native = playback_audio
        # Stéréo (2 canaux) : on garde les deux canaux pour la lecture.
        else:
            playback_audio = audio
            mono_native = librosa.to_mono(audio)

    if mono_native.size == 0:
        raise ValueError("Le fichier audio est vide ou n'a pas pu être décodé.")

    if native_sr != analysis_sr:
        mono_analysis = librosa.resample(
            mono_native, orig_sr=native_sr, target_sr=analysis_sr
        )
    else:
        mono_analysis = mono_native

    return (
        playback_audio.astype(np.float32),
        int(native_sr),
        mono_analysis.astype(np.float32),
        analysis_sr,
    )


def rescale_segments(
    segments: list[tuple[int, int]], from_sr: int, to_sr: int, to_length: int
) -> list[tuple[int, int]]:
    """Convertit des positions en échantillons d'une fréquence à une autre.

    La même fonction s'applique aux deux bornes : si la fin d'un segment est
    égale au début du suivant avant conversion, elles restent égales après.
    """
    ratio = to_sr / from_sr
    return [
        (min(round(start * ratio), to_length),
         min(round(end * ratio), to_length))
        for start, end in segments
    ]


def detect_beats(y: np.ndarray, sr: int):
    """Détecte les battements et renvoie le tempo estimé et leurs positions en samples."""
    tempo, beat_frames = librosa.beat.beat_track(
        y=y,
        sr=sr,
        hop_length=HOP_LENGTH,
        trim=True,
    )
    tempo = np.asarray(tempo, dtype=float).reshape(-1)
    tempo = tempo[0] if tempo.size else 0.0
    beat_frames = np.asarray(beat_frames, dtype=int)
    beat_samples = librosa.frames_to_samples(beat_frames, hop_length=HOP_LENGTH)
    beat_samples = np.unique(np.clip(beat_samples, 0, len(y) - 1))

    if len(beat_samples) < 2:
        raise ValueError(
            "Librosa n'a pas détecté assez de battements. "
            "Essaie un fichier plus long ou un morceau au rythme plus marqué."
        )

    return tempo, beat_samples


def refine_beats(
    y: np.ndarray,
    sr: int,
    beat_samples: np.ndarray,
    window_ms: float = 40.0,
    preroll_ms: float = 8.0,
    hop: int = 128,
) -> np.ndarray:
    """Cale chaque battement sur l'attaque la plus proche.

    Librosa place les battements sur une grille de ~23 ms (hop de 512), donc
    la vraie attaque peut tomber un peu avant ou après. On cherche le pic de
    l'enveloppe d'onset avec un hop fin, puis on recule de quelques ms pour
    couper juste AVANT le transitoire.
    """
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    radius = max(1, int(sr * window_ms / 1000.0 / hop))
    preroll = int(sr * preroll_ms / 1000.0)

    refined = []
    for beat in beat_samples:
        frame = int(beat // hop)
        low = max(0, frame - radius)
        high = min(len(env), frame + radius + 1)
        if high <= low:
            refined.append(int(beat))
            continue
        peak = low + int(np.argmax(env[low:high]))
        refined.append(int(np.clip(peak * hop - preroll, 0, len(y) - 1)))
    
    return np.unique(np.asarray(refined, dtype=int))


def make_segments(
    beat_samples: np.ndarray,
    audio_length: int,
    beats_per_segment: int = 4,
    minimum_duration_s: float = 0.35,
    sr: int = 22050,
):
    """Construit des segments alignés sur des groupes de battements complets.

    Les segments sont contigus : la fin de l'un est le début du suivant.
    """
    if beats_per_segment < 1:
        raise ValueError("beats_per_segment doit être supérieur ou égal à 1.")
    segments = []
    for i in range(0, len(beat_samples) - beats_per_segment, beats_per_segment):
        start = int(beat_samples[i])
        end = int(beat_samples[i + beats_per_segment])
        end = min(end, audio_length)

        if end > start and (end - start) / sr >= minimum_duration_s:
            segments.append((start, end))

    if len(segments) < 3:
        raise ValueError(
            f"Seulement {len(segments)} segments complets ont été trouvés. "
            "Il en faut au moins 3 pour chercher des passages alternatifs. "
            "Essaie --beats-per-segment 2 ou un morceau plus long."
        )

    return segments


def summarize_segment(segment: np.ndarray, sr: int):
    """Décrit un segment avec MFCC (moyenne + dispersion) et chroma moyen."""
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    mfcc_summary = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])

    chroma = librosa.feature.chroma_stft(
        y=segment,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    chroma_summary = np.mean(chroma, axis=1)

    return mfcc_summary, chroma_summary


def standardize(features: np.ndarray) -> np.ndarray:
    """Standardise chaque dimension pour limiter les écarts d'échelle."""
    center = np.mean(features, axis=0, keepdims=True)
    scale = np.std(features, axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    return (features - center) / scale


def plot_matrix(matrix: np.ndarray, label: str, title: str):
    """Affiche une matrice de distances (import paresseux de matplotlib)."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, cmap="viridis", interpolation="nearest")
    plt.colorbar(label=label)
    plt.title(title)
    plt.xlabel("Segment")
    plt.ylabel("Segment")
    plt.tight_layout()


def build_distance_matrix(
    audio_mono: np.ndarray,
    sample_segments: list[tuple[int, int]],
    sr: int,
    mfcc_weight: float = 0.65,
    show_plots: bool = False,
):
    """Calcule les distances entre segments à partir des MFCC et du chroma."""
    summaries_mfcc = []
    summaries_chroma = []

    print("Analyse des caractéristiques audio...")
    for number, (segment_start, segment_end) in enumerate(sample_segments, start=1):
        audio_segment = audio_mono[segment_start:segment_end]
        mfcc_features, chroma_features = summarize_segment(audio_segment, sr)
        summaries_mfcc.append(mfcc_features)
        summaries_chroma.append(chroma_features)

        if number % 25 == 0:
            print(f"  {number}/{len(sample_segments)} segments analysés")

    mfcc_matrix = standardize(np.asarray(summaries_mfcc, dtype=np.float32))
    chroma_matrix = standardize(np.asarray(summaries_chroma, dtype=np.float32))

    # Distance RMS : comparable entre des groupes de tailles différentes.
    mfcc_distances = cdist(mfcc_matrix, mfcc_matrix, metric="euclidean")
    mfcc_distances /= np.sqrt(mfcc_matrix.shape[1])

    chroma_distances = cdist(chroma_matrix, chroma_matrix, metric="euclidean")
    chroma_distances /= np.sqrt(chroma_matrix.shape[1])

    chroma_weight = 1.0 - mfcc_weight
    distances = mfcc_weight * mfcc_distances + chroma_weight * chroma_distances
    np.fill_diagonal(distances, 0.0)

    if show_plots:
        import matplotlib.pyplot as plt

        plot_matrix(mfcc_distances, "Distance MFCC",
                    "Matrice de distances MFCC entre segments")
        plot_matrix(distances, "Distance combinée MFCC + Chroma",
                    "Matrice de distances combinées entre segments")
        plt.show()

    return distances
