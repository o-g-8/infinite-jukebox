"""Jukebox infini basé sur les MFCC et le chroma.

Usage :
    python main.py chemin/vers/morceau.mp3
    python main.py                      # si un seul fichier audio est présent
                                        # dans le dossier courant ou celui du script

Dépendances :
    pip install numpy scipy librosa sounddevice soundfile matplotlib

(matplotlib n'est nécessaire que pour l'option --plot.)

Principe de lecture :
    Les transitions sont mixées en numpy, avec un fondu à puissance constante
    se terminant pile sur la frontière de battement, puis envoyées à la carte son par un
    flux sounddevice en callback. Il n'y a donc ni fondu en escalier, ni
    timing basé sur time.sleep, et la grille rythmique n'est pas décalée.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import analysis
from jukebox_player import JukeboxPlayer
from renderer import BlockRenderer

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}


def find_default_audio() -> Path | None:
    """Cherche un unique fichier audio dans le dossier courant puis celui du script."""
    for folder in (Path.cwd(), Path(__file__).resolve().parent):
        found = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        if len(found) == 1:
            return found[0]
    return None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Jukebox infini : saute entre des segments musicaux similaires."
    )
    parser.add_argument(
        "audio", nargs="?", type=Path, default=None,
        help=(
            "Chemin du fichier audio (facultatif si un seul fichier audio est "
            "présent dans le dossier courant ou celui du script)."
        ),
    )
    parser.add_argument(
        "--beats-per-segment", type=int, default=4,
        help="Nombre de battements par segment (défaut : 4)",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Nombre de candidats similaires parmi lesquels choisir (défaut : 5)",
    )
    parser.add_argument(
        "--min-gap", type=int, default=2,
        help="Écarte les segments voisins dans l'ordre du morceau (défaut : 2)",
    )
    parser.add_argument(
        "--history", type=int, default=5,
        help="Nombre de segments récents à éviter (défaut : 5)",
    )
    parser.add_argument(
        "--crossfade-ms", type=int, default=80,
        help="Durée du fondu précédant la frontière, en ms (défaut : 80)",
    )
    parser.add_argument(
        "--stay-min", type=int, default=2,
        help="Nombre minimal de segments joués naturellement (sans saut) entre deux sauts (défaut : 2)"
  
    )
    parser.add_argument(
        "--stay-max", type=int, default=6,
        help="Nombre maximal de segments joués naturellement entre deux sauts (défaut : 6)"
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Affiche les matrices de distances (bloque jusqu'à fermeture des fenêtres)",
    )
    parser.add_argument(
        "--skip-intro", action="store_true",
        help="Skip jusqu'au premier battement",
    )
    parser.add_argument(
        "--no-snap", action="store_true",
        help="Désactive le recalage des battements sur les attaques",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Seed (défaut : 1234)")
    return parser.parse_args()


def main():
    print("Jukebox infini basé sur les MFCC et le chroma.")
    args = parse_args()
    if args.audio is None:
        args.audio = find_default_audio()
        if args.audio is None:
            raise SystemExit(
                "Aucun fichier audio fourni et aucun fichier audio unique trouvé "
                "dans le dossier courant ou celui du script."
            )
        print(f"Aucun fichier audio fourni. Utilisation de : {args.audio}")
    if not args.audio.is_file():
        raise SystemExit(f"Fichier introuvable : {args.audio}")
    if args.beats_per_segment < 1:
        raise SystemExit("--beats-per-segment doit être supérieur ou égal à 1.")
    if args.stay_min < 0 or args.stay_max < args.stay_min:
        raise SystemExit("Il faut 0 <= --stay-min <= --stay-max.")

    try:
        audio_playback, play_sr, audio_mono, analysis_sr = analysis.load_audio(args.audio)
        tempo, beat_samples = analysis.detect_beats(audio_mono, analysis_sr)
        if not args.no_snap:
            beat_samples = analysis.refine_beats(audio_mono, analysis_sr, beat_samples)
        sample_segments = analysis.make_segments(
            beat_samples=beat_samples,
            audio_length=audio_mono.size,
            beats_per_segment=args.beats_per_segment,
            sr=analysis_sr,
        )

        print(f"Fichier : {args.audio}")
        print(f"Fréquence de lecture : {play_sr} Hz (analyse à {analysis_sr} Hz)")
        print(f"Tempo estimé par Librosa : {tempo:.1f} BPM")
        print(f"Segments retenus : {len(sample_segments)}")

        distances = analysis.build_distance_matrix(
            audio_mono, sample_segments, analysis_sr, show_plots=args.plot
        )

        # Les segments ont été trouvés à 22 050 Hz : on les convertit à la
        # fréquence réelle du fichier pour la lecture.
        play_segments = analysis.rescale_segments(
            sample_segments, analysis_sr, play_sr, audio_playback.shape[-1]
        )
        renderer = BlockRenderer(
            audio_playback, play_segments, args.crossfade_ms, play_sr,
            include_intro=not args.skip_intro,
        )
        print(f"Fondu effectif : {1000 * renderer.fade_samples / play_sr:.0f} ms")
        player = JukeboxPlayer(
            renderer=renderer,
            distances=distances,
            sr=play_sr,
            top_k=args.top_k,
            min_gap=args.min_gap,
            history_size=args.history,
            stay_min=args.stay_min,
            stay_max=args.stay_max,
            seed=args.seed,
        )
        player.run()

    except KeyboardInterrupt:
        print("\nArrêt demandé.")


if __name__ == "__main__":
    main()