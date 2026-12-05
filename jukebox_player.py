import queue
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd


def choose_next_segment(
    current: int,
    distances: np.ndarray,
    recent_segments: set[int],
    rng: np.random.Generator,
    top_k: int = 8,
    min_gap: int = 2,
) -> tuple[int, float]:
    """Choisit une cible de saut parmi les meilleurs candidats.

    Ce qu'on entend après un saut, c'est le DÉBUT de la cible juste après la
    FIN du segment courant. La cible doit donc ressembler à ce qui aurait dû
    suivre naturellement (current + 1), et non au segment courant lui-même.

    Renvoie (cible, distance de référence).
    """
    n_segments = distances.shape[0]
    natural_next = current + 1 if current + 1 < n_segments else None
    reference = natural_next if natural_next is not None else current

    all_indices = np.arange(n_segments)
    excluded = {current}
    if natural_next is not None:
        excluded.add(natural_next)  # le suivant naturel n'est pas un « saut »

    def pick(predicate):
        return np.array([int(i) for i in all_indices if predicate(int(i))], dtype=int)

    # Si les contraintes sont trop strictes, on les relâche progressivement.
    candidates = pick(
        lambda i: i not in excluded
        and abs(i - current) > min_gap
        and i not in recent_segments
    )
    if candidates.size == 0:
        candidates = pick(lambda i: i not in excluded and i not in recent_segments)
    if candidates.size == 0:
        candidates = pick(lambda i: i not in excluded)
    if candidates.size == 0:
        # Cas extrême : il ne reste que le suivant naturel (ou rien).
        return (natural_next if natural_next is not None else current), 0.0

    candidate_distances = distances[reference, candidates]
    order = np.argsort(candidate_distances)
    k = min(max(1, top_k), len(order))
    best_indices = candidates[order[:k]]
    best_distances = candidate_distances[order[:k]]

    # La pondération favorise les petites distances tout en gardant de la variété.
    temperature = max(float(np.std(best_distances)), 1e-3)
    weights = np.exp(-(best_distances - np.min(best_distances)) / temperature)
    weights /= weights.sum()
    chosen = int(rng.choice(best_indices, p=weights))
    return chosen, float(distances[reference, chosen])


# --------------------------------------------------------------------------
# Lecture
# --------------------------------------------------------------------------

class JukeboxPlayer:
    """Producteur (thread) -> file -> callback sounddevice."""

    def __init__(self, renderer, distances, sr, top_k, min_gap, history_size,
                 stay_min, stay_max, seed):
        self.renderer = renderer
        self.distances = distances
        self.sr = sr
        self.top_k = top_k
        self.min_gap = min_gap
        self.stay_min = max(0, int(stay_min))
        self.stay_max = max(self.stay_min, int(stay_max))
        self.rng = np.random.default_rng(seed)
        self.history: deque[int] = deque(maxlen=max(1, history_size))

        # Chaque élément est (bloc audio, message de log associé).
        self.blocks: queue.Queue[tuple[np.ndarray, str]] = queue.Queue(maxsize=3)
        self.stop_event = threading.Event()
        self._current_block: np.ndarray | None = None
        self._position = 0
        self.underruns = 0
        # Messages à afficher, avec l'instant (time.monotonic) où le son
        # correspondant devient audible. Rempli par le callback.
        self._pending_logs: deque[tuple[float, str]] = deque()
        self._stream_latency = 0.0

    # -- thread producteur : décide des sauts et prépare les blocs ----------
    def _put(self, block: np.ndarray, message: str) -> bool:
        while not self.stop_event.is_set():
            try:
                self.blocks.put((block, message), timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _draw_stay(self) -> int:
        """Tire la durée (en segments) de la prochaine pause entre deux sauts."""
        return int(self.rng.integers(self.stay_min, self.stay_max + 1))

    def _producer(self):
        n_segments = self.distances.shape[0]
        current = 0
        self.history.append(current)
        # Nombre de segments joués naturellement avant le prochain saut.
        stay_left = self._draw_stay()
        start_message = (
            f"Lecture lancée — segment {current + 1}/{n_segments}. Ctrl+C pour arrêter."
        )
        if not self._put(self.renderer.first_block(current), start_message):
            return

        while not self.stop_event.is_set():
            can_continue = current + 1 < n_segments
            if can_continue and stay_left > 0:
                # Moment de « pause » : le morceau continue sans sauter.
                stay_left -= 1
                target, info = current + 1, None
            else:
                stay_left = self._draw_stay()
                target, info = choose_next_segment(
                    current=current,
                    distances=self.distances,
                    recent_segments=set(self.history),
                    rng=self.rng,
                    top_k=self.top_k,
                    min_gap=self.min_gap,
                )

            block = self.renderer.next_block(current, target)
            if info is None:
                kind = (
                    "suite naturelle"
                    if self.renderer.is_contiguous(current, target)
                    else "suite avec fondu, segment écarté entre les deux"
                )
                message = f"Segment {current + 1} -> {target + 1} ({kind})"
            else:
                message = (
                    f"Segment {current + 1} -> {target + 1} "
                    f"(saut, distance={info:.3f})"
                )
            # Le message n'est PAS affiché ici : il voyage avec le bloc et
            # sera affiché au moment où ce bloc est réellement joué.
            if not self._put(block, message):
                return

            current = target
            self.history.append(current)

    # -- callback temps réel : ne fait que copier des échantillons ----------
    def _callback(self, outdata, frames, time_info, status):
        filled = 0
        while filled < frames:
            if self._current_block is None or self._position >= len(self._current_block):
                try:
                    self._current_block, message = self.blocks.get_nowait()
                    self._position = 0
                    # La frontière de battement se trouve `fade` échantillons
                    # après le début du bloc ; le son sort après la latence
                    # du flux (sortie du buffer en cours + carte son).
                    delay = (filled + self.renderer.fade_samples) / self.sr
                    delay += self._stream_latency
                    self._pending_logs.append((time.monotonic() + delay, message))
                except queue.Empty:
                    outdata[filled:] = 0.0
                    self.underruns += 1
                    return
            block = self._current_block
            n = min(frames - filled, len(block) - self._position)
            outdata[filled:filled + n] = block[self._position:self._position + n]
            filled += n
            self._position += n
        np.clip(outdata, -1.0, 1.0, out=outdata)

    def _flush_logs(self):
        """Affiche les messages dont le son est devenu audible."""
        now = time.monotonic()
        while self._pending_logs and self._pending_logs[0][0] <= now:
            _, message = self._pending_logs.popleft()
            print(message)

    def run(self):
        producer = threading.Thread(target=self._producer, daemon=True)
        producer.start()

        # On attend que le premier bloc soit prêt pour éviter un départ en trou.
        while self.blocks.empty() and producer.is_alive():
            time.sleep(0.01)

        try:
            with sd.OutputStream(
                samplerate=self.sr,
                channels=self.renderer.channels,
                dtype="float32",
                latency="high",
                callback=self._callback,
            ) as stream:
                self._stream_latency = float(stream.latency)
                while producer.is_alive():
                    self._flush_logs()
                    time.sleep(0.02)
        finally:
            self.stop_event.set()
            producer.join(timeout=1.0)
            if self.underruns:
                print(f"({self.underruns} sous-alimentation(s) du flux audio détectée(s))")