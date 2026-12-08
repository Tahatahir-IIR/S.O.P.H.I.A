"""
Echo check: does Sophia's own voice, coming out of the speakers, get mistaken for you?

    py -3.10 -m tools.echo_check            (plays ~8 s of speech at the current volume; stay quiet)

It plays speech through the speakers exactly the way Sophia does, records the microphone at the same time,
and runs the same gate her ears use (core.stt.EchoGate). Then it mixes a second voice into the recording at
several loudness levels to see how loud you must be to cut in.
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from core.stt import EchoGate  # noqa: E402
from core.tts import PlaybackRef  # noqa: E402

BLOCK = int(0.05 * config.SAMPLE_RATE)


def loopback(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Play `audio` and record the mic. Returns (mic rms per 50 ms block, her playback level seen at each block)."""
    ref = PlaybackRef()
    mic_rms, ref_level = [], []
    done = threading.Event()

    def record():
        with sd.InputStream(samplerate=config.SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK,
                            device=config.MIC_DEVICE) as stream:
            while not done.is_set() or len(mic_rms) < tail_until[0]:
                data, _ = stream.read(BLOCK)
                mic_rms.append(float(np.sqrt(np.mean(data[:, 0] ** 2))))
                ref_level.append(ref.level())
    tail_until = [10 ** 9]
    t = threading.Thread(target=record, daemon=True)
    t.start()
    time.sleep(1.0)                                     # room noise before she starts
    ref.start(audio, sr)
    block = int(sr * 0.05)
    with sd.OutputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block) as out:
        for i in range(0, len(audio), block):
            out.write(audio[i:i + block])
    time.sleep(1.2)                                     # the tail after she stops
    tail_until[0] = len(mic_rms)
    done.set()
    t.join(3)
    return np.array(mic_rms), np.array(ref_level)


def run_gate(mic: np.ndarray, ref: np.ndarray, floor: float) -> list[int]:
    """Block indexes where the ears would decide 'he is speaking' (same rule as Listener.record_utterance)."""
    gate, over, starts, cooldown = EchoGate(), 0, [], 0
    for i, (rms, r) in enumerate(zip(mic, ref)):
        thr = gate.threshold(float(rms), float(r), floor)
        loud = thr is not None and rms > thr
        over = over + 1 if loud else 0
        if cooldown:
            cooldown -= 1
            continue
        if loud and (r <= 1e-4 or over >= 3):
            starts.append(i)
            cooldown = 20                               # one capture, then listen again a second later
    return starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default=str(ROOT / "outputs" / "voice_samples" / "english_options" / "01_pocket_jane.wav"))
    args = ap.parse_args()
    audio, sr = sf.read(args.wav, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio[:int(sr * 8)]
    print(f"Playing {len(audio) / sr:.0f} s of speech through the speakers. Please stay quiet...", flush=True)
    mic, ref = loopback(audio, sr)

    noise = float(np.median(mic[:15]))
    floor = max(config.VAD_START_RMS, noise * 3.5)
    playing = ref > 1e-4
    echo = mic[playing]
    print(f"\nroom noise {noise:.4f} | normal speech threshold {floor:.4f}")
    print(f"her voice in the mic: median {np.median(echo):.4f}, loudest {echo.max():.4f} "
          f"({'louder than' if np.percentile(echo, 90) > floor else 'below'} the normal threshold)")
    old = int(np.sum(mic[playing] > floor))
    print(f"without the gate: {old} of {int(playing.sum())} blocks of her own voice would have counted as speech")

    starts = run_gate(mic, ref, floor)
    false_starts = [i for i in starts if playing[i]]
    print(f"with the gate   : {len(false_starts)} false interruptions from her own voice "
          f"(learned echo strength {EchoGate.MARGIN:.1f}x margin)")

    # a second voice mixed in halfway, at several levels relative to her echo
    k = np.flatnonzero(playing)
    onset = int(k[len(k) // 2])
    print("\nyou cutting in halfway (simulated by adding a voice to the recording):")
    loud_echo = float(np.percentile(echo, 90))
    for label, level in (("a quiet voice", floor * 1.5), ("a normal voice", floor * 4), ("as loud as her echo", loud_echo),
                         ("3x her echo", loud_echo * 3)):
        talker = np.zeros_like(mic)
        talker[onset:onset + 30] = level
        mixed = np.sqrt(mic ** 2 + talker ** 2)
        hit = [i for i in run_gate(mixed, ref, floor) if onset <= i < onset + 30]
        print(f"  {label:20} → " + (f"heard after {(hit[0] - onset) * 0.05 + 0.05:.2f} s" if hit else "not heard"))
    return mic, ref


if __name__ == "__main__":
    main()
