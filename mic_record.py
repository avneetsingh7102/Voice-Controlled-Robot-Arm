"""Standalone microphone recorder — runs as its OWN process.

Why a separate process: under the PyBullet GUI, macOS CoreAudio stops
delivering mic data to the main process (PyBullet owns the main-thread run loop
that CoreAudio needs serviced). A child process has its own run loop and no
PyBullet, so the mic works normally here.

Protocol (talks to voice.py over stdout/stdin):
  argv: mic_record.py <out_wav_path> <samplerate> [device_index]
  - device_index is optional; "-"/"None"/missing => auto-pick a real built-in mic
  - prints "READY <device name>" on stdout once the mic is actually capturing
  - records until EITHER a line arrives on stdin OR it is terminated
  - writes a mono int16 WAV to <out_wav_path>
  - prints "DONE <seconds> <mean_level>" on stdout, then exits
"""

import sys
import wave
import threading

import sounddevice as sd
import numpy as np

MAX_SECONDS = 30.0          # hard safety cap

# Virtual / loopback / conferencing devices that capture SILENCE for us. macOS
# (and Teams/Zoom especially) love to make one of these the default input, which
# is the classic "the mic suddenly stopped hearing me" bug. Never pick these.
_BAD = ("teams", "zoom", "blackhole", "soundflower", "loopback", "aggregate",
        "virtual", "vb-audio", "vb audio", "obs", "krisp", "wondershare",
        "wo mic", "voicemeeter", "ndi", "webex")
# Real, reliable built-in inputs we prefer.
_GOOD = ("macbook", "built-in", "built in", "imac", "mac mini", "mac studio",
         "studio display", "external microphone", "headset", "airpods")


def pick_input_device():
    """Return (index, name, samplerate) for the best real microphone, or
    (None, None, 48000) if there is none. Prefers built-in mics, avoids dead
    virtual devices (Teams/Zoom/etc.), and only falls back to a flaky source
    (e.g. a Continuity iPhone) if nothing better exists."""
    try:
        devs = sd.query_devices()
    except Exception:
        return None, None, 48000
    try:
        default_idx = sd.default.device[0]
    except Exception:
        default_idx = -1

    best = None  # (score, index, name, fs)
    for i, d in enumerate(devs):
        if d.get("max_input_channels", 0) <= 0:
            continue
        name = d.get("name", f"device {i}")
        low = name.lower()
        if any(b in low for b in _BAD):
            continue                       # never a usable mic for us
        score = 0
        if any(g in low for g in _GOOD):
            score += 50
        if "microphone" in low or "mic" in low:
            score += 5
        if "iphone" in low or "continuity" in low or "ipad" in low:
            score -= 20                    # works, but vanishes when phone leaves
        if i == default_idx:
            score += 3                     # mild tie-breaker toward the default
        fs = int(d.get("default_samplerate") or 48000)
        if best is None or score > best[0]:
            best = (score, i, name, fs)

    if best is None:
        return None, None, 48000
    return best[1], best[2], best[3]


def main():
    out_path = sys.argv[1]
    fs = int(sys.argv[2]) if len(sys.argv) > 2 else 48000

    device = None
    if len(sys.argv) > 3 and sys.argv[3] not in ("", "-", "None"):
        try:
            device = int(sys.argv[3])
        except ValueError:
            device = None
    if device is None:
        device, _name, native_fs = pick_input_device()
        if device is not None and (len(sys.argv) <= 2):
            fs = native_fs

    try:
        devname = sd.query_devices(
            device if device is not None else sd.default.device[0])["name"]
    except Exception:
        devname = "default"

    frames = []
    stop = threading.Event()

    def watch_stdin():
        try:
            sys.stdin.readline()    # parent writes a newline to say "stop"
        except Exception:
            pass
        stop.set()

    threading.Thread(target=watch_stdin, daemon=True).start()

    chunk = max(512, fs // 20)      # ~50ms blocks
    try:
        with sd.InputStream(device=device, samplerate=fs, channels=1,
                            dtype='int16') as s:
            # one read so we KNOW the device is delivering before we say READY
            data, _ = s.read(chunk)
            frames.append(data.copy())
            print(f"READY {devname}", flush=True)
            recorded = chunk
            while not stop.is_set() and recorded / fs < MAX_SECONDS:
                data, _ = s.read(chunk)
                frames.append(data.copy())
                recorded += chunk
    except Exception as e:
        print(f"ERROR {e}", flush=True)
        # still write whatever we have
    audio = (np.concatenate(frames) if frames
             else np.zeros((0, 1), dtype='int16'))
    with wave.open(out_path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(audio.tobytes())
    secs = len(audio) / fs if fs else 0.0
    level = float(np.abs(audio).mean()) if len(audio) else 0.0
    print(f"DONE {secs:.2f} {level:.0f}", flush=True)


if __name__ == "__main__":
    main()
