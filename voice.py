"""
Voice input: press Enter to START listening, speak, press Enter AGAIN to STOP —
it shows what you said and runs it. If you instead TYPE a command while it's
listening, it uses that typed text (nothing gets eaten). Speech -> text via Groq
Whisper (reuses GROQ_API_KEY, multilingual). All status is flushed so you see it.
"""

import os
import re
import sys
import time
import tempfile
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
RECORDER = os.path.join(_HERE, "mic_record.py")

# Shorter than this is almost always just the Enter keypress, not speech.
MIN_SECONDS = 0.7
# Whisper hallucinates these on silent/near-silent clips — never real commands.
NOISE_PHRASES = {
    "thank you", "thanks", "thank you very much", "you", "bye", "okay",
    "thanks for watching", "thank you for watching",
    "thank you so much for watching", "subscribe",
}


from runlog import get_log

dlog = get_log("robot.voice")


def _log(msg):
    print(msg, flush=True)


from groq import Groq


class Voice:
    def __init__(self, api_key=None, model="whisper-large-v3-turbo",
                 seconds=5, fs=None):
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
        self.model = model
        # Pick a REAL built-in mic explicitly. Relying on the macOS default is
        # how you end up silently recording from "Microsoft Teams Audio" or a
        # disconnected iPhone — the device delivers zeros and nothing transcribes.
        # Imported lazily (not at module top) so loading sounddevice/numpy never
        # delays the PyBullet window at startup — only when voice is set up.
        from mic_record import pick_input_device
        self.device, self.dev_name, native_fs = pick_input_device()
        # Native device rate (CoreAudio's 16k resampler is unreliable). The
        # recorder subprocess records at this rate; Whisper resamples server-side.
        self.fs = fs or native_fs
        self.available = os.path.exists(RECORDER) and self.device is not None
        if not self.available:
            _log("   🎤 no usable microphone — type your commands instead.")
        else:
            dlog.info("MIC: using %r (device %s, native fs=%d)",
                      self.dev_name, self.device, self.fs)
            _log(f"   🎤 mic: {self.dev_name}")

    @staticmethod
    def _flush_pending_input():
        """Drop queued Enter presses so a double-tap/held Enter can't stop the
        recording before the user has said anything."""
        try:
            import termios
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        except Exception:
            pass

    def listen(self):
        """Record (in a separate process, so the PyBullet GUI can't starve the
        mic) until the user presses Enter again, then transcribe. Typing a
        command instead returns that text. Returns a command string (or None)."""
        if not self.available:
            _log("   🎤 voice unavailable — type your command instead.")
            return None

        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        wav_path = tmp.name
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, RECORDER, wav_path, str(self.fs),
                 str(self.device if self.device is not None else "-")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1)
            # Wait for the recorder to confirm the mic is actually capturing,
            # so "LISTENING" only appears once sound is really being recorded.
            ready = proc.stdout.readline().strip()
            if not ready.startswith("READY"):
                _log(f"   🎤 recorder didn't start ({ready or 'no output'}).")
                dlog.warning("MIC: recorder failed to start: %r", ready)
                proc.terminate()
                return None

            self._flush_pending_input()
            started = time.time()
            _log("   🎤 LISTENING — speak, then press Enter to stop.  "
                 "(or type a command + Enter)")
            typed = ""
            while True:
                try:
                    typed = input()
                except EOFError:
                    typed = ""
                    break
                if typed.strip():
                    break                    # typed command wins
                if time.time() - started >= MIN_SECONDS:
                    break                    # real "stop"
                dlog.info("MIC: ignored early Enter — still listening")
                _log("   🎤 (that Enter was too fast — STILL LISTENING. Say the "
                     "command, then press Enter when done.)")

            wall = time.time() - started
            typed = (typed or "").strip()

            # Tell the recorder to stop and finalize the WAV.
            try:
                out, _ = proc.communicate(input="\n", timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, _ = proc.communicate()
            done = (out or "").strip().splitlines()[-1] if out else ""
            secs, level = self._parse_done(done)
            dlog.info("MIC: %.2fs audio over %.2fs wall, level %.0f (%r)",
                      secs, wall, level, done)

            if typed:
                _log(f"   ⌨️  Using your typed command: \"{typed}\"")
                return typed

            if secs < MIN_SECONDS:
                _log(f"   ⚠️ only {secs:.1f}s of audio captured. Press Enter, "
                     "say the whole command, THEN press Enter again.")
                dlog.warning("MIC: too short (%.2fs of %.2fs wall)", secs, wall)
                return None
            if level < 5:
                _log(f"   ⚠️ near-silence from \"{getattr(self,'dev_name','mic')}\" — "
                     "recorded almost nothing. Check System Settings → Sound → "
                     "Input is your built-in mic (not Microsoft Teams / a "
                     "disconnected iPhone), and that this terminal has Microphone "
                     "permission in Privacy & Security → Microphone.")
                dlog.warning("MIC: near-silence (level %.0f) on %r",
                             level, getattr(self, 'dev_name', None))
                return None

            _log(f"   🎤 stopped ({secs:.1f}s, mic level {level:.0f}). Transcribing…")
            with open(wav_path, "rb") as f:
                wav_bytes = f.read()
            return self._transcribe(wav_bytes)
        except Exception as e:
            _log(f"   🎤 recording error: {e}")
            dlog.exception("MIC: recording error")
            if proc is not None and proc.poll() is None:
                proc.kill()
            return None
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass

    @staticmethod
    def _parse_done(line):
        """Parse 'DONE <secs> <level>' from the recorder; tolerate junk."""
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "DONE":
            try:
                return float(parts[1]), float(parts[2])
            except ValueError:
                pass
        return 0.0, 0.0

    def close(self):
        """Nothing persistent to release — recorder is per-command."""
        pass

    def _transcribe(self, wav_bytes):
        try:
            resp = self.client.audio.transcriptions.create(
                file=("command.wav", wav_bytes),
                model=self.model,
                response_format="text",
            )
            text = resp if isinstance(resp, str) else getattr(resp, "text", str(resp))
            text = (text or "").strip()
        except Exception as e:
            _log(f"   🎤 transcription error: {e}")
            dlog.exception("TRANSCRIBE FAILED")
            return None
        dlog.info("TRANSCRIBED: %r", text)
        norm = re.sub(r"[^\w\s]", "", text or "").strip().lower()
        if norm in NOISE_PHRASES:
            _log(f"   🗣️  Heard only \"{text}\" — that's Whisper's filler for "
                 "noise/silence, ignoring it. Speak right after pressing Enter.")
            dlog.warning("TRANSCRIBED text %r is a known Whisper hallucination "
                         "— dropped", text)
            return None
        if text:
            _log(f"   🗣️  Heard: \"{text}\"")
        else:
            _log("   🗣️  (didn't catch anything — press Enter and try again)")
        return text or None


def transcribe_file(path, model="whisper-large-v3-turbo", api_key=None):
    client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
    with open(path, "rb") as f:
        resp = client.audio.transcriptions.create(
            file=(os.path.basename(path), f.read()),
            model=model,
            response_format="text",
        )
    return resp if isinstance(resp, str) else getattr(resp, "text", str(resp))


def _selftest():
    """`python voice.py` — verify the mic end to end, no PyBullet, no API key
    needed for the audio half. Prints which device was chosen and the level."""
    import sounddevice as sd
    from mic_record import pick_input_device
    print("Input devices:")
    for i, d in enumerate(sd.query_devices()):
        if d.get("max_input_channels", 0) > 0:
            print(f"  {i:2}  {d['name']}")
    idx, name, fs = pick_input_device()
    if idx is None:
        print("No usable microphone found.")
        return
    print(f"\nChosen mic -> [{idx}] {name}  (fs={fs})")
    print("Recording 4s — say something now…")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False); tmp.close()
    proc = subprocess.Popen(
        [sys.executable, RECORDER, tmp.name, str(fs), str(idx)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    ready = proc.stdout.readline().strip()
    if not ready.startswith("READY"):
        print(f"Recorder failed to start: {ready!r}"); return
    time.sleep(4.0)
    out, _ = proc.communicate(input="\n", timeout=5)
    secs, level = Voice._parse_done((out or "").strip().splitlines()[-1] if out else "")
    print(f"Captured {secs:.1f}s, level={level:.0f}  "
          f"({'OK — mic is hearing you' if level >= 5 else 'TOO QUIET — wrong device or no mic permission'})")
    if os.environ.get("GROQ_API_KEY") and level >= 5:
        print("Transcribing…")
        print("  ->", transcribe_file(tmp.name))
    try:
        os.unlink(tmp.name)
    except Exception:
        pass


if __name__ == "__main__":
    _selftest()
