"""
Make her a reliable resident:

  ensure_ollama()     – start the Ollama server herself if it is not answering
  Log                 – tee stdout/stderr into outputs/sophia.log (rotating, UTF-8)
  SettingsWatcher     – hot-reload settings.ini when it changes (voices, pitch, languages, behaviour…)
  Tray                – system tray icon: mute / deafen / open settings / open log / quit
  SpeechGate          – Silero VAD check (from faster-whisper) so noise never reaches Whisper
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import config

LOG_PATH = config.OUTPUTS / "sophia.log"
OLLAMA_EXE = Path(os.path.expanduser("~")) / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"


# ── Ollama ────────────────────────────────────────────────────────────────────
def ensure_ollama(timeout: float = 25.0) -> bool:
    import requests
    url = f"{config.OLLAMA_URL}/api/tags"
    try:
        requests.get(url, timeout=2)
        return True
    except Exception:
        pass
    exe = OLLAMA_EXE if OLLAMA_EXE.exists() else "ollama"
    print("[Resident] Ollama is not running; starting it", flush=True)
    try:
        subprocess.Popen([str(exe), "serve"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"[Resident] could not start Ollama: {e}", flush=True)
        return False
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            requests.get(url, timeout=2)
            print(f"[Resident] Ollama up after {time.time() - t0:.1f}s", flush=True)
            return True
        except Exception:
            time.sleep(1)
    print("[Resident] Ollama did not come up in time", flush=True)
    return False


# ── Log tee ───────────────────────────────────────────────────────────────────
class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, data):
        try:
            self.stream.write(data)
        except Exception:
            pass
        try:
            self.fh.write(data)
            self.fh.flush()
        except Exception:
            pass

    def flush(self):
        for s in (self.stream, self.fh):
            try:
                s.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


def start_log(max_bytes: int = 2_000_000):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > max_bytes:
            LOG_PATH.replace(LOG_PATH.with_suffix(".1.log"))
    except Exception:
        pass
    fh = open(LOG_PATH, "a", encoding="utf-8")
    fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start =====\n")
    sys.stdout = _Tee(sys.stdout, fh)
    sys.stderr = _Tee(sys.stderr, fh)


# ── settings hot reload ───────────────────────────────────────────────────────
class SettingsWatcher:
    """Re-applies settings.ini when it changes. Brain model / STT device need a restart; the rest is live."""

    def __init__(self, on_change=None, every: float = 3.0):
        self.on_change = on_change
        self._mtime = self._stat()
        threading.Thread(target=self._loop, args=(every,), daemon=True).start()

    @staticmethod
    def _stat():
        try:
            return config.SETTINGS_FILE.stat().st_mtime
        except Exception:
            return 0

    def _loop(self, every):
        while True:
            time.sleep(every)
            m = self._stat()
            if m != self._mtime:
                self._mtime = m
                try:
                    config._apply_settings()
                    print("[Resident] settings.ini reloaded", flush=True)
                    if self.on_change:
                        self.on_change()
                except Exception as e:
                    print(f"[Resident] settings reload failed: {e}", flush=True)


# ── tray icon ─────────────────────────────────────────────────────────────────
class Tray:
    def __init__(self, on_mute, on_deafen, on_quit):
        self.on_mute, self.on_deafen, self.on_quit = on_mute, on_deafen, on_quit
        self.muted = False
        self.deafened = False
        self.icon = None
        threading.Thread(target=self._run, daemon=True).start()

    def _image(self):
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((6, 6, 58, 58), fill=(70, 130, 255, 255))
        d.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
        return img

    def _run(self):
        try:
            import pystray
        except Exception as e:
            print(f"[Resident] tray unavailable: {e}", flush=True)
            return

        def toggle_mute(icon, item):
            self.muted = not self.muted
            self.on_mute(self.muted)

        def toggle_deafen(icon, item):
            self.deafened = not self.deafened
            self.on_deafen(self.deafened)

        def open_settings(icon, item):
            os.startfile(str(config.SETTINGS_FILE))

        def open_log(icon, item):
            os.startfile(str(LOG_PATH))

        def quit_(icon, item):
            icon.stop()
            self.on_quit()

        menu = pystray.Menu(
            pystray.MenuItem(lambda item: "Unmute her voice" if self.muted else "Mute her voice", toggle_mute),
            pystray.MenuItem(lambda item: "Start listening" if self.deafened else "Stop listening", toggle_deafen),
            pystray.MenuItem("Open settings.ini", open_settings),
            pystray.MenuItem("Open log", open_log),
            pystray.MenuItem("Quit Sophia", quit_),
        )
        self.icon = pystray.Icon("Sophia", self._image(), "Sophia", menu)
        self.icon.run()

    def notify(self, text: str):
        try:
            if self.icon:
                self.icon.notify(text, "Sophia")
        except Exception:
            pass


# ── speech gate (Silero VAD) ──────────────────────────────────────────────────
class SpeechGate:
    """Rejects captured audio that contains no real speech (fans, keyboard, music) before Whisper sees it."""

    def __init__(self):
        self.ok = False
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
            self._get = get_speech_timestamps
            self._opts = VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=500)
            self.ok = True
        except Exception as e:
            print(f"[Resident] speech gate unavailable: {e}", flush=True)

    def has_speech(self, audio, sample_rate: int = 16000) -> bool:
        if not self.ok:
            return True
        try:
            ts = self._get(audio, self._opts, sampling_rate=sample_rate)
            speech = sum(t["end"] - t["start"] for t in ts) / sample_rate
            return speech >= 0.3
        except TypeError:
            try:
                ts = self._get(audio, self._opts)
                return sum(t["end"] - t["start"] for t in ts) / sample_rate >= 0.3
            except Exception:
                return True
        except Exception:
            return True


# ── autostart helper (writes a shortcut; does not register anything by itself) ─
def write_autostart_script():
    """Creates install_autostart.bat next to main.py. Running it adds Sophia to the Startup folder."""
    bat = config.ROOT / "install_autostart.bat"
    ps = ('powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut('
          '[Environment]::GetFolderPath(\'Startup\')+\'\\Sophia.lnk\'); $s.TargetPath=\'%~dp0start_sophia.bat\'; '
          '$s.WorkingDirectory=\'%~dp0\'; $s.WindowStyle=7; $s.Save()"')
    bat.write_text("@echo off\r\n" + ps + "\r\necho Sophia will start with Windows. Delete %%APPDATA%%\\Microsoft\\Windows\\Start Menu\\Programs\\Startup\\Sophia.lnk to undo.\r\npause\r\n", encoding="utf-8")
    return bat
