"""
Meta-cognition: decide when to think slowly (System 2) and check whether actions really worked.

Router   – `needs_system2(text)` → True for multi-step, planning, coding, maths, long or explicit
           "think carefully" requests. System 2 = the same Qwen3 with thinking enabled (slower, same VRAM).
Verifier – `verify(result)` runs a few seconds after a skill/command and answers "did it work?":
           open/close → process list, switch → foreground window, volume → read back, reminder → queued.
           Produces an Outcome that feeds memory.outcomes and ego competence.
"""
import re
import threading
import time
from dataclasses import dataclass

import config

_MULTI = re.compile(r"\b(then|after that|and then|first .* then|step by step|plan|organi[sz]e|schedule|"
                    r"compare|explain why|how would|what if|calculate|compute|convert|debug|fix (the|my) code|"
                    r"write (a|the) (function|script|program|code)|prove|estimate|think (carefully|hard|about it)|"
                    r"réfléchis|planifie|calcule|explique pourquoi|فكري|خططي)\b", re.I)
_MATH = re.compile(r"\d+\s*[-+*/×÷^%]\s*\d+|\b(percent|percentage|square root|average|sum of)\b", re.I)


def needs_system2(text: str) -> tuple[bool, str]:
    t = text.strip()
    if _MULTI.search(t):
        return True, "multi-step or reasoning request"
    if _MATH.search(t):
        return True, "arithmetic"
    if len(t.split()) > 28:
        return True, "long request"
    return False, ""


@dataclass
class Outcome:
    action: str
    success: bool | None      # None = could not verify
    detail: str
    lesson: str | None = None


APP_PROCESS = {"chrome": "chrome.exe", "edge": "msedge.exe", "notepad": "notepad.exe", "calculator": "calculatorapp.exe",
               "calc": "calculatorapp.exe", "spotify": "spotify.exe", "discord": "discord.exe", "steam": "steam.exe",
               "explorer": "explorer.exe", "terminal": "windowsterminal.exe", "powershell": "powershell.exe",
               "word": "winword.exe", "excel": "excel.exe", "powerpoint": "powerpnt.exe", "code": "code.exe", "vscode": "code.exe"}


def _process_running(name: str) -> bool | None:
    try:
        import psutil
    except ImportError:
        return None
    exe = APP_PROCESS.get(name.lower(), f"{name.lower()}.exe")
    for p in psutil.process_iter(["name"]):
        try:
            if (p.info["name"] or "").lower() == exe:
                return True
        except Exception:
            continue
    return False


class Verifier:
    """Call `schedule(result, text)` right after an action; it checks a few seconds later on its own thread."""

    def __init__(self, memory, ego, executive=None, on_outcome=None):
        self.memory, self.ego, self.executive = memory, ego, executive
        self.on_outcome = on_outcome
        self.last_action: tuple[str, float] | None = None

    def schedule(self, result, text: str):
        if not result or not result.handled:
            return
        self.last_action = (result.name, time.time())
        threading.Thread(target=self._check, args=(result.name, result.note or "", text), daemon=True).start()

    def user_corrected(self):
        """Main calls this when he says 'no / not that / stop' within seconds of an action."""
        if not self.last_action:
            return
        name, ts = self.last_action
        if time.time() - ts < 20:
            self._record(Outcome(name, False, "he corrected her right after",
                                 f"when he asks to {name}, she should confirm what exactly he means first"))

    def _check(self, name: str, note: str, text: str):
        time.sleep(3.0)
        out: Outcome | None = None
        low = text.lower()
        try:
            if name == "open":
                target = re.sub(r"^(open|launch|start|ouvre|lance)\s+", "", low).strip()
                if "." in target or target not in APP_PROCESS:
                    out = Outcome(name, None, f"opened '{target}' (website or unknown app, cannot verify)")
                else:
                    ok = _process_running(target)
                    out = Outcome(name, ok, f"process {'is' if ok else 'is not'} running after open",
                                  None if ok else f"opening {target} by name does not work on this PC; try the full path")
            elif name == "close":
                target = re.sub(r"^(force[- ]?(?:close|quit|kill)|close|kill|ferme|quitte)\s+", "", low).strip()
                ok = _process_running(target)
                out = Outcome(name, (not ok) if ok is not None else None, f"process {'still' if ok else 'no longer'} running")
            elif name == "switch":
                from core import perception
                fg = perception.foreground()
                target = re.sub(r"^(switch to|go to|focus|bring up)\s+", "", low).strip()
                ok = target in (fg["app"] + " " + fg["title"]).lower()
                out = Outcome(name, ok, f"foreground is now {fg['app']}")
            elif name == "volume":
                try:
                    from pycaw.pycaw import AudioUtilities
                    v = AudioUtilities.GetSpeakers().EndpointVolume.GetMasterVolumeLevelScalar() * 100
                    m = re.search(r"(\d{1,3})", note)
                    ok = abs(v - int(m.group(1))) <= 3 if m else None
                    out = Outcome(name, ok, f"volume reads {v:.0f}%")
                except Exception as e:
                    out = Outcome(name, None, f"could not read volume: {e}")
            elif name == "reminder_set":
                ok = bool(self.executive and self.executive.pending_reminders())
                out = Outcome(name, ok, "reminder queued" if ok else "no reminder in the queue")
            elif name in ("refused", "feelings", "recall", "remember", "forget", "time", "reminders", "screen"):
                return
            else:
                failed = bool(re.search(r"(failed|could not|couldn't|not be reached|offline|unavailable|refused)", note, re.I))
                out = Outcome(name, not failed, "from the skill's own report")
        except Exception as e:
            out = Outcome(name, None, f"verifier error: {e}")
        if out is not None:
            self._record(out)

    def _record(self, out: Outcome):
        try:
            self.memory.add_outcome(out.action, out.success, out.detail, out.lesson)
        except Exception:
            pass
        if out.success is not None:
            try:
                self.ego.on_action(out.action, out.success)
            except Exception:
                pass
        if self.on_outcome:
            self.on_outcome(out)
        print(f"[Verify] {out.action}: {'ok' if out.success else 'unverified' if out.success is None else 'FAILED'} ({out.detail})", flush=True)
