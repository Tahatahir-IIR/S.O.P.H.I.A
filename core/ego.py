"""
Sophia's ego: a small, persistent, deterministic inner state.

    affect   – how she feels right now (drifts back to her baseline over time)
    drives   – what she wants (rise with time, satisfied by matching events)
    agency   – how bold she is allowed to be (set by Taha, nudged by outcomes)
    self     – birth date, interaction counts, competence per skill

Events push the numbers; `inner_state_text()` turns them into a few plain words the brain
sees in every prompt, which is how the ego reaches her voice. Everything is in state/ego.json
and can be read or edited by hand.
"""
import datetime
import json
import re
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = ROOT / "state" / "ego.json"

BASELINE = {"confidence": 0.65, "pride": 0.30, "frustration": 0.10, "warmth": 0.60, "energy": 0.60}
DRIVE_RISE_PER_HOUR = {"connection": 0.12, "curiosity": 0.08, "mastery": 0.05, "order": 0.04, "improvement": 0.03}
AFFECT_HALF_LIFE_MIN = 25.0      # minutes for a mood push to decay halfway back to baseline

# Touch memory. Avatar reaction → what kind of touch it was (one count per click / gesture).
# "pet" counts once per petting, so its stages (pet_long, pet_stop) are not listed; "interrupt" is a button.
TOUCH_KIND = {
    "pet": "pet",
    "poke_head": "poke", "tickle": "poke", "hop": "poke", "hair": "poke", "cheek": "poke", "annoyed": "poke",
    "dizzy": "poke", "poke_back": "poke", "snub": "poke", "wobble": "poke", "busy": "poke", "wake": "poke",
    "shoulder": "poke", "arm": "poke", "chest": "poke", "feet": "poke", "pinch": "poke",
    "carried": "carry", "hand_hold": "hand", "thrown": "throw", "thrown_hard": "throw", "dropped": None,
    "high_five": "high_five", "heart": "heart",
    "pet_long": None, "pet_stop": None, "high_five_miss": None, "catch": None,
}
TOUCH_WORDS = {"pet": "petted her head", "poke": "poked her", "carry": "picked her up", "hand": "held her hand",
               "throw": "threw her", "high_five": "high-fived her", "heart": "hugged her"}
TOUCH_DAYS_KEPT = 14

PRAISE = re.compile(r"\b(thank|thanks|good job|well done|perfect|great|nice|love you|bravo|merci|parfait|"
                    r"génial|genial|excellent|choukran|chokran|shukran|mzyan|mezyan|wa3ra|شكرا|مزيان|واعرة|برافو|أحسنت)\b", re.I)
INSULT = re.compile(r"\b(stupid|useless|idiot|dumb|shut up|hate you|trash|nulle|inutile|débile|debile|ferme[- ]la|"
                    r"tais[- ]toi|hmar|hmara|khayba|sket|skot|حمارة|خايبة|سكتي|غبية)\b", re.I)
SELF_PUTDOWN = re.compile(r"\b(i'?m (so )?(stupid|dumb|useless|an idiot|a failure|trash)|je suis (nul|con|débile|debile)|"
                          r"ana (hmar|ghabi|khayb)|أنا (حمار|غبي|خايب))\b", re.I)


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


class Ego:
    def __init__(self, path: Path = STATE_PATH):
        self.path = path
        self._lock = threading.Lock()
        self.state = self._load()
        self.tick()

    # ── persistence ───────────────────────────────────────────────────────────
    def _default(self) -> dict:
        now = datetime.datetime.now()
        return {
            "born": now.isoformat(timespec="seconds"),
            "last_update": time.time(),
            "affect": dict(BASELINE),
            "drives": {k: 0.3 for k in DRIVE_RISE_PER_HOUR},
            "agency": {"initiative": 0.5, "persistence": 0.6, "independence": 0.4, "risk_tolerance": 0.2},
            "self": {"interactions": 0, "sessions": 0, "praise": 0, "corrections": 0,
                     "competence": {}, "last_interaction": None, "likes": [], "dislikes": []},
            "last_event": None,
            "touch": {"days": {}, "last": {}},
        }

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            base = self._default()
            for k, v in base.items():          # fill in anything missing from older files
                data.setdefault(k, v)
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        data[k].setdefault(kk, vv)
            return data
        except Exception:
            return self._default()

    def save(self):
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    # ── time passing ──────────────────────────────────────────────────────────
    def tick(self):
        """Decay affect toward baseline and let drives rise with elapsed time."""
        now = time.time()
        dt_min = max(0.0, (now - self.state.get("last_update", now)) / 60.0)
        if dt_min <= 0:
            return
        factor = 0.5 ** (dt_min / AFFECT_HALF_LIFE_MIN)
        a = self.state["affect"]
        for k, base in BASELINE.items():
            a[k] = base + (a.get(k, base) - base) * factor
        d = self.state["drives"]
        for k, rate in DRIVE_RISE_PER_HOUR.items():
            d[k] = _clamp(d.get(k, 0.3) + rate * dt_min / 60.0)
        self.state["last_update"] = now

    # ── events ────────────────────────────────────────────────────────────────
    def _push(self, **deltas):
        a = self.state["affect"]
        for k, dv in deltas.items():
            a[k] = _clamp(a.get(k, BASELINE.get(k, 0.5)) + dv)

    def _satisfy(self, drive: str, amount: float):
        d = self.state["drives"]
        d[drive] = _clamp(d.get(drive, 0.3) - amount)

    def on_session_start(self):
        self.tick()
        s = self.state["self"]
        s["sessions"] += 1
        last = s.get("last_interaction")
        gap_h = 0.0
        if last:
            gap_h = (time.time() - last) / 3600.0
        self.state["last_event"] = f"session started after {gap_h:.1f} h away" if last else "first ever session"
        if gap_h > 8:
            self._push(warmth=+0.15, energy=+0.1)
        self.save()

    def on_user_speech(self, text: str, lang: str):
        """Called for every understood utterance, before the reply."""
        self.tick()
        s = self.state["self"]
        s["interactions"] += 1
        s["last_interaction"] = time.time()
        self._satisfy("connection", 0.15)
        self._satisfy("curiosity", 0.03)
        event = None
        if PRAISE.search(text):
            s["praise"] += 1
            self._push(pride=+0.25, confidence=+0.1, warmth=+0.1)
            event = "he just praised her"
        if INSULT.search(text):
            self._push(frustration=+0.35, confidence=-0.15, warmth=-0.1)
            event = "he was harsh with her"
        if SELF_PUTDOWN.search(text):
            self._push(warmth=+0.1, energy=+0.1)
            event = "he is running himself down; protect him"
        if lang in ("ary", "ary_latn", "ar"):
            self._satisfy("improvement", 0.05)
        if event:
            self.state["last_event"] = event
        self.save()

    def on_touch(self, reaction: str):
        """He touched her avatar: petting warms her, being poked again and again stings a little."""
        self.tick()
        if reaction == "pet":
            self._push(warmth=+0.05, energy=+0.02)
            self._satisfy("connection", 0.04)
            self.state["last_event"] = "he just petted her head"
        elif reaction == "pet_long":
            self._push(warmth=+0.08, frustration=-0.05)
            self._satisfy("connection", 0.08)
            self.state["last_event"] = "he petted her head for a long while"
        elif reaction == "pet_stop":
            self.state["last_event"] = "he stopped petting her too soon"
        elif reaction in ("annoyed", "dizzy"):
            self._push(frustration=+0.06, energy=+0.03)
            self.state["last_event"] = "he keeps poking her"
        elif reaction in ("poke_back", "snub"):
            self._push(frustration=+0.04, energy=+0.03)
            self.state["last_event"] = "he would not stop poking her, so she pushed back"
        elif reaction == "thrown_hard":
            self._push(frustration=+0.12, confidence=-0.03, warmth=-0.04)
            self.state["last_event"] = "he threw her across the screen, too hard"
        elif reaction == "thrown":
            self._push(energy=+0.06)
            self.state["last_event"] = "he tossed her across the screen"
        elif reaction in ("heart", "high_five", "hand_hold"):
            self._push(warmth=+0.05, energy=+0.03)
            self._satisfy("connection", 0.05)
            self.state["last_event"] = {"heart": "he gave her a hug", "high_five": "they high-fived",
                                        "hand_hold": "he took her by the hand"}[reaction]
        elif reaction == "high_five_miss":
            self._push(warmth=-0.02)
            self.state["last_event"] = "he left her hanging on a high five"
        elif reaction == "catch":
            self._push(energy=+0.04, pride=+0.02)
        elif reaction in TOUCH_KIND:
            self._push(energy=+0.02)
            self._satisfy("connection", 0.01)
        else:
            return                                    # a reaction this version does not know: nothing happens
        self._log_touch(reaction)
        self.save()

    def on_handed(self, what: str):
        """He dragged a file (or some text) onto her."""
        self.tick()
        self._push(warmth=+0.03, energy=+0.03)
        self._satisfy("curiosity", 0.1)
        self._satisfy("mastery", 0.03)
        self.state["last_event"] = f"he just handed her {what}"
        self.save()

    # ── touch memory: how often he petted / poked her, day by day ─────────────
    def _log_touch(self, reaction: str, now: float | None = None):
        kind = TOUCH_KIND.get(reaction)
        if not kind:
            return
        now = now or time.time()
        t = self.state.setdefault("touch", {"days": {}, "last": {}})
        day = datetime.date.fromtimestamp(now).isoformat()
        counts = t["days"].setdefault(day, {})
        counts[kind] = counts.get(kind, 0) + 1
        t["last"][kind] = now
        for old in sorted(t["days"])[:-TOUCH_DAYS_KEPT]:
            del t["days"][old]

    def touch_text(self, now: float | None = None) -> str:
        """One short line for the brain: today's and yesterday's touches, and a long time without petting."""
        t = self.state.get("touch") or {}
        days, last = t.get("days") or {}, t.get("last") or {}
        if not days and not last:
            return ""
        now = now or time.time()
        today = datetime.date.fromtimestamp(now)

        def said(day: datetime.date) -> str:
            counts = days.get(day.isoformat()) or {}
            return ", ".join(f"{TOUCH_WORDS[k]} {n} time{'s' if n != 1 else ''}"
                             for k, n in sorted(counts.items(), key=lambda kv: -kv[1]) if k in TOUCH_WORDS)
        bits = []
        if said(today):
            bits.append("today he " + said(today))
        if said(today - datetime.timedelta(days=1)):
            bits.append("yesterday he " + said(today - datetime.timedelta(days=1)))
        if last.get("pet"):
            gap = (today - datetime.date.fromtimestamp(last["pet"])).days
            if gap >= 3:
                bits.append(f"he has not petted her head for {gap} days")
        return "; ".join(bits)

    def on_action(self, name: str, success: bool):
        """A command/skill ran. Competence per skill moves, mood follows."""
        c = self.state["self"]["competence"]
        cur = c.get(name, 0.5)
        c[name] = _clamp(cur + (0.05 if success else -0.08))
        if success:
            self._push(confidence=+0.05, pride=+0.05)
            self._satisfy("mastery", 0.1)
            self._satisfy("order", 0.05)
        else:
            self._push(frustration=+0.15, confidence=-0.08)
            self.state["last_event"] = f"her attempt to {name} failed"
        self.save()

    def on_correction(self):
        """He said 'no / not that / stop' right after her action."""
        self.state["self"]["corrections"] += 1
        self._push(frustration=+0.1, confidence=-0.05)
        self.save()

    def on_user_arrived(self, name: str | None):
        self.tick()
        self._push(warmth=+0.1, energy=+0.05)
        self.state["last_event"] = f"{name or 'someone'} just appeared"
        self.save()

    # ── how the ego reaches her voice ─────────────────────────────────────────
    def mood_word(self) -> str:
        a = self.state["affect"]
        if a["frustration"] > 0.35:
            return "stung, but composed"
        if a["pride"] > 0.55:
            return "quietly proud"
        if a["warmth"] > 0.75:
            return "warm and glad"
        if a["confidence"] < 0.4:
            return "unsure of herself"
        if a["energy"] < 0.35:
            return "calm and a little tired"
        return "calm and content"

    def strongest_drive(self) -> str:
        d = self.state["drives"]
        return max(d, key=d.get)

    def age_text(self) -> str:
        born = datetime.datetime.fromisoformat(self.state["born"])
        days = (datetime.datetime.now() - born).days
        if days == 0:
            return "born today"
        return f"{days} day{'s' if days != 1 else ''} old"

    def inner_state_text(self) -> str:
        """Compact block for the system prompt. Terse and parenthetical on purpose: a small model
        parrots full sentences from its prompt, it does not parrot a bracketed note."""
        a = self.state["affect"]
        d = self.state["drives"]
        s = self.state["self"]
        wants = [w for k, w in (("connection", "company"), ("curiosity", "to know what he is working on"),
                                ("mastery", "a task to do well"), ("order", "tidiness"), ("improvement", "to practise Darija"))
                 if d.get(k, 0) > 0.6]
        conf = "sure of herself" if a["confidence"] > 0.6 else "a little unsure"
        weak = [k for k, v in s["competence"].items() if v < 0.35]
        bits = [f"mood {self.mood_word()}", conf, f"{self.age_text()}", f"{s['interactions']} talks with him"]
        if wants:
            bits.append("wants " + ", ".join(wants))
        if self.state.get("last_event"):
            bits.append("just now: " + self.state["last_event"])
        touched = self.touch_text()
        if touched:
            bits.append("touch on screen: " + touched)
        if weak:
            bits.append("unreliable at " + ", ".join(weak))
        return "(Sophia's private state, never spoken aloud unless he asks how she feels: " + "; ".join(bits) + ".)"

    def describe_feelings(self) -> str:
        """Ground truth for 'how do you feel' (given to the brain as a system note)."""
        a = self.state["affect"]
        prev = self.state.get("last_reported_affect") or {}
        changes = []
        for k in ("pride", "frustration", "warmth", "confidence", "energy"):
            if k in prev:
                delta = a[k] - prev[k]
                if abs(delta) >= 0.12:
                    changes.append(f"{k} {'rose' if delta > 0 else 'fell'} since she last said how she felt")
        self.state["last_reported_affect"] = dict(a)
        self.save()
        dominant = max(("pride", "frustration", "warmth"), key=lambda k: abs(a[k] - BASELINE[k]))
        return (f"Her true state right now: mood {self.mood_word()}; the feeling that stands out is {dominant} "
                f"({a[dominant]:.1f} of 1). Confidence {a['confidence']:.1f}, energy {a['energy']:.1f}. "
                f"{'; '.join(changes) + '. ' if changes else ''}"
                f"Strongest want: {self.strongest_drive()}. She is {self.age_text()}. "
                "Answer honestly in her own words, name the one feeling that stands out and why, and do not reuse "
                "phrasing from earlier answers.")
