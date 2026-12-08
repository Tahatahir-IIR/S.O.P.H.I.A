"""
Executive v0: proactive behaviours, rule-based, gated by the ego's initiative and by the world.

Every tick it looks at the events the world produced, scores candidate actions, and speaks at most
one of them when allowed (never during games/fullscreen, never while he or she is talking, never
twice for the same reason within its cooldown). Reminders and timers he asked for are fired here too.

The winning behaviour gives the brain a *reason*; the brain phrases it in character.
"""
import heapq
import threading
import time

import config
from core import avatar

# name: (base utility, cooldown seconds)
BEHAVIOURS = {
    "greet_arrival":      (0.9, 4 * 3600),
    "welcome_back":       (0.8, 30 * 60),
    "welcome_guest":      (0.7, 2 * 3600),
    "break_reminder":     (0.6, 3 * 3600),
    "late_night":         (0.7, 12 * 3600),
    "mood_check":         (0.65, 3600),
    "stranger_notice":    (0.5, 30 * 60),
    "battery_low":        (0.8, 1800),
    "after_game":         (0.6, 3600),
    "work_checkin":       (0.6, 3 * 3600),     # below 0.55 / (0.5 + initiative) she would never say it
    "reminder":           (1.0, 0),
}


class Reminder:
    def __init__(self, when: float, text: str, lang: str):
        self.when, self.text, self.lang = when, text, lang

    def __lt__(self, other):
        return self.when < other.when


class Executive:
    def __init__(self, world, ego, brain, voice, memory):
        self.world, self.ego, self.brain, self.voice, self.memory = world, ego, brain, voice, memory
        self.last_fired: dict[str, float] = {}
        self.reminders: list[Reminder] = []
        self._lock = threading.Lock()
        self.busy = threading.Lock()          # shared with main: whoever holds it is talking
        self.user_speaking = lambda: False    # main injects the listener's flag
        self.lang = getattr(config, "REPLY_LANG", "") or (config.STT_LANGS[0] if config.STT_LANGS else "en")
        self.enabled = True
        self.initiative = float(getattr(config, "INITIATIVE", None) or ego.state["agency"].get("initiative", 0.5))
        self._battery_warned = False

    # ── reminders / timers (skills call these) ────────────────────────────────
    def add_reminder(self, seconds: float, text: str, lang: str = "en") -> float:
        with self._lock:
            when = time.time() + seconds
            heapq.heappush(self.reminders, Reminder(when, text, lang))
            return when

    def pending_reminders(self) -> list[tuple[float, str]]:
        with self._lock:
            return [(r.when, r.text) for r in sorted(self.reminders)]

    # ── tick ──────────────────────────────────────────────────────────────────
    def tick(self, events: list[str]):
        if not self.enabled:
            return
        now = time.time()
        candidates = []   # (utility, name, reason, lang)

        with self._lock:
            while self.reminders and self.reminders[0].when <= now:
                r = heapq.heappop(self.reminders)
                candidates.append((2.0, "reminder", f"the reminder he asked for is due now: '{r.text}'. Tell him (for example: 'Reminder: you asked me to tell you to check the oven.').", r.lang))

        w = self.world.state
        for ev in events:
            if ev == "user_arrived" and w.get("last_interaction_sec") is None:
                candidates.append((BEHAVIOURS["greet_arrival"][0], "greet_arrival",
                                   f"he just sat down in front of the camera for the first time this session ({w['part_of_day']}); greet him briefly, in your own way (for example: 'There you are. Good evening.')" + self._last_time(), self.lang))
            elif ev.startswith("returned_after:"):
                mins = int(ev.split(":")[1])
                candidates.append((BEHAVIOURS["welcome_back"][0], "welcome_back",
                                   f"he is back after {mins} minutes away; a short welcome, maybe ask where he was or if he ate (for example: 'Welcome back. Did you eat something?')" + (self._last_time() if mins >= 120 else ""), self.lang))
            elif ev.startswith("game_ended:"):
                game = ev.split(":", 1)[1]
                candidates.append((BEHAVIOURS["after_game"][0], "after_game",
                                   f"he just closed {game} after playing; ask how it went in one short, curious line (for example: 'So? Did you win?')", self.lang))
            elif ev == "work_streak":
                app = w.get("foreground", {}).get("app") or "his work"
                candidates.append((BEHAVIOURS["work_checkin"][0], "work_checkin",
                                   f"he has been working in {app} for about an hour and a half; one light line to check how it is going or offer help, not about breaks (for example: 'Still on that bug? Tell me if you want a second pair of eyes.')", self.lang))
            elif ev.startswith("person_arrived:"):
                name = ev.split(":", 1)[1]
                candidates.append((BEHAVIOURS["welcome_guest"][0], "welcome_guest",
                                   f"{name} just appeared next to him; greet {name} politely by name, one sentence (for example: 'Hello {name}, nice to see you.')", self.lang))
            elif ev == "long_work":
                hours = w["active_for_sec"] / 3600
                candidates.append((BEHAVIOURS["break_reminder"][0], "break_reminder",
                                   f"he has been at the computer for {hours:.1f} hours without a real break; suggest a short break, caring, not nagging (for example: 'Three hours straight. Stand up for five minutes, your eyes need it.')", self.lang))
            elif ev == "late_night":
                candidates.append((BEHAVIOURS["late_night"][0], "late_night",
                                   f"it is {w['time']} and he is still up; say something about sleep, gently, once (for example: 'It is past two. Whatever it is can wait until morning.')", self.lang))
            elif ev.startswith("mood:"):
                mood = ev.split(":")[1]
                candidates.append((BEHAVIOURS["mood_check"][0], "mood_check",
                                   f"he has looked {mood} for a while; check on him softly, one short question (for example: 'You look {mood}. Is something wrong?')", self.lang))
            elif ev == "game_started":
                self.last_fired["_game"] = now   # remember; she stays quiet during games

        # stranger in view while he is absent
        if w.get("unknown_faces", 0) > 0 and not w.get("user_present") and w.get("eyes_ok"):
            candidates.append((BEHAVIOURS["stranger_notice"][0], "stranger_notice",
                               "someone she does not recognise is in front of the computer and he is not there; say politely that she only works for him", self.lang))
        bat = w.get("system", {}).get("battery")
        if bat is not None and bat < 15 and not w["system"].get("plugged"):
            candidates.append((BEHAVIOURS["battery_low"][0], "battery_low",
                               f"the laptop battery is at {bat}% and not plugged in; warn him", self.lang))

        if not candidates:
            return
        candidates.sort(reverse=True)
        for utility, name, reason, lang in candidates:
            base, cooldown = BEHAVIOURS[name]
            if now - self.last_fired.get(name, 0) < cooldown:
                continue
            # gates
            if name != "reminder":
                if not self.world.interruptible():
                    continue
                if utility * (0.5 + self.initiative) < 0.55:
                    continue
            if self.user_speaking() or (self.voice and self.voice.is_speaking):
                continue
            self.last_fired[name] = now
            self._speak(name, reason, lang)
            return   # one thing at a time

    def _last_time(self) -> str:
        """What they talked about last time (if recent), so the greeting can pick up where they left off."""
        try:
            import datetime
            eps = self.memory.recent_episodes(1) if self.memory else []
            if not eps or not eps[-1].get("summary"):
                return ""
            end = datetime.datetime.fromisoformat(eps[-1]["end"])
            hours = (datetime.datetime.now() - end).total_seconds() / 3600
            if hours > 72:
                return ""
            when = "earlier today" if end.date() == datetime.date.today() else "yesterday" if hours < 48 else "two days ago"
            return (f". What you remember from last time ({when}): {eps[-1]['summary']} If it fits naturally, add ONE short "
                    "question about how that went; do not recite the memory")
        except Exception:
            return ""

    # ── speaking ──────────────────────────────────────────────────────────────
    def _speak(self, name: str, reason: str, lang: str):
        if not self.busy.acquire(timeout=0.1):
            return
        try:
            print(f"[Executive] {name}: {reason}", flush=True)
            if name in ("break_reminder", "late_night"):
                avatar.send({"type": "gesture", "name": "stretch"})   # she stretches and yawns, then says it
            sentences = []
            for sentence in self.brain.say_proactively(reason, lang, self.world.prompt_text()):
                sentences.append(sentence)
                if self.voice:
                    self.voice.speak(sentence, lang)
            reply = " ".join(sentences)
            print(f"Sophia (unprompted): {reply}", flush=True)
            self.memory.add_turn("assistant", reply, lang)
            self.memory.log_event("proactive", {"name": name})
            self.ego.state["last_event"] = f"she spoke first ({name})"
            self.ego.save()
        except Exception as e:
            print(f"[Executive] failed: {e}", flush=True)
        finally:
            self.busy.release()
