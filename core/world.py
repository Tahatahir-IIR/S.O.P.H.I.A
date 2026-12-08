"""
World model: one structured picture of "what is happening", refreshed every tick, plus the
events that appear when the picture changes.

    world.update(eyes_snapshot) -> list of events, e.g.
        user_arrived, user_left, person_arrived:Meriem, person_left:Meriem,
        game_started, game_ended:<app>, work_started, long_work (continuous activity), work_streak,
        idle_long, mood:overwhelmed (sustained), late_night, returned_after:<minutes>

The world dict is what the executive and the brain read. It is persisted to state/world.json
once a minute so habits can be learned from it later.
"""
import datetime
import json
import threading
import time
from pathlib import Path

import config
from core import perception

STATE_PATH = config.ROOT / "state" / "world.json"
ABSENCE_MIN = 20 * 60          # user counts as "back" after this long away
IDLE_LONG = 15 * 60            # no keyboard/mouse for this long
LONG_WORK = 3 * 3600           # continuous activity without a real break
BREAK_GAP = 10 * 60            # idle this long resets the work timer
WORK_STREAK = 90 * 60         # this long in a work app → she checks in once
MOOD_SUSTAIN = 60              # a mood must hold this long before it becomes an event


class World:
    def __init__(self):
        self._lock = threading.Lock()
        self.state = {
            "time": "", "part_of_day": "", "weekday": "",
            "present": [], "unknown_faces": 0, "user_present": False, "user_seen_ago": None,
            "user_mood": None, "hands": 0,
            "foreground": {"app": "", "title": "", "fullscreen": False, "category": "idle"},
            "idle_sec": 0.0, "system": {}, "last_interaction_sec": None,
            "activity_started": None, "active_for_sec": 0.0,
            "eyes_ok": False,
        }
        self._prev = {}
        self._user_last_seen = 0.0
        self._user_absent_since = None
        self._mood_since = {}
        self._mood_fired = {}
        self._late_night_fired_day = None
        self._activity_started = time.time()
        self._last_active = time.time()
        self._last_save = 0.0
        self.last_interaction = None    # set by main when he speaks

    # ── update ────────────────────────────────────────────────────────────────
    def update(self, eyes: dict | None) -> list[str]:
        now = time.time()
        dt = datetime.datetime.now()
        events = []
        s = self.state
        with self._lock:
            s["time"] = dt.strftime("%H:%M")
            s["weekday"] = dt.strftime("%A")
            h = dt.hour
            s["part_of_day"] = "morning" if h < 12 else "afternoon" if h < 18 else "evening" if h < 23 else "late night"

            # ── eyes ──
            if eyes and eyes.get("ok"):
                s["eyes_ok"] = True
                names = [p["name"] for p in eyes.get("present", [])]
                s["present"] = names
                s["unknown_faces"] = eyes.get("unknown", 0)
                s["hands"] = eyes.get("hands", 0)
                user_here = config.USER_NAME in names
                if user_here:
                    if not s["user_present"]:
                        gap = now - self._user_last_seen if self._user_last_seen else 0
                        if self._user_last_seen == 0:
                            events.append("user_arrived")
                        elif gap > ABSENCE_MIN:
                            events.append(f"returned_after:{int(gap // 60)}")
                        else:
                            events.append("user_arrived")
                    self._user_last_seen = now
                    self._user_absent_since = None
                    s["user_present"] = True
                    s["user_seen_ago"] = 0
                    mood = eyes.get("user_mood")
                    s["user_mood"] = mood[0] if mood else None
                else:
                    if s["user_present"]:
                        self._user_absent_since = self._user_absent_since or now
                        # only after a grace period (he may just have turned away)
                        if now - self._user_absent_since > 45:
                            s["user_present"] = False
                            events.append("user_left")
                    s["user_seen_ago"] = int(now - self._user_last_seen) if self._user_last_seen else None
                    if not s["user_present"]:
                        s["user_mood"] = None
                prev_names = set(self._prev.get("present", []))
                for n in set(names) - prev_names:
                    if n != config.USER_NAME:
                        events.append(f"person_arrived:{n}")
                for n in prev_names - set(names):
                    if n != config.USER_NAME:
                        events.append(f"person_left:{n}")
            else:
                s["eyes_ok"] = False

            # ── screen & body ──
            fg = perception.foreground()
            s["foreground"] = fg
            s["idle_sec"] = perception.idle_seconds()
            s["system"] = perception.system()
            s["last_interaction_sec"] = int(now - self.last_interaction) if self.last_interaction else None

            prev_cat = self._prev.get("category")
            if prev_cat is not None and fg["category"] != prev_cat:
                if fg["category"] == "game":
                    events.append("game_started")
                elif prev_cat == "game":
                    events.append("game_ended:" + (self._prev.get("app") or "a game"))
                if fg["category"] == "work" and prev_cat != "work":
                    events.append("work_started")

            # activity / breaks
            if s["idle_sec"] < 60:
                if now - self._last_active > BREAK_GAP:
                    self._activity_started = now        # he took a real break
                self._last_active = now
            s["activity_started"] = self._activity_started
            s["active_for_sec"] = now - self._activity_started if s["idle_sec"] < BREAK_GAP else 0.0
            if s["active_for_sec"] > LONG_WORK and self._prev.get("long_work_fired_at", 0) < self._activity_started:
                events.append("long_work")
                self._prev["long_work_fired_at"] = now
            if s["idle_sec"] > IDLE_LONG and not self._prev.get("idle_long"):
                events.append("idle_long")
                self._prev["idle_long"] = True
            if s["idle_sec"] < 60:
                self._prev["idle_long"] = False

            # sustained mood
            mood = s.get("user_mood")
            for m in list(self._mood_since):
                if m != mood:
                    self._mood_since.pop(m, None)
            if mood in ("overwhelmed", "sad", "angry", "dozing", "confused"):
                self._mood_since.setdefault(mood, now)
                if now - self._mood_since[mood] > MOOD_SUSTAIN and now - self._mood_fired.get(mood, 0) > 3600:
                    events.append(f"mood:{mood}")
                    self._mood_fired[mood] = now

            # late night
            if (h >= 1 and h < 5) and s["idle_sec"] < 120 and self._late_night_fired_day != dt.date():
                events.append("late_night")
                self._late_night_fired_day = dt.date()

            # a long stretch of real work (coding, writing): a light check-in, once per stretch
            if (fg["category"] == "work" and s["active_for_sec"] > WORK_STREAK
                    and self._prev.get("work_streak_fired_at", 0) < self._activity_started):
                events.append("work_streak")
                self._prev["work_streak_fired_at"] = now

            self._prev.update({"present": list(s["present"]), "category": fg["category"], "app": fg["app"]})

            if now - self._last_save > 60:
                self._last_save = now
                try:
                    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
                    STATE_PATH.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
                except Exception:
                    pass
        return events

    # ── views ─────────────────────────────────────────────────────────────────
    def snapshot(self) -> dict:
        with self._lock:
            return json.loads(json.dumps(self.state, default=str))

    def interruptible(self) -> bool:
        """May Sophia speak unprompted right now?"""
        s = self.state
        fg = s["foreground"]
        if fg["category"] in ("game", "media") or fg["fullscreen"]:
            return False                     # never over a game, a video or music he is watching
        return True

    def prompt_text(self) -> str:
        """Short situational block for the brain."""
        s = self.state
        fg = s["foreground"]
        bits = [f"It is {s['time']} on {s['weekday']}, {s['part_of_day']}."]
        if s["eyes_ok"]:
            if s["user_present"]:
                bits.append("He is at the screen" + (f", looking {s['user_mood']}" if s["user_mood"] and s["user_mood"] != "neutral" else "") + ".")
            elif s["user_seen_ago"]:
                bits.append(f"He is not in front of the camera (last seen {s['user_seen_ago'] // 60} min ago).")
            others = [n for n in s["present"] if n != config.USER_NAME]
            if others:
                bits.append("Also here: " + ", ".join(others) + ".")
            if s["unknown_faces"]:
                bits.append(f"{s['unknown_faces']} person(s) she does not know are in view.")
        if fg["app"]:
            bits.append(f"On screen: {fg['app']} ({fg['category']}){' fullscreen' if fg['fullscreen'] else ''}: \"{fg['title'][:50]}\".")
        if s["active_for_sec"] > 3600:
            bits.append(f"He has been active for {int(s['active_for_sec'] // 3600)} h {int(s['active_for_sec'] % 3600 // 60)} min without a real break.")
        if s["system"].get("battery") is not None and not s["system"].get("plugged") and s["system"]["battery"] < 20:
            bits.append(f"Laptop battery at {s['system']['battery']}% and unplugged.")
        return "SITUATION: " + " ".join(bits)
