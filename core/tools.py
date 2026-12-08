"""
Her skills, described as tools for the brain (Gemini function calling).

The model understands any phrasing in English, French or Darija ("can you put some music on",
"7ell liya youtube", "mets Spotify et monte le son") and answers with tool calls. Each call is turned
back into the canonical phrase the regex handlers in core/commands.py and core/skills.py already run,
so there is exactly one implementation of every action, and the Verifier keeps working unchanged.

Left out on purpose (they still work when asked with the exact phrase, through the regex path):
closing apps, key presses, clicks, shell commands and locking the PC. A wrong guess by the model
there could lose his work.
"""
import re


def _fn(name: str, description: str, properties: dict | None = None, required: list | None = None) -> dict:
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}


_S = {"type": "string"}
_I = {"type": "integer"}

TOOLS = [
    _fn("open_app", "Open an application or a website on his PC.",
        {"name": {**_S, "description": "app name ('spotify', 'chrome', 'vs code') or a site ('youtube', 'github.com')"}}, ["name"]),
    _fn("play_music", "Play a song, artist or kind of music (opens it on YouTube).",
        {"query": {**_S, "description": "what to play, e.g. 'lofi beats' or 'Stromae Papaoutai'"}}, ["query"]),
    _fn("media_control", "Control what is already playing.",
        {"action": {**_S, "enum": ["pause", "resume", "next", "previous", "mute", "unmute"]}}, ["action"]),
    _fn("set_volume", "Set the PC volume to an exact level.", {"percent": {**_I, "description": "0 to 100"}}, ["percent"]),
    _fn("change_volume", "Turn the PC volume up or down.",
        {"direction": {**_S, "enum": ["up", "down"]}, "amount": {**_I, "description": "percent points, default 10"}}, ["direction"]),
    _fn("switch_window", "Bring an already open window or app to the front.", {"name": _S}, ["name"]),
    _fn("web_search", "Search the web in his browser.", {"query": _S}, ["query"]),
    _fn("type_text", "Type text into the window he is using. Only when he explicitly asks you to type or write exact words.",
        {"text": _S}, ["text"]),
    _fn("set_reminder", "Remind him of something after a delay.",
        {"minutes": _I, "text": {**_S, "description": "what to remind him of"}}, ["minutes", "text"]),
    _fn("set_timer", "Start a timer.", {"minutes": _I}, ["minutes"]),
    _fn("take_note", "Write something down in his notes file.", {"text": _S}, ["text"]),
    _fn("remember_fact", "Save a lasting fact about him that he asks you to remember.", {"fact": _S}, ["fact"]),
    _fn("get_info", "Look up live information.",
        {"kind": {**_S, "enum": ["weather", "news", "time", "joke", "screen", "reminders"],
                  "description": "'screen' = which windows are open right now"}}, ["kind"]),
    _fn("look_at_screen", "Look at his screen to answer a question about what he is looking at (an error, a page, "
        "code, an image). Only when he asks you to look or asks about something on his screen.",
        {"question": {**_S, "description": "his question about the screen"}}, ["question"]),
    _fn("take_screenshot", "Open the screenshot tool."),
    _fn("show_desktop", "Minimise every window."),
    _fn("change_wallpaper", "Switch his desktop wallpaper."),
]

TOOL_INSTRUCTION = (
    "\nYou can act on his PC with the tools provided. Call a tool only when he is asking you to do that thing "
    "right now; one request may need several tools, call them all. For conversation, questions and opinions, "
    "do not call any tool, just talk."
)

_MEDIA = {"pause": "pause the music", "resume": "resume the music", "next": "next track",
          "previous": "previous track", "mute": "mute", "unmute": "unmute"}
_INFO = {"weather": "weather", "news": "news", "time": "what time is it", "joke": "tell me a joke",
         "screen": "what windows are open", "reminders": "what are my reminders"}


def _clean(value, limit: int = 200) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().strip('"“”')[:limit]


def _int(value, lo: int, hi: int, default: int) -> int:
    try:
        return max(lo, min(hi, int(float(value))))
    except (TypeError, ValueError):
        return default


def to_command(name: str, args: dict) -> str | None:
    """One tool call → the canonical phrase the regex handlers understand. None if it makes no sense."""
    a = args or {}
    if name == "open_app":
        target = _clean(a.get("name"), 80)
        return f"open {target}" if target else None
    if name == "play_music":
        q = _clean(a.get("query"), 120)
        return f"play {q}" if q else None
    if name == "media_control":
        return _MEDIA.get(_clean(a.get("action")).lower())
    if name == "set_volume":
        return f"volume {_int(a.get('percent'), 0, 100, 50)}"
    if name == "change_volume":
        direction = "down" if _clean(a.get("direction")).lower() == "down" else "up"
        return f"volume {direction} by {_int(a.get('amount'), 1, 100, 10)}"
    if name == "switch_window":
        target = _clean(a.get("name"), 80)
        return f"switch to {target}" if target else None
    if name == "web_search":
        q = _clean(a.get("query"), 150)
        return f"search {q}" if q else None
    if name == "type_text":
        text = _clean(a.get("text"), 400)
        return f"type {text}" if text else None
    if name == "set_reminder":
        text = _clean(a.get("text"), 120) or "reminder"
        return f"remind me in {_int(a.get('minutes'), 1, 24 * 60, 10)} minutes to {text}"
    if name == "set_timer":
        return f"timer {_int(a.get('minutes'), 1, 24 * 60, 5)} minutes"
    if name == "take_note":
        text = _clean(a.get("text"), 300)
        return f"note {text}" if text else None
    if name == "remember_fact":
        fact = _clean(a.get("fact"), 200)
        return f"remember {fact}" if fact else None
    if name == "get_info":
        return _INFO.get(_clean(a.get("kind")).lower())
    if name == "look_at_screen":
        q = _clean(a.get("question"), 200) or "what is this"
        return f"look at my screen: {q}"
    if name == "take_screenshot":
        return "screenshot"
    if name == "show_desktop":
        return "show desktop"
    if name == "change_wallpaper":
        return "change wallpaper"
    return None
