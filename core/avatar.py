"""
Bridge to the VRM desktop avatar (Electron) over a local WebSocket.
"""
import asyncio
import contextlib
import itertools
import json
import os
import subprocess
import threading
import time

import websockets

import config
from core import procs

_clients = set()
_loop = None
state = {"deafened": False, "perched": False}
_mood = None      # last mood payload, replayed to every avatar that connects
on_touch = None   # callable(reaction: str), set by main: the user poked / petted her on screen
on_drop = None    # callable(paths: list[str], text: str | None), set by main: he dragged a file or text onto her
_proc = None      # the avatar we launched (None if he started it himself, or it is switched off)

# ── Choreography: she acts an action out on screen, and the PC does it when her hand lands ──────────
# Python → avatar   {type: "choreograph", id, action, targetRect: {l,t,r,b} | None, screen: {w,h}, meta}
# avatar → Python   {type: "choreograph_hit", id}        the frame her hand hits: do it NOW
# Python → avatar   {type: "choreograph_end", id, ...}   the PC side is finished (stops her air-typing, etc.)
# How long Python waits for the hit before doing the action anyway (seconds). The avatar promises a hit
# well inside these (see CHOREO_DEADLINE_MS in renderer.js); they only run out if it froze or went away.
CHOREO_TIMEOUT = {"close": 5.0, "open": 2.2, "search": 1.6, "type": 1.6, "minimize": 1.6, "scroll": 1.4}
_choreo_ids = itertools.count(1)
_choreo_waiting: dict[int, threading.Event] = {}
_choreo_lock = threading.Lock()
_choreo_running = 0   # how many actions are waiting for her hand right now


async def _handler(ws):
    _clients.add(ws)
    try:
        if _mood:
            await ws.send(json.dumps(_mood))
        async for message in ws:
            try:
                data = json.loads(message)
                if data.get("type") == "set_deafen":
                    state["deafened"] = bool(data.get("value"))
                    print(f"[Avatar] Microphone {'DEAFENED' if state['deafened'] else 'ACTIVE'}.", flush=True)
                elif data.get("type") == "choreograph_hit":
                    with _choreo_lock:
                        hit = _choreo_waiting.get(data.get("id"))
                    if hit:
                        hit.set()                                  # her hand landed: the waiting action goes ahead
                elif data.get("type") == "perch":
                    state["perched"] = bool(data.get("value"))     # she sat on / left a window (main tracks its rect)
                elif data.get("type") == "touch" and on_touch:
                    # off the event loop: the handler may speak
                    threading.Thread(target=on_touch, args=(str(data.get("reaction")),), daemon=True).start()
                elif data.get("type") == "drop" and on_drop:
                    raw = data.get("paths")
                    paths = [p for p in (raw if isinstance(raw, list) else []) if isinstance(p, str)][:50]
                    text = data.get("text") if isinstance(data.get("text"), str) else None
                    threading.Thread(target=on_drop, args=(paths, text), daemon=True).start()
            except Exception as e:
                print(f"[Avatar] Bad message: {e}", flush=True)
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        _clients.discard(ws)


async def _serve():
    global _loop
    _loop = asyncio.get_running_loop()
    async with websockets.serve(_handler, config.WS_HOST, config.WS_PORT):
        await asyncio.Future()


def _launch_command() -> list:
    """How to start the avatar. Electron itself when it is installed (one process tree, nothing in between);
    otherwise through npm, as before."""
    exe = config.AVATAR_DIR / "node_modules" / "electron" / "dist" / "electron.exe"
    if exe.exists():
        return [str(exe), "."]
    return ["npm.cmd" if os.name == "nt" else "npm", "start"]


def start():
    global _proc
    threading.Thread(target=lambda: asyncio.run(_serve()), daemon=True).start()
    if config.LAUNCH_AVATAR and config.AVATAR_DIR.exists():
        try:
            env = dict(os.environ)
            env.pop("ELECTRON_RUN_AS_NODE", None)      # set by some editors' terminals: Electron would start as plain node
            # tied to this process (core/procs.py): the avatar and its helper processes end when she does,
            # even if Python is killed. Before, "npm start" through a shell left them all running.
            _proc = procs.launch(_launch_command(), cwd=str(config.AVATAR_DIR), env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("[Avatar] Desktop buddy launched.", flush=True)
        except Exception as e:
            print(f"[Avatar] Could not launch desktop buddy: {e}", flush=True)


def stop():
    """Close the avatar we launched (one he started himself is left alone)."""
    global _proc
    proc, _proc = _proc, None
    procs.stop(proc)


async def _send_one(ws, msg: str):
    try:
        await ws.send(msg)
    except Exception:
        _clients.discard(ws)            # the avatar window went away mid-send


def send(payload: dict):
    """Thread-safe: may be called from any thread; a dead connection is dropped, never raised."""
    loop = _loop
    if not _clients or loop is None or loop.is_closed():
        return
    msg = json.dumps(payload)
    for ws in list(_clients):
        try:
            asyncio.run_coroutine_threadsafe(_send_one(ws, msg), loop)
        except RuntimeError:
            return                      # the loop is shutting down


def _screen() -> dict | None:
    """Primary screen size in the same pixel units as window rectangles (the avatar converts with it)."""
    try:
        from core import perception
        w, h = perception.screen_size()
        return {"w": w, "h": h} if w and h else None
    except Exception:
        return None


def choreograph(action: str, target_rect: dict | None = None, meta: dict | None = None,
                timeout: float | None = None) -> int:
    """She acts `action` out on screen first ("close" | "open" | "search" | "type" | "minimize" | "scroll").
    Blocks until her hand hits the target (the avatar answers choreograph_hit) or the timeout runs out,
    so the caller does the real thing on that very frame. target_rect = the window it is about, in the
    pixels of win32gui.GetWindowRect.

    Returns the id of the choreography when she played it (pass it to choreograph_end when the PC side
    of a longer action is finished), 0 when there was nothing to wait for: no avatar connected, switched
    off in settings, or it did not answer in time. The action must go ahead either way."""
    global _choreo_running
    if not getattr(config, "CHOREOGRAPHY", True) or not _clients or _loop is None or _loop.is_closed():
        return 0
    cid, hit = next(_choreo_ids), threading.Event()
    with _choreo_lock:
        _choreo_waiting[cid] = hit
        _choreo_running += 1
    try:
        send({"type": "choreograph", "id": cid, "action": action, "targetRect": target_rect,
              "screen": _screen(), "meta": meta or {}})
        limit = CHOREO_TIMEOUT.get(action, 2.0) if timeout is None else timeout
        deadline = time.time() + limit
        while not hit.wait(0.05):
            if time.time() > deadline:
                print(f"[Avatar] Choreography '{action}' got no answer in {limit:.1f}s; doing it anyway.", flush=True)
                return 0
            if not _clients:                    # the avatar window went away while we waited
                return 0
        return cid
    finally:
        with _choreo_lock:
            _choreo_waiting.pop(cid, None)
            _choreo_running -= 1


def choreograph_end(cid: int, **extra):
    """The PC side of choreography `cid` is finished (the typing is done, the page is open...)."""
    if cid:
        send({"type": "choreograph_end", "id": cid, **extra})


@contextlib.contextmanager
def choreography(action: str, target_rect: dict | None = None, meta: dict | None = None):
    """`with avatar.choreography("type"): pyautogui.write(...)`: she starts, the body runs from the moment
    her hands land, and she is told when it is over."""
    cid = choreograph(action, target_rect, meta)
    try:
        yield cid
    finally:
        choreograph_end(cid)


def choreographing() -> bool:
    """True while an action is waiting for her hand (she is visibly busy with it right now)."""
    return _choreo_running > 0


def window_target(hwnd) -> dict | None:
    """{'l','t','r','b'} of a window for a choreography, cut to the primary screen (a maximised window
    hangs a few pixels over every side). None when it is minimised, hidden or not on that screen."""
    try:
        import win32gui
        from core import perception
        if not hwnd or not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return None
        l, t, r, b = win32gui.GetWindowRect(hwnd)
        sw, sh = perception.screen_size()
        if sw and sh:
            l, t, r, b = max(l, 0), max(t, 0), min(r, sw), min(b, sh)
        if r - l < 60 or b - t < 30:
            return None
        return {"l": int(l), "t": int(t), "r": int(r), "b": int(b)}
    except Exception:
        return None


def set_mood(affect: dict):
    """Ego affect (warmth, energy, frustration, confidence, pride: 0..1) → the avatar's posture."""
    global _mood
    _mood = {"type": "mood", **{k: round(float(v), 3) for k, v in affect.items() if isinstance(v, (int, float))}}
    send(_mood)


def is_deafened() -> bool:
    return state["deafened"]
