"""
Vision: "look at this". Only ever on his request (never on a timer, never proactively).

Two engines, chosen by [behaviour] vision_engine in settings.ini:

  ocr     (default) Windows' built-in text recognition, on this PC: no internet, no key, no quota, no VRAM,
          about 0.2 s. She READS what is written on his screen (errors, code, pages, dialogs) and knows where
          each line is, so she can point at it. She cannot describe pictures.
  gemini  a screenshot goes to Gemini, which can also describe images. Uses the key's daily quota.
"""
import asyncio
import io
import re
import threading
import time

import config

ERROR_WORDS = re.compile(
    r"(traceback|exception|\berror\b|\berreur\b|errno|failed|failure|fatal|cannot |can't |could not|undefined|"
    r"not found|introuvable|denied|refus|invalid|unexpected|unresolved|segmentation fault|is not defined|"
    r"no such file|syntaxerror|typeerror|valueerror|nameerror|keyerror|indexerror|attributeerror|importerror|"
    r"modulenotfounderror|nullpointer|panic|crash|échec|\bwarning\b)", re.I)
_STRONG = re.compile(r"(traceback|exception|error\b|erreur\b|fatal|failed|is not defined|not found|denied)", re.I)
_ASKS_ERROR = re.compile(r"(error|erreur|wrong|problem|probl[eè]me|bug|crash|fail|issue|broken|not working|"
                         r"marche pas|doesn'?t work|exception|traceback)", re.I)
_WORD = re.compile(r"[^\W\d_]{4,}")
_SKIP = {"this", "that", "what", "look", "screen", "does", "mean", "with", "wrong", "here", "error", "tell", "read",
         "please", "sophia", "about", "going", "there", "have", "from", "says", "say", "regarde", "écran", "cette"}
OWN_WINDOWS = ("electron", "sophia")          # never read her own avatar window


# ───────────────────────────── screenshot ─────────────────────────────
def _grab():
    """(PIL image of the primary screen, (left, top, right, bottom) of the foreground window or None, window label)."""
    from PIL import ImageGrab
    img = ImageGrab.grab(all_screens=False)
    rect, label = None, ""
    try:
        from core import perception
        fg = perception.foreground()
        label = f"{fg['app']}: {fg['title'][:60]}" if fg.get("app") else ""
        import win32gui
        h = win32gui.GetForegroundWindow()
        if h and not any(o in (fg.get("app") or "") for o in OWN_WINDOWS):
            l, t, r, b = win32gui.GetWindowRect(h)
            l, t, r, b = max(0, l), max(0, t), min(img.width, r), min(img.height, b)
            if r - l >= 300 and b - t >= 150:
                rect = (l, t, r, b)
    except Exception:
        pass
    return img, rect, label


# ───────────────────────────── engine: Windows OCR ─────────────────────────────
def _ocr(img) -> list[dict]:
    """[{'text', 'x', 'y', 'w', 'h'}] in image pixels, top to bottom."""
    from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter
    img = img.convert("RGBA")
    writer = DataWriter()
    writer.write_bytes(img.tobytes())
    bitmap = SoftwareBitmap.create_copy_with_alpha_from_buffer(
        writer.detach_buffer(), BitmapPixelFormat.RGBA8, img.width, img.height, BitmapAlphaMode.PREMULTIPLIED)
    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        raise RuntimeError("Windows has no text-recognition language installed")

    async def run():
        return await engine.recognize_async(bitmap)
    result = asyncio.run(run())
    lines = []
    for line in result.lines:
        boxes = [w.bounding_rect for w in line.words]
        if not boxes or not line.text.strip():
            continue
        x0, y0 = min(b.x for b in boxes), min(b.y for b in boxes)
        x1, y1 = max(b.x + b.width for b in boxes), max(b.y + b.height for b in boxes)
        lines.append({"text": line.text.strip(), "x": float(x0), "y": float(y0), "w": float(x1 - x0), "h": float(y1 - y0)})
    return _merge_rows(lines)


def _merge_rows(parts: list[dict]) -> list[dict]:
    """The recogniser cuts one visual line into pieces at wide gaps (after a comma, around '='). Put pieces that
    sit on the same row and close together back into one line, so 'NameError: ...' or 'File x, line 12' stay whole."""
    parts = sorted(parts, key=lambda l: (l["y"] + l["h"] / 2, l["x"]))
    rows: list[list[dict]] = []
    for p in parts:
        mid = p["y"] + p["h"] / 2
        if rows and abs((rows[-1][0]["y"] + rows[-1][0]["h"] / 2) - mid) < 0.6 * max(p["h"], rows[-1][0]["h"]):
            rows[-1].append(p)
        else:
            rows.append([p])
    lines = []
    for row in rows:
        row.sort(key=lambda l: l["x"])
        cur = dict(row[0])
        for p in row[1:]:
            if p["x"] - (cur["x"] + cur["w"]) < 4 * max(p["h"], cur["h"]):     # same sentence, not another column
                right, bottom = max(cur["x"] + cur["w"], p["x"] + p["w"]), max(cur["y"] + cur["h"], p["y"] + p["h"])
                cur["text"] += " " + p["text"]
                cur["y"] = min(cur["y"], p["y"])
                cur["w"], cur["h"] = right - cur["x"], bottom - cur["y"]
            else:
                lines.append(cur)
                cur = dict(p)
        lines.append(cur)
    return lines


def find_target(lines: list[dict], question: str) -> dict | None:
    """The line she should point at: the error if there is one, else the line that best matches his words."""
    asked = {w.lower() for w in _WORD.findall(question or "")} - _SKIP
    about_error = bool(_ASKS_ERROR.search(question or "")) or not asked

    def by_words():
        best, score = None, 0
        for l in lines:
            s = sum(1 for w in asked if w in l["text"].lower())
            if s > score:
                best, score = l, s
        return best
    if not about_error:                       # he asked about something specific: that line, not the nearest error
        found = by_words()
        if found is not None:
            return found
    errors = [l for l in lines if ERROR_WORDS.search(l["text"]) and len(l["text"]) >= 8]
    if errors:
        strong = [l for l in errors if _STRONG.search(l["text"])]
        pool = strong or errors
        # the LAST strong error line is usually the actual message (a traceback ends with it)
        return max(pool, key=lambda l: (bool(re.search(r"\w+(Error|Exception)\b", l["text"])), l["y"]))
    return by_words() if asked else None


def _excerpt(lines: list[dict], target: dict | None, budget: int = 1400) -> str:
    """The text worth giving the brain: around the target line if there is one, else the top of the window."""
    texts = [l["text"] for l in lines]
    if target is not None:
        i = lines.index(target)
        lo, hi = max(0, i - 6), min(len(lines), i + 5)
        picked = [(">> " if j == i else "") + texts[j] for j in range(lo, hi)]
    else:
        picked = texts
    out, used = [], 0
    for t in picked:
        if used + len(t) + 1 > budget:
            break
        out.append(t)
        used += len(t) + 1
    return "\n".join(out)


def read(question: str) -> dict | None:
    """Read his screen locally. {'text', 'window', 'target': {'text', 'x','y','w','h' as fractions of the screen} | None}
    or None if it could not be read."""
    t0 = time.time()
    try:
        img, rect, label = _grab()
        crop = img.crop(rect) if rect else img
        ox, oy = (rect[0], rect[1]) if rect else (0, 0)
        lines = _ocr(crop)
    except Exception as e:
        print(f"[Vision] could not read the screen: {type(e).__name__}: {e}", flush=True)
        return None
    target = find_target(lines, question)
    where = None
    if target is not None:
        where = {"text": target["text"][:120],
                 "x": round((target["x"] + ox) / img.width, 4), "y": round((target["y"] + oy) / img.height, 4),
                 "w": round(target["w"] / img.width, 4), "h": round(target["h"] / img.height, 4)}
    print(f"[Vision] read {len(lines)} lines in {time.time() - t0:.2f}s"
          + (f"; pointing at: {target['text'][:60]!r}" if target else ""), flush=True)
    return {"text": _excerpt(lines, target), "window": label, "target": where, "lines": len(lines)}


# ───────────────────────────── engine: Gemini (optional) ─────────────────────────────
PROMPT = ("This is a screenshot of his computer screen. He asked: \"{question}\".\n"
          "Answer only what is useful for his question, in at most three short sentences, plain text. "
          "If there is an error message, read it exactly and say what it most likely means and the first thing to try. "
          "If what he asks about is not visible, say so. Do not describe the desktop in general.")


def _screenshot_jpeg(max_width: int = 1600) -> bytes:
    img = _grab()[0].convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, int(img.height * max_width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def look(question: str, timeout: float = 25.0) -> str | None:
    """Gemini's answer about his screen, or None when it cannot look (no key, offline, quota, error)."""
    if not config.GEMINI_API_KEY:
        return None
    box = {}

    def run():
        try:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=int(timeout * 1000)))
            image = types.Part.from_bytes(data=_screenshot_jpeg(), mime_type="image/jpeg")
            resp = client.models.generate_content(model=config.VISION_MODEL,
                                                  contents=[image, PROMPT.format(question=question.strip()[:300])])
            box["text"] = (resp.text or "").strip()
        except Exception as e:
            box["error"] = e
    worker = threading.Thread(target=run, daemon=True)
    t0 = time.time()
    worker.start()
    worker.join(timeout)
    if worker.is_alive() or "error" in box:
        print(f"[Vision] Gemini could not look: {box.get('error', 'no answer in time')}", flush=True)
        return None
    print(f"[Vision] Gemini looked in {time.time() - t0:.1f}s", flush=True)
    return box.get("text") or None
