"""
What he hands her: a file, a folder, a link or some text dragged onto her avatar.

She keeps it "in her hands" for the next few turns, so "open it", "read it", "summarise it" and
"what is this" mean that thing. Everything is read locally: plain text and code directly, PDF with pypdf
(if installed), Word .docx from its own zip, pictures through the Windows text recognition that "look at
this" already uses. Nothing is uploaded; only a capped excerpt goes to the brain as a note.

    HANDS.take(paths, text)   the avatar sent a drop           → the item, or None
    HANDS.offer(lang)         what she says as she takes it
    HANDS.turn(text)          he said something: CommandResult if it is about the item, else None
    HANDS.hint()              a reminder for the brain while she still holds something
"""
import html
import os
import re
import subprocess
import threading
import time
import webbrowser
import zipfile
from pathlib import Path
from urllib.parse import urlparse

from core.commands import CommandResult

HOLD_SEC = 15 * 60             # she puts it down after this long...
HOLD_TURNS = 6                 # ...or after this many things he said
FRESH_TURNS = 2                # right after the drop even a bare "what is this" means the item
BUDGET = 4000                  # characters of the content the brain gets
MAX_BYTES = 25 * 1024 * 1024   # bigger files are not read (she can still open them)

TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".yaml", ".yml",
            ".ini", ".cfg", ".conf", ".toml", ".env", ".py", ".pyw", ".ipynb", ".js", ".mjs", ".ts", ".tsx", ".jsx",
            ".html", ".htm", ".css", ".scss", ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs", ".php",
            ".rb", ".swift", ".sql", ".sh", ".bat", ".cmd", ".ps1", ".tex", ".srt", ".vtt", ".gitignore"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
# Opening these RUNS them. She shows the file in its folder instead of starting it.
RUNS_EXT = {".exe", ".msi", ".bat", ".cmd", ".com", ".scr", ".ps1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh",
            ".hta", ".lnk", ".reg", ".jar", ".py", ".pyw", ".cpl", ".msc", ".pif", ".url"}
KIND_WORDS = {".pdf": "a PDF", ".docx": "a Word document", ".doc": "a Word document", ".txt": "a text file",
              ".md": "a Markdown file", ".py": "a Python file", ".js": "a JavaScript file", ".json": "a JSON file",
              ".csv": "a CSV table", ".xlsx": "an Excel sheet", ".pptx": "a PowerPoint", ".html": "a web page",
              ".zip": "a zip archive", ".mp3": "a sound file", ".wav": "a sound file", ".mp4": "a video",
              ".exe": "a program", ".log": "a log file", ".ipynb": "a notebook"}

_NOUN = (r"(?:(?:the|this|that|my) (?:file|document|doc|pdf|image|picture|photo|folder|link|text|page|thing)"
         r"|what i (?:gave|handed|dropped|sent) you|le fichier|le document|l'image|le dossier|le lien|le texte)")
_REF = rf"(?:it|this|that|them|these|ça|ca|{_NOUN})"
_POLITE = r"(?:(?:can|could|would) you |please |now |ok(?:ay)?,? |so,? |s'il te pla[iî]t,? |tu peux )*"
OPEN_IT = re.compile(rf"^{_POLITE}(?:open|launch|show me|show|ouvre|montre[- ]moi|montre)\s+{_REF}\b", re.I)
# "read / summarise / translate it" is about the item; vaguer verbs only when he names it ("explain the file")
READ_IT = re.compile(
    rf"\b(?:read|summari[sz]e|sum|translate|proofread|r[ée]sume|lis|traduis)\b(?:\s+\w+){{0,3}}?\s+{_REF}\b"
    rf"|\b(?:explain|describe|analy[sz]e|review|check|go through|look at|explique|d[ée]cris|regarde)\b"
    rf"(?:\s+\w+){{0,3}}?\s+{_NOUN}\b"
    r"|^(?:read|summari[sz]e|explain|translate|r[ée]sume|lis)(?: it| ça)?(?: please| for me| to me| out loud| aloud)*$"
    r"|\bwhat(?:'s| is| does| do)\b.*\b(?:in it|inside|in (?:the|this|that) (?:file|document|pdf|folder)|"
    r"(?:the|this|that) (?:file|document|pdf|picture|image|text|link) (?:say|about|contain)|it say|it about)\b"
    r"|\bwhat did i (?:just )?(?:give|hand|drop|send) you\b|\bwhat (?:are|were) you holding\b", re.I)
WHAT_IS_THIS = re.compile(r"\b(?:what(?:'s| is| does)|qu'est[- ]ce que c'est|c'est quoi)\b.*\b(?:this|that|it|ça|ca)\b"
                          r"|^(?:what is it|what's this|what's that|c'est quoi)$", re.I)
NOT_THE_ITEM = re.compile(r"\b(?:screen|window|error|écran|fen[eê]tre|erreur|time|weather|heure|météo)\b", re.I)
PUT_DOWN = re.compile(r"\b(?:never ?mind|forget (?:it|about it|the file)|put it (?:down|away)|drop it|laisse tomber|"
                      r"oublie(?: ça)?)\b", re.I)
SUMMARY = re.compile(r"\b(?:summari[sz]e|sum up|summary|r[ée]sum[eé]|gist|short version|tl;?dr)\b", re.I)


class Unreadable(Exception):
    """She cannot read this one; str(e) says why, in words for the brain."""


def _startfile(path: str):
    os.startfile(path)                                    # the user's own default program for it


def _reveal(path: str):
    subprocess.Popen(["explorer", "/select,", path])      # show it in its folder, selected, without running it


def _open_url(url: str):
    webbrowser.open(url)


def _spoken_name(p: Path) -> str:
    """A file name she can say: 'report_final-v2.pdf' → 'report final v2'."""
    stem = re.sub(r"[_\-.]+", " ", p.stem if p.suffix else p.name).strip()
    return re.sub(r"\s{2,}", " ", stem)[:60] or "something without a name"


def _clip(text: str, budget: int = BUDGET) -> tuple[str, str]:
    """(text within the budget, a word about what was left out)."""
    text = re.sub(r"[ \t]+\n", "\n", text.replace("\r\n", "\n").replace("\x00", ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= budget:
        return text, ""
    head, tail = text[:budget * 3 // 4], text[-(budget // 4):]
    return (head + "\n[...]\n" + tail,
            f" It is long ({len(text):,} characters): you only have its beginning and its end, so say that you "
            "skimmed it.")


def _read_plain(p: Path) -> str:
    raw = p.read_bytes()[:400_000]
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def _looks_like_text(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            chunk = f.read(4096)
    except OSError:
        return False
    if not chunk or b"\x00" in chunk:
        return False
    try:
        chunk.decode("utf-8")
        return True
    except UnicodeDecodeError as e:
        return e.start > len(chunk) - 4                   # only a character cut in half at the end


def _read_pdf(p: Path, budget: int) -> tuple[str, str]:
    try:
        import pypdf
    except ImportError:
        raise Unreadable("no PDF reader is installed on this PC, so you cannot read PDF files; you can open it for him")
    try:
        reader = pypdf.PdfReader(str(p))
        if reader.is_encrypted and not reader.decrypt(""):
            raise Unreadable("the PDF is locked with a password")
        pages, parts, size = len(reader.pages), [], 0
        for page in reader.pages:
            t = page.extract_text() or ""
            parts.append(t)
            size += len(t)
            if size > budget * 2:
                break
    except Unreadable:
        raise
    except Exception as e:
        raise Unreadable(f"the PDF could not be read ({type(e).__name__})")
    text = "\n".join(parts).strip()
    if len(text) < 20:
        raise Unreadable("the PDF has no text in it (it is probably scanned pictures); you can open it for him")
    return text, f" It is a PDF of {pages} page{'s' if pages != 1 else ''}; you read the first {len(parts)}."


def _read_docx(p: Path) -> str:
    try:
        with zipfile.ZipFile(p) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    except Exception as e:
        raise Unreadable(f"the Word document could not be opened ({type(e).__name__})")
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", "\t", xml)
    return html.unescape(re.sub(r"<[^>]+>", "", xml))


def _read_image(p: Path) -> str:
    try:
        from PIL import Image
        from core import vision
        img = Image.open(p)
        img.load()
        if max(img.size) > 2600:
            img.thumbnail((2600, 2600))
        lines = vision._ocr(img)
    except Exception as e:
        raise Unreadable(f"the picture could not be read ({type(e).__name__})")
    text = "\n".join(l["text"] for l in lines).strip()
    if not text:
        raise Unreadable("it is a picture with no readable text in it, and you can read text only, not describe "
                         "pictures; you can open it for him")
    return text


def extract(item: dict, budget: int = BUDGET) -> tuple[str, str]:
    """(content for the brain, a remark about it). Raises Unreadable with the reason when she cannot read it."""
    kind = item["kind"]
    if kind == "text":
        text, cut = _clip(item["text"], budget)
        return text, cut
    if kind == "url":
        raise Unreadable(f"it is a link ({item['text'][:200]}); you cannot read web pages from here, but you can "
                         "open it in his browser")
    p = Path(item["path"])
    if not p.exists():
        raise Unreadable("the file is not there any more (moved or deleted)")
    if kind == "folder":
        try:
            names = sorted(os.listdir(p))
        except OSError as e:
            raise Unreadable(f"the folder could not be listed ({type(e).__name__})")
        shown = ", ".join(names[:40]) or "nothing"
        return shown, f" It is a folder with {len(names)} item{'s' if len(names) != 1 else ''}; these are their names."
    size = p.stat().st_size
    if size > MAX_BYTES:
        raise Unreadable(f"the file is too big to read ({size / 1e6:.0f} MB); you can open it for him")
    if size == 0:
        raise Unreadable("the file is empty")
    ext = p.suffix.lower()
    note = ""
    if ext == ".pdf":
        text, note = _read_pdf(p, budget)
    elif ext == ".docx":
        text = _read_docx(p)
    elif ext in IMAGE_EXT:
        text = _read_image(p)
        note = " It is a picture: this is the text you could read in it, and the reading may contain small mistakes."
    elif ext in TEXT_EXT or _looks_like_text(p):
        text = _read_plain(p)
    else:
        raise Unreadable(f"you cannot read this kind of file ({ext or 'no extension'}); you can open it for him")
    if not text.strip():
        raise Unreadable("there is no text in it")
    text, cut = _clip(text, budget)
    return text, note + cut


class Hands:
    def __init__(self):
        self._lock = threading.Lock()
        self.item: dict | None = None

    # ── taking ────────────────────────────────────────────────────────────────
    def take(self, paths=None, text=None) -> dict | None:
        """The avatar reported a drop. Returns what she now holds, or None if there was nothing usable."""
        item = None
        real = []
        for raw in (paths or [])[:50]:
            try:
                p = Path(str(raw))
                if p.is_absolute() and p.exists():
                    real.append(p)
            except (OSError, ValueError):
                continue
        if real:
            p = real[0]
            folder = p.is_dir()
            item = {"kind": "folder" if folder else "file", "path": str(p), "name": p.name,
                    "ext": "" if folder else p.suffix.lower(), "count": len(real),
                    "label": f"the folder '{p.name}'" if folder else f"the file '{p.name}'"}
        elif isinstance(text, str) and text.strip():
            t = text.strip()
            first = t.split()[0]
            parsed = urlparse(first)
            if len(t.split()) == 1 and parsed.scheme in ("http", "https") and parsed.netloc:
                item = {"kind": "url", "text": first, "name": parsed.netloc, "count": 1,
                        "label": f"a link to {parsed.netloc}"}
            else:
                words = len(t.split())
                item = {"kind": "text", "text": t[:200_000], "name": "some text", "count": 1,
                        "label": f"some text ({words} word{'s' if words != 1 else ''})"}
        if item is None:
            return None
        item.update(at=time.time(), turns=0)
        with self._lock:
            self.item = item
        return item

    def current(self) -> dict | None:
        with self._lock:
            it = self.item
            if it and (time.time() - it["at"] > HOLD_SEC or it["turns"] >= HOLD_TURNS):
                self.item = it = None
            return it

    def release(self):
        with self._lock:
            self.item = None

    # ── what she says as she takes it ─────────────────────────────────────────
    def offer(self, lang: str = "en") -> str:
        it = self.current()
        if not it:
            return ""
        g = "ar" if lang in ("ar", "ary", "ary_latn") else lang
        kind = it["kind"]
        if kind == "url":
            return {"fr": f"Un lien vers {it['name']}. Tu veux que je l'ouvre ?",
                    "ar": f"رابط ديال {it['name']}. نحلو ليك؟"}.get(g, f"A link to {it['name']}. Want me to open it?")
        if kind == "text":
            return {"fr": "Du texte. Je te le lis ou je te le résume ?",
                    "ar": "شي كتابة. نقراها ليك ولا نلخصها؟"}.get(g, "Some text. Want me to read it or summarise it?")
        name = _spoken_name(Path(it["path"]))
        if kind == "folder":
            return {"fr": f"Le dossier {name}. Je l'ouvre, ou je te dis ce qu'il y a dedans ?",
                    "ar": f"الدوسي {name}. نحلو ولا نقول ليك شنو فيه؟"}.get(
                        g, f"The folder {name}. Want me to open it, or tell you what is inside?")
        what = KIND_WORDS.get(it["ext"]) or ("a picture" if it["ext"] in IMAGE_EXT else
                                              f"a {it['ext'][1:]} file" if it["ext"] else "a file")
        more = it["count"] - 1
        if g == "fr":
            lead = f"{name}." if more < 1 else f"{it['count']} fichiers. Je tiens le premier, {name}."
            return lead + " Je l'ouvre, je le lis ou je le résume ?"
        if g == "ar":
            lead = f"{name}." if more < 1 else f"{it['count']} ديال الفيشيات. شديت اللول، {name}."
            return lead + " نحلو، نقراه ولا نلخصو؟"
        lead = f"{name}, {what}." if more < 1 else f"{it['count']} files. I am holding the first one, {name}, {what}."
        return lead + " Want me to open it, read it, or summarise it?"

    # ── he says something while she holds it ──────────────────────────────────
    def turn(self, text: str) -> CommandResult | None:
        """CommandResult when his sentence is about the thing in her hands, else None (and one turn passes)."""
        it = self.current()
        if not it:
            return None
        low = text.strip().rstrip("?.! ").strip()
        fresh = it["turns"] < FRESH_TURNS
        it["turns"] += 1
        if PUT_DOWN.search(low):
            self.release()
            return None
        if OPEN_IT.search(low):
            return self._open(it)
        about = not NOT_THE_ITEM.search(low) and (READ_IT.search(low) or (fresh and WHAT_IS_THIS.search(low)))
        if about:
            it["turns"] = min(it["turns"], FRESH_TURNS)       # they are talking about it: she keeps holding it
            return self._read(it, text)
        return None

    def hint(self) -> str | None:
        """While she holds something: a reminder for the brain, so a loosely worded question still lands."""
        it = self.current()
        if not it or it["turns"] > FRESH_TURNS + 1:       # only for the first few sentences: later it would nag
            return None
        return (f"background only: you are still holding {it['label']} that he dragged onto you a moment ago. Only if "
                "he is talking about it, tell him you can open it, read it or summarise it when he says so; if he is "
                "talking about anything else, answer that and do not mention the file")

    def _open(self, it: dict) -> CommandResult:
        try:
            if it["kind"] == "text":
                return CommandResult(True, "handed", note="he asked you to open what he handed you, but it is just "
                                     "text, there is nothing to open; offer to read or summarise it instead")
            if it["kind"] == "url":
                _open_url(it["text"])
                return CommandResult(True, "handed_open", note=f"You opened the link to {it['name']} in his browser")
            p = Path(it["path"])
            if not p.exists():
                self.release()
                return CommandResult(True, "handed", note=f"you could not open {it['name']}: it is not there any more")
            if it["kind"] == "file" and it["ext"] in RUNS_EXT:
                _reveal(str(p))
                return CommandResult(True, "handed", note=(
                    f"{it['name']} is a program or script, and opening it would run it. You did not run it: you "
                    "showed it in its folder instead, and he can double-click it himself. Tell him that in one "
                    "short sentence"))
            _startfile(str(p))
            return CommandResult(True, "handed_open", note=f"You opened {it['name']} for him")
        except Exception as e:
            return CommandResult(True, "handed", note=f"you could not open {it['name']} ({type(e).__name__}: {str(e)[:80]})")

    def _read(self, it: dict, asked: str) -> CommandResult:
        try:
            content, remark = extract(it)
        except Unreadable as e:
            return CommandResult(True, "handed", note=f"He asks about {it['label']} that he handed you, but {e}. "
                                 "Tell him that in one or two short sentences.")
        except Exception as e:
            return CommandResult(True, "handed", note=f"you could not read {it['label']} ({type(e).__name__})")
        if SUMMARY.search(asked):
            how = "Summarise it for him in two or three short spoken sentences: what it is and its main points."
        elif WHAT_IS_THIS.search(asked) and not READ_IT.search(asked):
            how = "Tell him what it is and what it is about, in one or two short sentences."
        else:
            how = ("Answer what he asked from it, briefly and in your own words. If he asked you to read it, give "
                   "the gist of its beginning; never read it all out.")
        more = f" (He dropped {it['count']} files; you hold only the first.)" if it.get("count", 1) > 1 else ""
        return CommandResult(True, "handed", note=(
            f"you are holding {it['label']} that he dragged onto you, and you have just read it.{remark}{more} {how} "
            f"Its content:\n{content}"))


HANDS = Hands()
