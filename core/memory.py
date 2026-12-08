"""
Long-term memory in SQLite — the memory that grows.

  turns      – every exchange (short-term context, training data)
  facts      – durable facts about the user, extracted after each exchange       (semantic)
  episodes   – "what happened" summaries of ~30 min of conversation + a lesson   (episodic / autobiographical)
  relations  – (subject, relation, object) triples: Meriem –sister– Taha        (graph)
  outcomes   – what she did, whether it worked, and what she learned             (autobiographical)
  events     – activity log → habit summary
  embeddings – float16 vectors for facts / episodes / lessons (core/recall.py)   (vector)

Retrieval for the prompt = vector similarity when the embedder is up, keyword overlap otherwise,
always with a recency bonus. Everything stays on the CPU.
"""
import datetime
import json
import re
import sqlite3
import threading

import numpy as np

import config

_WORD = re.compile(r"[\w؀-ۿ']+")
_STOP = set("the a an is are and i you he she we they it not for with that this my your of to in on at "
            "le la les des une un est et je tu il elle nous vous de du au aux que qui dans sur pour pas "
            "في من على إلى عن أن هذا هذه ديال واش".split())


def _tokens(text: str) -> set:
    return {w.lower() for w in _WORD.findall(text or "") if w.lower() not in _STOP and len(w) > 2}


class Memory:
    def __init__(self, db_path=None, recall=None):
        self.path = str(db_path or config.DB_PATH)
        self.recall = recall                     # core.recall.Recall or None
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init()

    def _init(self):
        with self._lock, self._conn:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY, ts TEXT, role TEXT, text TEXT, lang TEXT, speaker TEXT);
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY, ts TEXT, text TEXT UNIQUE, source TEXT, hits INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, ts TEXT, kind TEXT, data TEXT);
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY, start TEXT, end TEXT, summary TEXT, lesson TEXT, people TEXT,
                    mood TEXT, lang TEXT, turn_from INTEGER, turn_to INTEGER);
                CREATE TABLE IF NOT EXISTS relations (
                    id INTEGER PRIMARY KEY, ts TEXT, subject TEXT, relation TEXT, object TEXT,
                    UNIQUE(subject, relation, object));
                CREATE TABLE IF NOT EXISTS outcomes (
                    id INTEGER PRIMARY KEY, ts TEXT, action TEXT, success INTEGER, detail TEXT, lesson TEXT);
                CREATE TABLE IF NOT EXISTS embeddings (
                    kind TEXT, ref_id INTEGER, vec BLOB, PRIMARY KEY(kind, ref_id));
            """)

        # older databases: remember how reliably each line was heard (1.0 = typed / certain)
        with self._lock, self._conn:
            try:
                self._conn.execute("ALTER TABLE turns ADD COLUMN conf REAL DEFAULT 1.0")
            except sqlite3.OperationalError:
                pass                                   # the column is already there

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now().isoformat(timespec="seconds")

    # ── embeddings ────────────────────────────────────────────────────────────
    def _embed_store(self, kind: str, ref_id: int, text: str):
        if not (self.recall and self.recall.ok):
            return
        try:
            vec = self.recall.embed(text, "passage")[0]
            with self._lock, self._conn:
                self._conn.execute("INSERT OR REPLACE INTO embeddings(kind, ref_id, vec) VALUES (?,?,?)",
                                   (kind, ref_id, self.recall.to_blob(vec)))
        except Exception as e:
            print(f"[Memory] embed failed: {e}", flush=True)

    def embed_missing(self):
        """Backfill vectors for rows stored before the embedder was ready (run in a thread)."""
        if not (self.recall and self.recall.ok):
            return 0
        n = 0
        for kind, table, col in (("fact", "facts", "text"), ("episode", "episodes", "summary"), ("lesson", "outcomes", "lesson")):
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT t.id, t.{col} AS txt FROM {table} t LEFT JOIN embeddings e ON e.kind=? AND e.ref_id=t.id "
                    f"WHERE e.ref_id IS NULL AND t.{col} IS NOT NULL AND t.{col} != ''", (kind,)).fetchall()
            for r in rows:
                self._embed_store(kind, r["id"], r["txt"])
                n += 1
        return n

    def semantic_search(self, query: str, kinds=("fact", "episode", "lesson"), k: int = 6) -> list[tuple[float, str, str]]:
        """[(score, kind, text)] best matches across memory kinds."""
        if not (self.recall and self.recall.ok):
            return []
        q = self.recall.embed(query, "query")
        if q is None:
            return []
        q = q[0]
        with self._lock:
            rows = self._conn.execute("SELECT kind, ref_id, vec FROM embeddings WHERE kind IN (%s)" %
                                      ",".join("?" * len(kinds)), tuple(kinds)).fetchall()
        if not rows:
            return []
        vecs = np.stack([self.recall.from_blob(r["vec"]) for r in rows])
        scores = vecs @ q
        order = np.argsort(-scores)[:k]
        out = []
        for i in order:
            r = rows[int(i)]
            txt = self._text_of(r["kind"], r["ref_id"])
            if txt:
                out.append((float(scores[i]), r["kind"], txt))
        return out

    def _text_of(self, kind: str, ref_id: int) -> str | None:
        table, col = {"fact": ("facts", "text"), "episode": ("episodes", "summary"), "lesson": ("outcomes", "lesson")}[kind]
        with self._lock:
            r = self._conn.execute(f"SELECT {col} AS t FROM {table} WHERE id=?", (ref_id,)).fetchone()
        return r["t"] if r else None

    # ── turns ─────────────────────────────────────────────────────────────────
    def add_turn(self, role: str, text: str, lang: str = "en", speaker: str | None = None, conf: float = 1.0) -> int:
        if lang in ("ary", "ary_latn"):
            lang = "ar"
        with self._lock, self._conn:
            cur = self._conn.execute("INSERT INTO turns(ts, role, text, lang, speaker, conf) VALUES (?,?,?,?,?,?)",
                                     (self._now(), role, text, lang, speaker or config.USER_NAME, float(conf)))
            return cur.lastrowid

    def recent_turns(self, n_exchanges: int, lang: str | None = None) -> list[dict]:
        with self._lock:
            if lang:
                rows = self._conn.execute("SELECT role, text FROM turns WHERE lang=? ORDER BY id DESC LIMIT ?",
                                          (lang, n_exchanges * 2)).fetchall()
            else:
                rows = self._conn.execute("SELECT role, text FROM turns ORDER BY id DESC LIMIT ?", (n_exchanges * 2,)).fetchall()
        rows = list(reversed(rows))
        while rows and rows[0]["role"] != "user":
            rows.pop(0)
        return [dict(r) for r in rows]

    def turns_since(self, turn_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT id, ts, role, text, lang, speaker, conf FROM turns WHERE id > ? ORDER BY id", (turn_id,)).fetchall()
        return [dict(r) for r in rows]

    def last_turn_id(self) -> int:
        with self._lock:
            r = self._conn.execute("SELECT MAX(id) AS m FROM turns").fetchone()
        return int(r["m"] or 0)

    # ── facts ─────────────────────────────────────────────────────────────────
    def add_fact(self, text: str, source: str = "conversation") -> bool:
        text = text.strip().rstrip(".") + "."
        new_tokens = _tokens(text)
        with self._lock:
            for row in self._conn.execute("SELECT id, text FROM facts").fetchall():
                old = _tokens(row["text"])
                if old and len(new_tokens & old) / max(len(new_tokens | old), 1) > 0.7:
                    return False
            with self._conn:
                cur = self._conn.execute("INSERT OR IGNORE INTO facts(ts, text, source) VALUES (?,?,?)",
                                         (self._now(), text, source))
                fid = cur.lastrowid
        print(f"[Memory] + {text}", flush=True)
        if fid:
            threading.Thread(target=self._embed_store, args=("fact", fid, text), daemon=True).start()
        return True

    def relevant_facts(self, query: str, limit: int) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT id, text, ts FROM facts ORDER BY id DESC").fetchall()
        if not rows:
            return []
        q = _tokens(query)
        scored = []
        for i, r in enumerate(rows):
            scored.append((len(q & _tokens(r["text"])) * 10 + 1.0 / (1 + i), r["text"]))
        scored.sort(reverse=True)
        return [t for _, t in scored[:limit]]

    def all_facts(self) -> list[str]:
        with self._lock:
            return [r["text"] for r in self._conn.execute("SELECT text FROM facts ORDER BY id").fetchall()]

    def forget(self, pattern: str) -> int:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM facts WHERE text LIKE ?", (f"%{pattern}%",)).rowcount

    # ── relations (graph) ─────────────────────────────────────────────────────
    def add_relation(self, subject: str, relation: str, obj: str) -> bool:
        subject, relation, obj = subject.strip().title(), relation.strip().lower(), obj.strip().title()
        if not subject or not relation or not obj:
            return False
        with self._lock, self._conn:
            cur = self._conn.execute("INSERT OR IGNORE INTO relations(ts, subject, relation, object) VALUES (?,?,?,?)",
                                     (self._now(), subject, relation, obj))
            if cur.rowcount:
                print(f"[Memory] + {subject} —{relation}— {obj}", flush=True)
            return bool(cur.rowcount)

    def relations_about(self, names) -> list[str]:
        names = [n.title() for n in names if n]
        if not names:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT subject, relation, object FROM relations WHERE subject IN (%s) OR object IN (%s)" %
                (",".join("?" * len(names)), ",".join("?" * len(names))), tuple(names) * 2).fetchall()
        return [f"{r['subject']} is {config.USER_NAME}'s {r['relation']}" if r["object"] == config.USER_NAME.title()
                else f"{r['subject']} — {r['relation']} — {r['object']}" for r in rows]

    def known_names(self) -> set:
        with self._lock:
            rows = self._conn.execute("SELECT subject, object FROM relations").fetchall()
        return {r["subject"] for r in rows} | {r["object"] for r in rows}

    # ── episodes (episodic / autobiographical) ────────────────────────────────
    def add_episode(self, start: str, end: str, summary: str, lesson: str | None, people: list, mood: str | None,
                    lang: str, turn_from: int, turn_to: int) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO episodes(start, end, summary, lesson, people, mood, lang, turn_from, turn_to) VALUES (?,?,?,?,?,?,?,?,?)",
                (start, end, summary, lesson, json.dumps(people, ensure_ascii=False), mood, lang, turn_from, turn_to))
            eid = cur.lastrowid
        print(f"[Memory] episode: {summary}", flush=True)
        threading.Thread(target=self._embed_store, args=("episode", eid, summary), daemon=True).start()
        return eid

    def last_episode_turn(self) -> int:
        with self._lock:
            r = self._conn.execute("SELECT MAX(turn_to) AS m FROM episodes").fetchone()
        return int(r["m"] or 0)

    def recent_episodes(self, n: int = 3) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT start, end, summary, lesson, mood FROM episodes ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def episodes_text(self, n: int = 3) -> str:
        eps = self.recent_episodes(n)
        if not eps:
            return ""
        now = datetime.datetime.now()
        lines = []
        for e in eps:
            try:
                t = datetime.datetime.fromisoformat(e["start"])
                when = "earlier today" if t.date() == now.date() else "yesterday" if (now.date() - t.date()).days == 1 else t.strftime("on %A")
            except Exception:
                when = "before"
            lines.append(f"{when} at {e['start'][11:16]}: {e['summary']}")
        return "What Sophia remembers from recent conversations:\n- " + "\n- ".join(lines)

    # ── outcomes (what she did and learned) ───────────────────────────────────
    def add_outcome(self, action: str, success, detail: str, lesson: str | None = None) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute("INSERT INTO outcomes(ts, action, success, detail, lesson) VALUES (?,?,?,?,?)",
                                     (self._now(), action, None if success is None else int(bool(success)), detail, lesson))
            oid = cur.lastrowid
        if lesson:
            threading.Thread(target=self._embed_store, args=("lesson", oid, lesson), daemon=True).start()
        return oid

    def lessons(self, n: int = 3) -> list[str]:
        with self._lock:
            rows = self._conn.execute("SELECT lesson FROM outcomes WHERE lesson IS NOT NULL ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [r["lesson"] for r in rows]

    def success_rate(self, action: str) -> tuple[int, int]:
        with self._lock:
            r = self._conn.execute("SELECT SUM(success) AS ok, COUNT(*) AS n FROM outcomes WHERE action=? AND success IS NOT NULL", (action,)).fetchone()
        return int(r["ok"] or 0), int(r["n"] or 0)

    # ── events & habits ───────────────────────────────────────────────────────
    def log_event(self, kind: str, data=None):
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO events(ts, kind, data) VALUES (?,?,?)",
                               (self._now(), kind, json.dumps(data, ensure_ascii=False) if data is not None else None))

    def habit_summary(self) -> str:
        with self._lock:
            hours = self._conn.execute("SELECT substr(ts,12,2) AS h, COUNT(*) c FROM events WHERE kind='heard' GROUP BY h ORDER BY c DESC LIMIT 3").fetchall()
            cmds = self._conn.execute("SELECT data, COUNT(*) c FROM events WHERE kind='command' GROUP BY data ORDER BY c DESC LIMIT 3").fetchall()
            langs = self._conn.execute("SELECT lang, COUNT(*) c FROM turns WHERE role='user' GROUP BY lang ORDER BY c DESC LIMIT 1").fetchall()
            total = self._conn.execute("SELECT COUNT(*) FROM events WHERE kind='heard'").fetchone()[0]
        if total < 20:
            return ""
        parts = []
        if hours:
            parts.append("usually talks to Sophia around " + ", ".join(f"{h['h']}h" for h in hours))
        names = []
        for c in cmds:
            try:
                names.append(json.loads(c["data"]).get("name", ""))
            except Exception:
                pass
        if any(names):
            parts.append("frequent requests: " + ", ".join(n for n in names if n))
        if langs:
            parts.append(f"mostly speaks {langs[0]['lang']}")
        return "; ".join(parts)

    # ── export for fine-tuning ────────────────────────────────────────────────
    def export_training_pairs(self, path, min_reply_len: int = 8) -> int:
        """user/assistant pairs as JSONL; pairs followed by a correction ('no', 'not that') are dropped."""
        with self._lock:
            rows = self._conn.execute("SELECT id, role, text, lang FROM turns ORDER BY id").fetchall()
        n = 0
        bad_next = re.compile(r"^(no|nope|not that|wrong|stop|non|pas ça|la|lla|ماشي هادي|لا)\b", re.I)
        with open(path, "w", encoding="utf-8") as f:
            for i in range(len(rows) - 1):
                a, b = rows[i], rows[i + 1]
                if a["role"] != "user" or b["role"] != "assistant" or len(b["text"]) < min_reply_len:
                    continue
                nxt = rows[i + 2]["text"] if i + 2 < len(rows) and rows[i + 2]["role"] == "user" else ""
                if bad_next.match(nxt or ""):
                    continue
                f.write(json.dumps({"lang": a["lang"], "user": a["text"], "assistant": b["text"], "source": "log"}, ensure_ascii=False) + "\n")
                n += 1
        return n
