"""
The brain: powered by the Gemini Interactions API (`gemini-3.8-flash` by default)
with automatic fallback to local Ollama when offline.

Replies are streamed sentence by sentence so the voice can start speaking the
first sentence while the second is still being generated.
"""
import datetime
import json
import os
import re
import socket
import time

import requests

import config
from core.lang import LANG_NAMES

# Prefer IPv4 on Windows so outbound HTTPS calls to Gemini API do not stall on broken IPv6 routes
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_first_getaddrinfo(*args, **kwargs):
    res = _orig_getaddrinfo(*args, **kwargs)
    v4 = [r for r in res if r[0] == socket.AF_INET]
    return v4 if v4 else res


socket.getaddrinfo = _ipv4_first_getaddrinfo

try:
    import httpx
    from google import genai
except ImportError:
    httpx = None
    genai = None

_PERSONA_FILE = config.ROOT / "persona" / "system_prompt.txt"


def _load_persona() -> str:
    """Her character lives in persona/system_prompt.txt (shared with the dataset generator)."""
    try:
        return _PERSONA_FILE.read_text(encoding="utf-8").strip()
    except Exception:
        return ("You are Sophia, {user}'s companion living on his computer in {city}. Devoted, composed, honest. "
                "Spoken style, one or two short sentences, no lists, no markdown, no emojis.")


PERSONA = _load_persona()

LANGUAGE_RULE = (
    "\nLANGUAGE RULE: he may speak English, French or Moroccan Darija, often mixed. "
    "Understand everything he says in any of them, and always reply in {lang}, whatever language he used."
)
# Darija (either script): reply in authentic Moroccan Darija written in Arabic script so the ar-MA TTS voice
# pronounces it naturally.
LANGUAGE_RULE_DARIJA = (
    "\nCRITICAL SCRIPT RULE FOR TTS: Even if he wrote in Latin letters (Arabizi), you MUST write your entire reply "
    "in Moroccan Darija using ONLY Arabic script (حروف عربية فقط، مثلاً: لاباس الحمد لله، غير هنا معاك، شنو بغيتي نديرو دابا؟). "
    "NEVER output any Latin letters (a-z) or numbers (3, 7, 9) in a Darija reply because the Arabic TTS voice cannot read Arabizi."
)

REPLY_REMINDER = {
    "en": "(Sophia answers in English, one or two spoken sentences.)",
    "fr": "(Sophia répond en français, une ou deux phrases parlées.)",
    "ar": "(صوفيا تجيب بالعربية، جملة أو جملتين.)",
    "ary": "(صوفيا تجاوب بالدارجة المغربية بالحروف العربية فقط، جملة أو جوج.)",
    "ary_latn": "(صوفيا تجاوب بالدارجة المغربية بالحروف العربية فقط، جملة أو جوج.)",
}

FACT_EXTRACTION_PROMPT = (
    "You extract durable personal facts that the USER states about HIMSELF in a conversation exchange. "
    "Return a JSON array of short English sentences starting with the user's name, each a fact worth "
    "remembering long-term (preferences, projects, people, schedule, habits, goals, dislikes). "
    "Use ONLY what the user said. Never use the assistant's reply as a source. "
    "Ignore small talk, questions, general knowledge, commands and anything about the assistant itself. "
    "What the user said was transcribed by speech recognition and may have been misheard: if it is garbled, "
    "ungrammatical or does not make sense as something a person would say, return []. Never guess a meaning. "
    "If nothing is worth remembering return []. Output ONLY the JSON array.\n\n"
    "User said: {user_text}\nAssistant replied: {reply}"
)

VERSE_RULE = (" FOR THIS REPLY ONLY the STYLE rule about length and prose is lifted: he asked you to sing or to recite. "
              "Answer with a short song of your own: exactly four to six short lines that RHYME in pairs, each line ending "
              "with a comma or a full stop. Your own words, never the lyrics of an existing song. Only the verse: no "
              "introduction, no comment before or after it, no title.")

_SENTENCE_END = re.compile(r"(?<=[.!?؟。])\s+|(?<=[.!?؟。])$")


def _part_of_day(h: int) -> str:
    return "morning" if h < 12 else "afternoon" if h < 18 else "evening" if h < 23 else "late night"


class Brain:
    def __init__(self, memory, ego=None, world=None):
        self.memory = memory
        self.ego = ego
        self.world = world
        self.provider = getattr(config, "BRAIN_PROVIDER", "gemini").lower()
        self.model = config.BRAIN_MODEL
        self.fallback_model = getattr(config, "FALLBACK_MODEL", "qwen3:1.7b")
        self.url = f"{config.OLLAMA_URL}/api/chat"
        self.session: list[dict] = []  # this session's turns: {"role","content","lang"}
        self._last_interaction_id: str | None = None
        self._tool_calls: list = []
        self.client = None

        api_key = getattr(config, "GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if self.provider == "gemini" and genai is not None and api_key:
            try:
                http_opts = {"retry_options": {"attempts": 1}}
                if httpx is not None:
                    http_opts["httpx_client"] = httpx.Client(
                        transport=httpx.HTTPTransport(local_address="0.0.0.0"),
                        timeout=6.0,
                    )
                self.client = genai.Client(api_key=api_key, http_options=http_opts)
                if not self.model.startswith(("gemini-", "gemma-")):
                    self.model = "gemini-3.5-flash-lite"
            except Exception as e:
                print(f"[Brain] Could not initialize Gemini client ({e}); falling back to Ollama.", flush=True)
                self.provider = "ollama"
                self.model = self.fallback_model
        else:
            if self.provider == "gemini":
                reason = "google-genai not installed" if genai is None else "GEMINI_API_KEY not set"
                print(f"[Brain] Gemini unavailable ({reason}); using local Ollama ({self.fallback_model}).", flush=True)
            self.provider = "ollama"
            if self.model.startswith(("gemini-", "gemma-")):
                self.model = self.fallback_model

    @property
    def using_gemini(self) -> bool:
        return self.provider == "gemini" and self.client is not None

    # ── Public ────────────────────────────────────────────────────────────────
    def warmup(self):
        """Warm up the active brain so the first real reply is fast."""
        try:
            t0 = time.time()
            if self.using_gemini:
                print(f"[Brain] Gemini ({self.model}) online and ready in {time.time() - t0:.2f}s", flush=True)
            else:
                self._chat_ollama([{"role": "user", "content": "hi"}], max_tokens=1)
                print(f"[Brain] Ollama ({self.model}) ready in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[Brain] Warmup failed: {e}", flush=True)

    def reply_stream(self, user_text: str, lang: str, system_note: str | None = None, speaker: str | None = None,
                     think: bool = False, tools: list | None = None, on_tool_calls=None, verse: bool = False):
        """Yield the reply one sentence at a time (max config.MAX_SENTENCES). Records the turn.
        verse=True = he asked for a song or a poem: the reply may run to config.SING_MAX_LINES lines.
        think=True = System 2: deeper reasoning before answering.

        tools + on_tool_calls = she may act instead of (or before) talking. When the model answers with
        tool calls, `on_tool_calls([(name, args), ...])` runs them and returns (note, spoken):
          note   – what happened, for her to talk about in a second pass; None = nothing more to say
          spoken – what was already said aloud (an acknowledgement), recorded as her reply
        Works with Gemini (streamed) and with the local Ollama model (one extra plain round)."""
        sentences = []
        max_sent = config.SING_MAX_LINES if verse else config.MAX_SENTENCES + (1 if think else 0)
        use_tools = bool(tools and on_tool_calls and self.using_gemini and not think)

        if self.using_gemini:
            sys_inst, user_prompt = self._build_gemini_turn(user_text, lang, system_note, speaker, think)
            if verse:
                sys_inst += VERSE_RULE
            if use_tools:
                from core.tools import TOOL_INSTRUCTION
                sys_inst += TOOL_INSTRUCTION
            token_iter = self._stream_gemini(sys_inst, user_prompt, think=think, chain=False,
                                             tools=tools if use_tools else None)
        else:
            messages = self._build_messages(user_text, lang, system_note, speaker)
            if verse:
                messages[0]["content"] += VERSE_RULE
            if think:
                messages[0]["content"] += ("\nThis request needs care: think it through privately, then give him only "
                                           "the conclusion, still in one to three short spoken sentences.")
            max_tokens = config.BRAIN_MAX_TOKENS + (config.THINK_BUDGET if think else 0) + (160 if verse else 0)
            token_iter = None
            if tools and on_tool_calls and not think:
                # one plain (not streamed) round with the tools on offer: either she acts, or it is her answer
                content, calls = self._ollama_tool_round(messages, tools)
                if calls:
                    note, spoken = on_tool_calls(calls)
                    if note:
                        messages = self._build_messages(user_text, lang, note, speaker)
                        yield from self._sentences(self._stream_ollama(messages, config.BRAIN_MAX_TOKENS), sentences, max_sent)
                    elif spoken:
                        sentences.append(spoken)         # already spoken by the caller, only recorded here
                    token_iter = iter(())
                elif content:
                    token_iter = iter((content,))
            if token_iter is None:
                token_iter = self._stream_ollama(messages, max_tokens, think=think)

        yield from self._sentences(token_iter, sentences, max_sent)

        if use_tools and self._tool_calls:
            calls, self._tool_calls = self._tool_calls, []
            note, spoken = on_tool_calls(calls)
            if note:
                # second pass: she tells him how it went, no tools this time
                sys_inst, user_prompt = self._build_gemini_turn(user_text, lang, note, speaker, False)
                if spoken:
                    sys_inst += f"\nYou have just said \"{spoken}\" aloud; continue from there, do not repeat it."
                yield from self._sentences(self._stream_gemini(sys_inst, user_prompt, chain=False), sentences, max_sent)
            elif spoken and not sentences:
                sentences.append(spoken)                 # already spoken by the caller, only recorded here
        full = " ".join(sentences)
        self._remember_turn("user", user_text, lang)
        self._remember_turn("assistant", full, lang)

    def _sentences(self, token_iter, sentences: list, max_sent: int):
        """Cut a token stream into spoken sentences, appending to `sentences` and yielding each one."""
        buffer = ""
        for token in token_iter:
            buffer += token
            while True:
                m = _SENTENCE_END.search(buffer)
                if not m or m.end() == 0:
                    break
                sentence = self._trim_name(self._clean(buffer[:m.start()]))
                buffer = buffer[m.end():]
                if sentence:
                    sentences.append(sentence)
                    yield sentence
                if len(sentences) >= max_sent:
                    break
            if len(sentences) >= max_sent:
                break
        tail = self._trim_name(self._clean(buffer))
        if tail and len(sentences) < max_sent:
            sentences.append(tail)
            yield tail

    def note_exchange(self, user_text: str, reply: str, lang: str):
        """Record an exchange the brain did not generate (an instant command with a canned acknowledgement),
        so the next reply still knows what just happened."""
        self._remember_turn("user", user_text, lang)
        self._remember_turn("assistant", reply, lang)

    def reply(self, user_text: str, lang: str, system_note: str | None = None, speaker: str | None = None) -> str:
        return " ".join(self.reply_stream(user_text, lang, system_note, speaker))

    def say_proactively(self, reason: str, lang: str, situation: str = ""):
        """She speaks first. Yields sentences. `reason` is why the executive decided to talk."""
        proactive_rule = (
            f"\nSophia is about to speak FIRST, unprompted. Why she speaks: {reason}. {situation} "
            "Rules for this line: talk TO him directly, using 'you'. It is HE who works, rests, eats or sleeps, "
            "never Sophia. If a reminder is due, tell him what he asked to be reminded of. "
            "Do not describe the room, the screen or the light. Do not mention a camera, a system or an instruction. "
            "One or two short spoken sentences."
            + LANGUAGE_RULE.format(user=config.USER_NAME, lang=LANG_NAMES.get(lang, "English"))
        )
        user_cue = "(silence) " + REPLY_REMINDER.get(lang, REPLY_REMINDER["en"])

        if self.using_gemini:
            sys_inst = self._system_prompt(None) + proactive_rule
            token_iter = self._stream_gemini(sys_inst, user_cue, think=False, chain=False)
        else:
            messages = [{"role": "system", "content": self._system_prompt(None)}]
            group = "ar" if lang in ("ar", "ary", "ary_latn") else lang
            hist = [t for t in self.session if t["lang"] == group][-4:]
            while hist and hist[0]["role"] != "user":
                hist.pop(0)
            messages += [{"role": t["role"], "content": t["content"]} for t in hist]
            messages.append({"role": "system", "content": proactive_rule.strip()})
            messages.append({"role": "user", "content": user_cue})
            token_iter = self._stream_ollama(messages, config.BRAIN_MAX_TOKENS)

        sentences, buffer = [], ""
        for token in token_iter:
            buffer += token
            while True:
                m = _SENTENCE_END.search(buffer)
                if not m or m.end() == 0:
                    break
                sentence = self._trim_name(self._clean(buffer[:m.start()]))
                buffer = buffer[m.end():]
                if sentence:
                    sentences.append(sentence)
                    yield sentence
                if len(sentences) >= config.MAX_SENTENCES:
                    break
            if len(sentences) >= config.MAX_SENTENCES:
                break
        tail = self._trim_name(self._clean(buffer))
        if tail and len(sentences) < config.MAX_SENTENCES:
            sentences.append(tail)
            yield tail
        if sentences:
            self._remember_turn("assistant", " ".join(sentences), lang)

    def extract_facts(self, user_text: str, reply: str) -> list[str]:
        """Ask the model which durable facts about the user this exchange revealed."""
        if user_text.rstrip().endswith(("?", "؟")) or len(user_text.split()) < 4:
            return []  # questions and very short lines never contain facts about the user
        prompt = (f"The user's name is {config.USER_NAME}. "
                  + FACT_EXTRACTION_PROMPT.format(user_text=user_text, reply=reply))
        try:
            raw = self._chat([{"role": "user", "content": prompt}], max_tokens=150, temperature=0.0)
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            facts = json.loads(match.group(0)) if match else []
            return [f.strip() for f in facts if isinstance(f, str) and 8 < len(f.strip()) < 200]
        except Exception as e:
            print(f"[Brain] Fact extraction failed: {e}", flush=True)
            return []

    # ── Consolidation (episodes, relations) ───────────────────────────────────
    def summarise_episode(self, turns: list[dict]) -> tuple[str, str | None, str | None]:
        """(summary, lesson, mood) for a slice of conversation. Short, third person, English."""
        convo = "\n".join(f"{'He' if t['role'] == 'user' else 'Sophia'}: {t['text'][:200]}" for t in turns[-40:])
        prompt = (f"Summarise this conversation between {config.USER_NAME} and Sophia in ONE sentence (third person, past tense, "
                  "English, concrete: what he did, asked or said). Then ONE short lesson Sophia should keep for next "
                  "time (or 'none'). Then his overall mood in one word. Format exactly:\n"
                  "SUMMARY: ...\nLESSON: ...\nMOOD: ...\n"
                  "His lines were heard through speech recognition: ignore any that are garbled or make no sense, and "
                  "never build the summary on them. If nothing reliable was said, write exactly SUMMARY: none\n\n" + convo)
        raw = self._chat([{"role": "user", "content": prompt}], max_tokens=140, temperature=0.0)
        summary = re.search(r"SUMMARY:\s*(.+)", raw)
        lesson = re.search(r"LESSON:\s*(.+)", raw)
        mood = re.search(r"MOOD:\s*(\w+)", raw)
        s_ = summary.group(1).strip() if summary else raw.strip()[:200]
        l_ = lesson.group(1).strip() if lesson else None
        if l_ and l_.lower().startswith("none"):
            l_ = None
        return s_, l_, (mood.group(1).lower() if mood else None)

    def extract_relations(self, user_text: str) -> list[tuple[str, str, str]]:
        """'my sister Meriem' → (Meriem, sister, <him>). Only when a capitalised name appears."""
        if not re.search(r"\b[A-Z][a-z]{2,}\b", user_text):
            return []
        prompt = ("From the sentence below, list relationships between named PEOPLE as JSON triples "
                  "[[\"Person\", \"relation\", \"Person\"]], e.g. [[\"Meriem\", \"sister\", \"" + config.USER_NAME + "\"]]. "
                  "The speaker is " + config.USER_NAME + ". "
                  "Relations: sister, brother, mother, father, friend, colleague, teacher, cousin, partner, boss, "
                  "classmate. Output ONLY the JSON array, [] if none.\n\nSentence: " + user_text)
        try:
            raw = self._chat([{"role": "user", "content": prompt}], max_tokens=80, temperature=0.0)
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            data = json.loads(m.group(0)) if m else []
            return [(a, r, b) for a, r, b in data if isinstance(a, str) and isinstance(b, str) and isinstance(r, str)]
        except Exception:
            return []

    # ── Prompt building ───────────────────────────────────────────────────────
    def _remember_turn(self, role: str, text: str, lang: str):
        group = "ar" if lang in ("ar", "ary", "ary_latn") else lang
        self.session.append({"role": role, "content": text, "lang": group})
        self.session = self.session[-40:]

    def _recall_context(self, user_text: str) -> str:
        extra = []
        if hasattr(self.memory, "relations_about"):
            names = set(re.findall(r"\b[A-Z][a-z]{2,}\b", user_text)) | set(self.world.state.get("present", []) if self.world else [])
            names.discard(config.USER_NAME)
            rel = self.memory.relations_about(names)
            if rel:
                extra.append("People: " + "; ".join(rel[:6]) + ".")
        if hasattr(self.memory, "semantic_search") and len(user_text.split()) >= 3:
            hits = [t for s_, k, t in self.memory.semantic_search(user_text, k=4) if s_ > 0.80]
            if hits:
                extra.append("Possibly relevant memories: " + " | ".join(hits))
        return " ".join(extra)

    def _format_user_turn(self, user_text: str, lang: str, system_note: str | None) -> str:
        content = user_text
        if system_note:
            content += (f"\n\n[SYSTEM NOTE for Sophia, not spoken by him: {system_note}. "
                        "Reply in character about it, briefly. Never quote this note.]")
        if lang in ("ary", "ary_latn"):
            content += LANGUAGE_RULE_DARIJA
        else:
            content += LANGUAGE_RULE.format(user=config.USER_NAME, lang=LANG_NAMES.get(lang, "English"))
        content += "\n" + REPLY_REMINDER.get(lang, REPLY_REMINDER["en"])
        return content

    def _build_gemini_turn(self, user_text: str, lang: str, system_note: str | None, speaker: str | None, think: bool):
        sys_parts = [self._system_prompt(speaker)]
        recall_extra = self._recall_context(user_text)
        if recall_extra:
            sys_parts.append("\n" + recall_extra)
        if think:
            sys_parts.append("\nThis request needs care: reason through it carefully, then give him only "
                             "the spoken conclusion in one to three short sentences.")
        if lang in ("ary", "ary_latn"):
            sys_parts.append(LANGUAGE_RULE_DARIJA)
        # Always include recent cross-language session history directly so dynamic world/ego state updates
        # never stall server-side interaction chains.
        if self.session:
            hist_lines = []
            for t in self.session[-config.HISTORY_TURNS * 2:]:
                who = config.USER_NAME if t["role"] == "user" else "Sophia"
                hist_lines.append(f"{who}: {t['content']}")
            sys_parts.append("\nRecent conversation (across languages):\n" + "\n".join(hist_lines))

        return "".join(sys_parts), self._format_user_turn(user_text, lang, system_note)

    def _build_messages(self, user_text, lang, system_note, speaker):
        messages = [{"role": "system", "content": self._system_prompt(speaker)}]
        recall_extra = self._recall_context(user_text)
        if recall_extra:
            messages.append({"role": "system", "content": recall_extra})
        # Local small model fallback keeps same-language history
        group = "ar" if lang in ("ar", "ary", "ary_latn") else lang
        hist = [t for t in self.session if t["lang"] == group][-config.HISTORY_TURNS * 2:]
        while hist and hist[0]["role"] != "user":
            hist.pop(0)
        messages += [{"role": t["role"], "content": t["content"]} for t in hist]
        messages.append({"role": "user", "content": self._format_user_turn(user_text, lang, system_note)})
        return messages

    def _system_prompt(self, speaker: str | None) -> str:
        """Kept STABLE across turns (no minutes, facts in fixed order)."""
        user = config.USER_NAME
        parts = [PERSONA.format(user=user, city=config.CITY)]
        now = datetime.datetime.now()
        parts.append(f"\nToday is {now.strftime('%A %d %B %Y')}, {_part_of_day(now.hour)}.")
        if speaker and speaker != user:
            parts.append(f"\nThe person speaking right now is {speaker}, not him. Be polite but reserved.")
        facts = self.memory.all_facts()[-config.MAX_FACTS_IN_PROMPT:]
        if facts:
            parts.append(f"\nWhat Sophia remembers about {user}:\n- " + "\n- ".join(facts))
        habits = self.memory.habit_summary()
        if habits:
            parts.append(f"\n{user}'s observed habits: {habits}")
        eps = self.memory.episodes_text(3) if hasattr(self.memory, "episodes_text") else ""
        if eps:
            parts.append("\n" + eps)
        lessons = self.memory.lessons(3) if hasattr(self.memory, "lessons") else []
        if lessons:
            parts.append("\nLessons Sophia learned from her own mistakes:\n- " + "\n- ".join(lessons))
        if self.ego is not None:
            parts.append("\n" + self.ego.inner_state_text())
        if self.world is not None:
            parts.append("\n" + self.world.prompt_text())
        return "".join(parts)

    # ── Gemini Interactions API + Ollama fallback I/O ─────────────────────────
    def _alt_gemini_model(self) -> str:
        return "gemini-3.5-flash-lite" if self.model != "gemini-3.5-flash-lite" else "gemini-3.8-flash"

    def _iter_gemini_events(self, kwargs: dict, chain: bool):
        self._tool_calls = []          # (name, args) the model asked for in this stream
        pending: dict = {}             # step index → [name, json arguments so far]
        stream = self.client.interactions.create(**kwargs)
        for event in stream:
            ev_type = getattr(event, "event_type", "")
            if ev_type in ("interaction.created", "interaction.completed"):
                inter = getattr(event, "interaction", None)
                if chain and inter and getattr(inter, "id", None):
                    self._last_interaction_id = inter.id
            elif ev_type == "step.start":
                step = getattr(event, "step", None)
                if step is not None and getattr(step, "type", "") == "function_call":
                    pending[getattr(event, "index", 0)] = [getattr(step, "name", ""), ""]
            elif ev_type == "step.delta":
                delta = getattr(event, "delta", None)
                dtype = getattr(delta, "type", "") if delta else ""
                if dtype == "text":
                    tok = getattr(delta, "text", "")
                    if tok:
                        yield tok
                elif dtype == "arguments_delta":
                    call = pending.get(getattr(event, "index", 0))
                    if call is not None:
                        part = getattr(delta, "arguments", "")
                        call[1] += part if isinstance(part, str) else json.dumps(part)
            elif ev_type == "step.stop":
                call = pending.pop(getattr(event, "index", 0), None)
                if call and call[0]:
                    try:
                        args = json.loads(call[1]) if call[1].strip() else {}
                    except ValueError:
                        args = {}
                    self._tool_calls.append((call[0], args if isinstance(args, dict) else {}))

    def _stream_gemini(self, system_instruction: str, user_input: str, think: bool = False, chain: bool = True,
                       tools: list | None = None):
        kwargs = {
            "model": self.model,
            "system_instruction": system_instruction,
            "input": user_input,
            "stream": True,
        }
        if think:
            kwargs["generation_config"] = {"thinking_level": "medium"}
        if tools:
            kwargs["tools"] = tools
        if chain and self._last_interaction_id:
            kwargs["previous_interaction_id"] = self._last_interaction_id
        try:
            yield from self._iter_gemini_events(kwargs, chain)
            return
        except Exception as e:
            # 1) If chained interaction ID failed, retry without previous_interaction_id
            if chain and self._last_interaction_id:
                self._last_interaction_id = None
                kwargs.pop("previous_interaction_id", None)
                try:
                    yield from self._iter_gemini_events(kwargs, chain)
                    return
                except Exception as retry_err:
                    e = retry_err
            # 2) If primary Gemini model had a 503 high-demand spike or timeout, try alternate Gemini model
            alt_model = self._alt_gemini_model()
            kwargs["model"] = alt_model
            kwargs.pop("previous_interaction_id", None)
            self._last_interaction_id = None
            try:
                yield from self._iter_gemini_events(kwargs, chain)
                self.model = alt_model
                return
            except Exception:
                pass
            print(f"[Brain] Gemini stream error ({e}); falling back to local Ollama.", flush=True)
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_input},
            ]
            yield from self._stream_ollama(messages, config.BRAIN_MAX_TOKENS, think=False)

    def _chat(self, messages, max_tokens: int, temperature: float | None = None) -> str:
        if self.using_gemini:
            prompt = "\n\n".join(m["content"] for m in messages if m.get("content"))
            for m_name in (self.model, self._alt_gemini_model()):
                try:
                    interaction = self.client.interactions.create(
                        model=m_name,
                        input=prompt,
                    )
                    return interaction.output_text or ""
                except Exception as e:
                    last_err = e
            print(f"[Brain] Gemini chat error ({last_err}); falling back to Ollama.", flush=True)
        return self._chat_ollama(messages, max_tokens, temperature)

    def _payload(self, messages, max_tokens, temperature, stream, think=False):
        ollama_model = self.fallback_model if self.model.startswith(("gemini-", "gemma-")) else self.model
        return {
            "model": ollama_model,
            "messages": messages,
            "stream": stream,
            "think": think,
            "keep_alive": config.BRAIN_KEEP_ALIVE,
            "options": {
                "num_ctx": config.BRAIN_CTX,
                "num_predict": max_tokens,
                "temperature": config.BRAIN_TEMPERATURE if temperature is None else temperature,
                "repeat_penalty": 1.15,
                "repeat_last_n": 256,
            },
        }

    def _chat_ollama(self, messages, max_tokens: int, temperature: float | None = None) -> str:
        r = requests.post(self.url, json=self._payload(messages, max_tokens, temperature, False), timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def _ollama_tool_round(self, messages, tools: list) -> tuple[str, list]:
        """Ask the local model once, offering the tools. Returns (text, [(name, args), ...]).
        Any failure (old Ollama, model without tool support) just means 'no tools': ('', [])."""
        payload = self._payload(messages, config.BRAIN_MAX_TOKENS, 0.2, False)
        payload["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                              "parameters": t["parameters"]}} for t in tools]
        try:
            r = requests.post(self.url, json=payload, timeout=120)
            r.raise_for_status()
            msg = r.json().get("message", {})
        except Exception as e:
            print(f"[Brain] local tool call unavailable ({e})", flush=True)
            return "", []
        calls = []
        for call in msg.get("tool_calls") or []:
            fn = call.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if fn.get("name"):
                calls.append((fn["name"], args if isinstance(args, dict) else {}))
        return (msg.get("content") or "").strip(), calls

    def _stream_ollama(self, messages, max_tokens: int, think: bool = False):
        with requests.post(self.url, json=self._payload(messages, max_tokens, None, True, think),
                           stream=True, timeout=180) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message", {})
                tok = msg.get("content", "")      # Ollama streams thinking separately in msg["thinking"]
                if tok:
                    yield tok
                if chunk.get("done"):
                    break

    def _trim_name(self, sentence: str) -> str:
        """A small model sprinkles his name everywhere. Allow it at most once per two replies."""
        name = config.USER_NAME
        if name not in sentence:
            return sentence
        recent = [t["content"] for t in self.session[-4:] if t["role"] == "assistant"]
        if any(name in r for r in recent):
            sentence = re.sub(rf",?\s*\b{re.escape(name)}\b,?\s*", " ", sentence)
            sentence = re.sub(r"\s+([.!?,])", r"\1", sentence)
            sentence = re.sub(r"\s{2,}", " ", sentence).strip()
            if sentence and sentence[0].islower():
                sentence = sentence[0].upper() + sentence[1:]
        return sentence

    # ── Text cleanup ──────────────────────────────────────────────────────────
    @staticmethod
    def _clean(text: str) -> str:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        text = re.sub(r"^\s*\[\d\d:\d\d\]\s*", "", text)          # echoed timestamp
        text = re.sub(r"^\s*Sophia\s*:\s*", "", text)              # echoed speaker label
        text = re.sub(r"[*_#`>\[\]{}~^\\]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
