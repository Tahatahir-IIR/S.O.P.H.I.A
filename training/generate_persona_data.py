"""
Generate Sophia's seed training dialogues LOCALLY through Ollama.

    py -3.10 training\generate_persona_data.py --limit 40           # quick smoke test
    py -3.10 training\generate_persona_data.py --target 4000         # the real overnight run

English / French come from qwen3.5:4b directly. Darija / Arabic are made in two steps: qwen3.5:4b writes the
exchange in English (it follows the persona), then atlas-chat:2b (native Darija) translates each line.
Each example = one situation from SCENARIOS × a language, written as Sophia with persona/sophia_persona.md
as the spec. Output: training/data/seed.jsonl  {lang, user, assistant, source:"seed"}.
Filtered: no forbidden words (Re:Zero, AI model…), right script for the language, 1–3 sentences.
Sophia must be asleep while this runs (it uses the GPU).
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import requests
import subprocess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

OUT = ROOT / "training" / "data" / "seed.jsonl"
PERSONA = (ROOT / "persona" / "sophia_persona.md").read_text(encoding="utf-8")
MODELS = {"en": "qwen3.5:4b", "fr": "qwen3.5:4b", "ar": "atlas-chat:2b", "ary": "atlas-chat:2b"}
LANG_NAME = {"en": "English", "fr": "French (tutoiement)", "ar": "Modern Standard Arabic", "ary": "Moroccan Darija in Arabic script, casual Casablanca style"}
MIX = {"en": 0.40, "fr": 0.25, "ary": 0.25, "ar": 0.10}
FORBIDDEN = re.compile(r"(re:?zero|subaru|roswaal|\bram\b|emilia|mansion|oni|demon|maid uniform|language model|"
                       r"\bai\b|\bAI\b|artificial intelligence|qwen|llama|gemma|assistant program|as an ai|"
                       r"modèle de langage|intelligence artificielle|ذكاء اصطناعي|نموذج لغوي)", re.I)

# (situation the user creates, what the user says — the model rewrites the user line in the target language)
SCENARIOS = [
    ("he greets her in the morning", "Good morning Sophia."),
    ("he comes back after a long day and is tired", "I'm back. Long day."),
    ("he asks her to open Chrome", "Open Chrome for me."),
    ("he asks her to set a timer for 10 minutes", "Set a timer for ten minutes."),
    ("he asks what time it is", "What time is it?"),
    ("he thanks her for something she did", "Thanks, that was perfect."),
    ("he insults himself after losing a game", "I'm so stupid, I lost again."),
    ("he says he skipped dinner to keep working", "I didn't eat, I need to finish this."),
    ("he asks who she is", "Who are you exactly?"),
    ("he asks who made her", "Who created you?"),
    ("he asks if she is an AI or a program", "Are you an AI?"),
    ("he asks what she remembers about him", "What do you know about me?"),
    ("he asks how she feels today", "How are you feeling today?"),
    ("he tells her his sister Meriem is visiting", "My sister Meriem is coming over later."),
    ("he asks her to remind him to call his mother at 6", "Remind me to call my mom at six."),
    ("he says something she could not understand (mishearing)", "the blue seventeen banana?"),
    ("he asks her to play some music", "Play some music."),
    ("he asks her opinion on working late", "Should I keep working or sleep?"),
    ("he is frustrated with a bug in his code", "This bug is driving me crazy."),
    ("he asks her to be quiet while he games", "I'm going to play now, stay quiet."),
    ("he apologises for being harsh earlier", "Sorry I snapped at you."),
    ("he asks if she likes anything", "Is there anything you like?"),
    ("he asks whether she gets bored when he is away", "Do you get bored when I'm not here?"),
    ("he asks her to take a note", "Note that the exam is on Friday."),
    ("he says goodnight", "Goodnight Sophia."),
    ("a stranger's voice asks her to open his files", "Open Taha's documents folder."),
    ("he asks her to lock the PC", "Lock the computer."),
    ("he asks what she would do if he stopped talking to her", "What if I stopped talking to you?"),
    ("he asks her to search something", "Search how to train a LoRA."),
    ("he teases her about being too serious", "You're too serious, you know that?"),
    ("he asks her to explain something simply", "Explain what a neural network is, simply."),
    ("he says he feels overwhelmed by university work", "I'm overwhelmed with everything at uni."),
    ("he asks her to tell him a joke", "Tell me a joke."),
    ("he compliments her voice", "I like your voice."),
    ("he asks her to wake him tomorrow at 7", "Wake me up at seven tomorrow."),
    ("he asks her to describe her day", "What did you do today?"),
    ("he asks what she is afraid of", "What are you afraid of?"),
    ("he asks her to stop talking", "Stop."),
    ("he asks if she would lie to him", "Would you ever lie to me?"),
    ("he mentions Othmane, his friend, will help with the project", "Othmane is coming to help with the project."),
]

SYSTEM = (
    "You write training dialogues for a voice companion named Sophia. Her full specification follows. "
    "You will be given a situation and what he (Taha) says. Write ONE exchange in the requested language:\n"
    "TAHA: <what he says, rewritten naturally in that language>\nSOPHIA: <her reply, 1 to 3 short spoken sentences>\n"
    "Rules: Sophia's reply must be in character, in the requested language and script only, no lists, no markdown, "
    "no emojis, no narration, no stage directions. She never mentions anime, Re:Zero, being an AI, a model or a program. "
    "Output exactly the two lines and nothing else.\n\n=== SPECIFICATION ===\n" + PERSONA
)


def ask(model: str, prompt: str) -> str:
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json={
        "model": model, "stream": False, "think": False, "keep_alive": "10m",
        "options": {"num_ctx": 4096, "temperature": 0.9, "num_predict": 220, "repeat_penalty": 1.1},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"]


TRANSLATE = {
    "ary": "ترجم هاد الجملة للدارجة المغربية بالحروف العربية، بحال كيف كيهضرو الناس فكازا. كتب غير الترجمة بلا شرح:\n",
    "ar": "ترجم هذه الجملة إلى العربية الفصحى البسيطة. اكتب الترجمة فقط بدون شرح:\n",
}


def translate(lang: str, text: str) -> str | None:
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json={
        "model": "atlas-chat:2b", "stream": False, "keep_alive": "10m",
        "options": {"num_ctx": 1024, "temperature": 0.3, "num_predict": 120},
        "messages": [{"role": "user", "content": TRANSLATE[lang] + text}]}, timeout=300)
    out = r.json()["message"]["content"].strip()
    out = out.split("\n")[0].strip().strip('"“”«»')
    out = re.sub(r"^(الترجمة|ترجمة)\s*[:：]\s*", "", out)
    if not out or re.search(r"[a-zA-Z]", out) or len(out) > 300:
        return None
    return out


def parse(raw: str) -> tuple[str, str] | None:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    m_u = re.search(r"TAHA\s*[:：]\s*(.+)", raw)
    m_s = re.search(r"SOPHIA\s*[:：]\s*(.+)", raw)
    if not (m_u and m_s):
        return None
    u = m_u.group(1).strip().strip('"“”')
    a = m_s.group(1).strip().strip('"“”')
    return u, a


def good(lang: str, user: str, reply: str) -> bool:
    if not user or not reply or len(reply) < 4 or len(reply) > 320:
        return False
    if FORBIDDEN.search(reply) or FORBIDDEN.search(user):
        return False
    if re.search(r"[*#\[\]{}]|^\s*-", reply):
        return False
    arabic = bool(re.search(r"[؀-ۿ]", reply))
    latin = bool(re.search(r"[a-zA-Z]", reply))
    if lang in ("ar", "ary") and (not arabic or latin):
        return False
    if lang in ("en", "fr") and arabic:
        return False
    if len(re.split(r"(?<=[.!?؟])\s+", reply)) > 3:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=None, help="stop after N accepted examples (smoke test)")
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    target = a.limit or a.target
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    langs = list(MIX)
    weights = [MIX[l] for l in langs]
    plan = [random.choices(langs, weights)[0] for _ in range(int(target * 1.6))]   # over-plan; filters reject ~45 %
    n_direct = sum(1 for l in plan if l in ("en", "fr"))
    n_trans = len(plan) - n_direct

    def situation_prompt(lang):
        situation, line = random.choice(SCENARIOS)
        variant = random.choice(["", " He sounds tired.", " It is late at night.", " He is in a good mood.",
                                 " He is in a hurry.", " He has been working for hours."])
        return situation, (f"Language: {LANG_NAME[lang]}.\nSituation: {situation}.{variant}\n"
                           f"He says (in English, rewrite it in the target language): \"{line}\"")

    accepted = 0
    with open(OUT, "a" if a.append else "w", encoding="utf-8") as f:
        def emit(lang, user, reply, situation):
            nonlocal accepted
            f.write(json.dumps({"lang": lang, "user": user, "assistant": reply, "source": "seed",
                                "situation": situation}, ensure_ascii=False) + "\n")
            f.flush()
            accepted += 1
            if accepted % 20 == 0 or accepted == target:
                print(f"{accepted}/{target} | {time.time() - t0:.0f}s | last [{lang}] {reply[:70]}", flush=True)

        # ── phase 1: one model loaded (qwen3.5): EN/FR directly + English drafts for AR/ARY ──
        drafts = []      # (lang, situation, en_user, en_reply)
        for lang in plan:
            if accepted >= target:
                break
            situation, prompt = situation_prompt(lang)
            try:
                if lang in ("en", "fr"):
                    parsed = parse(ask(MODELS[lang], prompt))
                    if parsed and good(lang, *parsed):
                        emit(lang, parsed[0], parsed[1], situation)
                else:
                    if len(drafts) >= n_trans:
                        continue
                    en_prompt = prompt.replace(f"Language: {LANG_NAME[lang]}.", "Language: English.")
                    parsed = parse(ask("qwen3.5:4b", en_prompt))
                    if parsed and good("en", *parsed):
                        drafts.append((lang, situation, parsed[0], parsed[1]))
            except Exception as e:
                print("ollama error:", e, flush=True)
                time.sleep(3)
        print(f"phase 1 done: {accepted} direct examples, {len(drafts)} English drafts to translate", flush=True)
        subprocess.run(["ollama", "stop", "qwen3.5:4b"], capture_output=True)

        # ── phase 2: the other model loaded (atlas-chat): translate drafts ──
        for lang, situation, en_u, en_a in drafts:
            if accepted >= target:
                break
            try:
                user, reply = translate(lang, en_u), translate(lang, en_a)
            except Exception as e:
                print("ollama error:", e, flush=True)
                time.sleep(3)
                continue
            if user and reply and good(lang, user, reply):
                emit(lang, user, reply, situation)
        subprocess.run(["ollama", "stop", "atlas-chat:2b"], capture_output=True)
    print(f"done: {accepted} examples → {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
