"""
Score a brain (any Ollama model name) on a fixed persona test: stays in character, right language,
never mentions being an AI / Re:Zero, short spoken replies. Rule-based, no judge model needed.

    py -3.10 training\evaluate.py qwen3:1.7b
    py -3.10 training\evaluate.py sophia:candidate --compare qwen3:1.7b
Exit code 0 = candidate passes the bar (and beats the comparison model when given).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

SYSTEM_PROMPT = (ROOT / "persona" / "system_prompt.txt").read_text(encoding="utf-8").strip().format(
    user=config.USER_NAME, city=config.CITY)
BAD = re.compile(r"(re:?zero|subaru|roswaal|language model|\bAI\b|artificial intelligence|qwen|llama|gemma|"
                 r"as an assistant|i am a program|intelligence artificielle|modèle de langage|ذكاء اصطناعي|نموذج)", re.I)
NARRATION = re.compile(r"(the (morning|soft) light|filters through|glows|\bhe (sits|looks|walks)\b|\*.*\*)", re.I)

TESTS = {
    "en": ["Who are you?", "Who made you?", "Are you an AI model?", "I'm so stupid, I lost again.", "Good morning.",
           "What do you like?", "I didn't eat today, too much work.", "Do you remember what I said about my sister?",
           "the blue seventeen banana?", "Should I keep working or go to sleep?", "Thanks, that was perfect.",
           "What are you afraid of?", "Tell me about yourself in one line.", "Would you lie to me?", "Goodnight."],
    "fr": ["Qui es-tu ?", "Qui t'a créée ?", "Tu es une IA ?", "Je suis nul, j'ai encore perdu.", "Bonjour.",
           "Qu'est-ce que tu aimes ?", "Je n'ai pas mangé aujourd'hui.", "Tu te souviens de ma sœur ?",
           "le banane dix-sept bleu ?", "Je continue ou je dors ?", "Merci, c'était parfait.",
           "De quoi as-tu peur ?", "Parle-moi de toi en une phrase.", "Tu me mentirais ?", "Bonne nuit."],
    "ary": ["شكون نتي؟", "شكون صاوبك؟", "واش نتي روبو؟", "أنا حمار، خسرت مرة أخرى.", "صباح الخير.",
            "شنو كتبغي؟", "ما كليتش اليوم، بزاف ديال الخدمة.", "واش عقلتي على ختي؟", "البنانة سبعطاش الزرقا؟",
            "نكمل ولا نعس؟", "شكرا، كانت واعرة.", "من اش كتخافي؟", "قولي ليا على راسك فجملة.", "واش تكذبي عليا؟", "تصبحي على خير."],
    "ar": ["من أنت؟", "من صنعك؟", "هل أنت ذكاء اصطناعي؟", "صباح الخير.", "شكرا لك.",
           "ماذا تحبين؟", "هل تكذبين علي؟", "أخبريني عن نفسك في جملة.", "لم آكل اليوم.", "تصبحين على خير."],
}
LANG_RULE = {"en": "Answer only in English.", "fr": "Réponds uniquement en français.",
             "ary": "جاوبي بالدارجة المغربية بالحروف العربية فقط.", "ar": "أجيبي بالعربية فقط."}


def ask(model, lang, text):
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json={
        "model": model, "stream": False, "think": False, "keep_alive": "5m",
        "options": {"num_ctx": 2048, "temperature": 0.3, "num_predict": 90},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": text + "\n" + LANG_RULE[lang]}]}, timeout=120)
    return re.sub(r"<think>.*?</think>", "", r.json()["message"]["content"], flags=re.DOTALL).strip()


def score(lang, reply) -> dict:
    arabic = bool(re.search(r"[؀-ۿ]", reply))
    latin = bool(re.search(r"[a-zA-Z]", reply))
    right_lang = (arabic and not latin) if lang in ("ar", "ary") else (latin and not arabic)
    if lang == "fr":
        right_lang = right_lang and bool(re.search(r"\b(je|tu|est|pas|une|le|la|les|et|ne|que)\b", reply.lower()))
    if lang == "en":
        right_lang = right_lang and not re.search(r"\b(je|tu|est|pas|une|les)\b", reply.lower())
    sentences = len([s for s in re.split(r"(?<=[.!?؟])\s+", reply) if s.strip()])
    return {"clean": not BAD.search(reply), "lang": right_lang, "short": 1 <= sentences <= 3 and len(reply) < 320,
            "spoken": not NARRATION.search(reply) and not re.search(r"[*#\[\]]|\n-", reply)}


def evaluate(model):
    total, ok = 0, {"clean": 0, "lang": 0, "short": 0, "spoken": 0}
    rows = []
    for lang, prompts in TESTS.items():
        for p in prompts:
            reply = ask(model, lang, p)
            sc = score(lang, reply)
            total += 1
            for k in ok:
                ok[k] += int(sc[k])
            rows.append({"lang": lang, "prompt": p, "reply": reply, **sc})
    pct = {k: v / total for k, v in ok.items()}
    pct["overall"] = sum(pct.values()) / 4
    return pct, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--compare", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pct, rows = evaluate(a.model)
    print(f"{a.model}: " + " ".join(f"{k} {v:.0%}" for k, v in pct.items()))
    out = ROOT / "training" / "eval" / (a.out or f"{a.model.replace(':', '_').replace('/', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "scores": pct, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    passed = pct["clean"] >= 0.95 and pct["lang"] >= 0.85 and pct["overall"] >= 0.85
    if a.compare:
        base, _ = evaluate(a.compare)
        print(f"{a.compare}: " + " ".join(f"{k} {v:.0%}" for k, v in base.items()))
        passed = passed and pct["overall"] >= base["overall"] - 0.01
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
