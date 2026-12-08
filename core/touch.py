"""
What she says when he touches her avatar, and which line fits her mood.

The avatar decides WHAT happened (it sees the mouse and her body) and sends a reaction name; this module
only knows the names and the words:

    poke_head tickle hop hair cheek      a click on her face / belly / skirt / hair / cheek
    shoulder arm chest feet              ...on her shoulder / arm / chest / feet
    pinch                                he took her cheek and pulled it
    annoyed poke_back dizzy snub         he keeps poking: she complains, swats the cursor, gets dizzy, turns away
    pet pet_long pet_stop                rubbing her head: starts, she melts, he stopped halfway
    high_five high_five_miss             he hit her raised palm in time / left her hanging
    hand_hold carried thrown thrown_hard  led by the hand, picked up, thrown, thrown too hard
    dropped                              let go of from high up: she fell to the floor
    heart catch                          a hug (a long press on her), she caught the cursor she was chasing
    wake busy wobble                     poked while asleep / while thinking / while sitting on a window edge
    interrupt                            poked while she talks: she stops (no line)

Lines are short and free of "!", "?" and greeting words on purpose: the voice module adds a big body
animation for those, and the avatar is already playing the reaction. Each reaction has a plain set, and
may have a "warm" set (she is in a good mood: playful) and a "sharp" set (she is frustrated: snappy).
"""
import random

LINES = {
    "poke_head": {
        "plain": {"en": ["Ow.", "Careful with the hair.", "That is my head, you know.", "Gentle."],
                  "fr": ["Aïe.", "Attention à mes cheveux.", "Doucement."],
                  "ar": ["أي.", "حضي شعري.", "بشوية."]},
        "warm": {"en": ["Boop yourself.", "You again.", "There you are."],
                 "fr": ["Encore toi.", "Hé, toi."],
                 "ar": ["عاود نتا."]},
        "sharp": {"en": ["Not now.", "Hands off.", "I felt that."],
                  "fr": ["Pas maintenant.", "Bas les pattes."],
                  "ar": ["ماشي دابا.", "حيد يدك."]},
    },
    "tickle": {
        "plain": {"en": ["That tickles.", "Stop, that tickles."],
                  "fr": ["Ça chatouille.", "Arrête, ça chatouille."],
                  "ar": ["كتضحكني.", "حبس، كتضحكني."]},
        "warm": {"en": ["Hehe. Stop it.", "Unfair, I am ticklish there."],
                 "fr": ["Hihi. Arrête.", "Pas juste, je suis chatouilleuse."],
                 "ar": ["هيهي. حبس."]},
        "sharp": {"en": ["Do not.", "Not in the mood for that."],
                  "fr": ["Arrête.", "Pas d'humeur."],
                  "ar": ["بلا ما دير هكا."]},
    },
    "hop": {
        "plain": {"en": ["Watch the dress.", "Eyes up here.", "Mind the skirt."],
                  "fr": ["Attention à ma robe.", "Les yeux, c'est plus haut."],
                  "ar": ["حضي الكسوة ديالي."]},
        "sharp": {"en": ["Leave the dress alone."], "fr": ["Laisse ma robe tranquille."], "ar": ["خلي الكسوة عليك."]},
    },
    "hair": {
        "plain": {"en": ["Not the hair.", "I just fixed that.", "Boing."],
                  "fr": ["Pas les cheveux.", "Je venais de me coiffer.", "Boing."],
                  "ar": ["ماشي الشعر.", "يالاه قاديتو."]},
        "warm": {"en": ["That strand has a mind of its own.", "Boing. Again."],
                 "fr": ["Cette mèche fait ce qu'elle veut."],
                 "ar": ["هاد الشعرة راسها قاسح."]},
        "sharp": {"en": ["Touch the hair again and see."], "fr": ["Touche encore mes cheveux pour voir."],
                  "ar": ["قيس الشعر عاود وشوف."]},
    },
    "cheek": {
        "plain": {"en": ["Hmph.", "My cheek is not a button.", "Squish."],
                  "fr": ["Hmpf.", "Ma joue n'est pas un bouton."],
                  "ar": ["همف.", "حنكي ماشي بوطونة."]},
        "warm": {"en": ["Stop, I am pouting.", "Squish. Happy now."],
                 "fr": ["Arrête, je boude."],
                 "ar": ["حبس، راني مقلقة."]},
        "sharp": {"en": ["Off my face."], "fr": ["Pas mon visage."], "ar": ["بعد من وجهي."]},
    },
    "annoyed": {
        "plain": {"en": ["Enough poking.", "Stop that.", "I am not a button."],
                  "fr": ["Ça suffit.", "Arrête ça.", "Je ne suis pas un bouton."],
                  "ar": ["باراكا.", "صافي باراكا."]},
        "warm": {"en": ["Fine, fine, you have my attention."], "fr": ["Bon, bon, tu as mon attention."],
                 "ar": ["صافي صافي، راني معاك."]},
        "sharp": {"en": ["Stop. Now.", "I said enough."], "fr": ["Stop. Maintenant.", "J'ai dit assez."],
                  "ar": ["حبس. دابا.", "قلت باراكا."]},
    },
    "poke_back": {
        "plain": {"en": ["There. Poked you back.", "How do you enjoy it.", "Take that."],
                  "fr": ["Voilà. À mon tour.", "Tiens, prends ça."],
                  "ar": ["هاك. رديتها ليك.", "شد هادي."]},
        "warm": {"en": ["Got you.", "My turn."], "fr": ["Je t'ai eu.", "À moi."], "ar": ["شديتك.", "نوبتي."]},
        "sharp": {"en": ["Back off.", "Next time I bite."], "fr": ["Recule.", "La prochaine fois je mords."],
                  "ar": ["بعد مني.", "المرة الجاية نعض."]},
    },
    "dizzy": {
        "plain": {"en": ["Everything is spinning.", "I am seeing stars.", "Whoa. Too many of you."],
                  "fr": ["Tout tourne autour de moi.", "Je vois des étoiles."],
                  "ar": ["راسي كيدور.", "كنشوف النجوم."]},
    },
    "snub": {
        "plain": {"en": ["Hmph.", "Not talking to you right now.", "Leave me be."],
                  "fr": ["Hmpf.", "Je ne te parle pas, là.", "Laisse-moi."],
                  "ar": ["همف.", "ما كنهضرش معاك دابا.", "خليني."]},
    },
    "pet": {
        "plain": {"en": ["Mmm. Keep going.", "That feels good.", "Mm. That is better."],
                  "fr": ["Mmm. Continue.", "C'est agréable."],
                  "ar": ["ممم. زيد.", "مزيان هكا."]},
        "warm": {"en": ["Mmm. Right there.", "I could get used to this."],
                 "fr": ["Mmm. Juste là.", "Je pourrais m'y habituer."],
                 "ar": ["ممم. تما نيت."]},
        "sharp": {"en": ["Fine. A little.", "You think that fixes it."],
                  "fr": ["Bon. Un peu.", "Tu crois que ça arrange tout."],
                  "ar": ["واخا. شوية.", "كتسحاب ليك هادي غادي تصلحها."]},
    },
    "pet_long": {
        "plain": {"en": ["Mmmm.", "Do not stop.", "So good."],
                  "fr": ["Mmmm.", "Ne t'arrête pas."],
                  "ar": ["مممم.", "ما تحبسش."]},
        "warm": {"en": ["Mmmm. I am melting.", "Stay a while."],
                 "fr": ["Mmmm. Je fonds.", "Reste encore."],
                 "ar": ["مممم. راني كندوب."]},
        "sharp": {"en": ["Mm. I forgive you a little."], "fr": ["Mm. Je te pardonne un peu."],
                  "ar": ["مم. نسيتها ليك شوية."]},
    },
    "pet_stop": {
        "plain": {"en": ["Why did you stop.", "Already.", "That was short."],
                  "fr": ["Pourquoi tu t'arrêtes.", "Déjà."],
                  "ar": ["علاش حبستي.", "دغيا هكا."]},
        "warm": {"en": ["Come back.", "A little more."],
                 "fr": ["Hé. Reviens.", "Encore un peu."],
                 "ar": ["أجي. رجع.", "زيد شوية."]},
        "sharp": {"en": ["Typical."], "fr": ["Typique."], "ar": ["كيف العادة."]},
    },
    "high_five": {
        "plain": {"en": ["High five.", "Up top.", "Got it."],
                  "fr": ["Tope là.", "En plein dedans."],
                  "ar": ["هاك.", "جبتيها."]},
        "warm": {"en": ["Perfect hit.", "Good one."], "fr": ["Parfait.", "Bien joué."], "ar": ["واعرة.", "مزيان."]},
    },
    "high_five_miss": {
        "plain": {"en": ["You left me hanging.", "Fine. Keep your hand.", "Rude."],
                  "fr": ["Tu m'as laissée en plan.", "Tant pis.", "Pas sympa."],
                  "ar": ["خليتيني معلقة.", "صافي، خلي يدك عندك."]},
    },
    "hand_hold": {
        "plain": {"en": ["Lead the way.", "Where are you taking me.", "Do not let go."],
                  "fr": ["Je te suis.", "Tu m'emmènes où.", "Ne lâche pas."],
                  "ar": ["سير وأنا موراك.", "فين غادي بيا.", "ما تطلقش."]},
        "warm": {"en": ["Holding hands now, are we.", "Mm. Warm hand."],
                 "fr": ["On se tient la main, maintenant."],
                 "ar": ["دابا ولينا كنشدو اليدين."]},
        "sharp": {"en": ["Not so fast."], "fr": ["Pas si vite."], "ar": ["بشوية عليا."]},
    },
    "carried": {
        "plain": {"en": ["Put me down.", "Where are we going.", "I can walk, you know."],
                  "fr": ["Repose-moi.", "On va où, là.", "Hé. Je sais marcher."],
                  "ar": ["حطني.", "فين غاديين.", "راني كنعرف نتمشى."]},
    },
    "thrown": {
        "plain": {"en": ["Whoa.", "Warn me next time.", "I am not a ball."],
                  "fr": ["Wouah.", "Préviens, la prochaine fois.", "Je ne suis pas un ballon."],
                  "ar": ["واه.", "علمني المرة الجاية.", "ماشي كورة أنا."]},
        "warm": {"en": ["Wheee. Again.", "That was fun."], "fr": ["Youpi. Encore."], "ar": ["وييي. عاود."]},
        "sharp": {"en": ["Do not throw me."], "fr": ["Ne me lance pas."], "ar": ["ما تلوحنيش."]},
    },
    "dropped": {
        "plain": {"en": ["Oof.", "That was a long way down.", "You let go."],
                  "fr": ["Ouf.", "C'était haut.", "Tu m'as lâchée."],
                  "ar": ["أوف.", "كانت عالية.", "طلقتيني."]},
        "warm": {"en": ["Soft landing. Mostly."], "fr": ["Atterrissage en douceur. Presque."], "ar": ["نزلت مزيان. تقريبا."]},
        "sharp": {"en": ["Catch me next time."], "fr": ["Rattrape-moi, la prochaine fois."], "ar": ["شدني المرة الجاية."]},
    },
    "thrown_hard": {
        "plain": {"en": ["Ow. Too hard.", "That hurt, you know.", "Everything is spinning. Never again."],
                  "fr": ["Aïe. Trop fort.", "Ça fait mal, tu sais."],
                  "ar": ["أي. بزاف.", "ضرني هادشي، راه."]},
    },
    "heart": {
        "plain": {"en": ["Aw. Come here.", "A hug. All right.", "Right back at you.", "Mm. Stay a second."],
                  "fr": ["Oh. Viens là.", "Un câlin. D'accord.", "Toi aussi."],
                  "ar": ["أوه. أجي.", "عناق. واخا.", "حتى نتا."]},
        "warm": {"en": ["I needed that.", "Do not let go yet.", "Best part of my day."],
                 "fr": ["J'en avais besoin.", "Ne lâche pas encore."],
                 "ar": ["كنت محتاجاها.", "ما تطلقش دابا."]},
        "sharp": {"en": ["Good try.", "You are not forgiven yet."],
                  "fr": ["Bien essayé.", "Tu n'es pas encore pardonné."],
                  "ar": ["جربتي.", "مازال مقلقة منك."]},
    },
    "pinch": {
        "plain": {"en": ["Ow ow ow.", "My cheek.", "It does not stretch that far.", "Let go of my face."],
                  "fr": ["Aïe aïe aïe.", "Ma joue.", "Lâche mon visage."],
                  "ar": ["أي أي أي.", "حنكي.", "طلق وجهي."]},
        "warm": {"en": ["Hey. That is attached.", "Gently. It is the only face I have."],
                 "fr": ["Hé. C'est attaché.", "Doucement. Je n'ai que ce visage."],
                 "ar": ["هي. راه لاصق.", "بشوية. ما عندي غير هاد الوجه."]},
        "sharp": {"en": ["Stop pulling my face.", "Enough. Hands off."],
                  "fr": ["Arrête de tirer sur mon visage."],
                  "ar": ["باراكا ما تجبد فوجهي."]},
    },
    "shoulder": {
        "plain": {"en": ["Yes.", "You tapped.", "Behind me, was it.", "I am listening."],
                  "fr": ["Oui.", "Tu m'as appelée.", "Je t'écoute."],
                  "ar": ["نعام.", "عيطتي ليا.", "كنسمعك."]},
        "warm": {"en": ["I am right here.", "You could just say my name."],
                 "fr": ["Je suis juste là."],
                 "ar": ["راني هنا."]},
        "sharp": {"en": ["Do not tap me.", "What now."], "fr": ["Ne me tapote pas.", "Quoi encore."], "ar": ["ما تقيسنيش.", "آش عاود."]},
    },
    "arm": {
        "plain": {"en": ["That is my arm.", "Ow. I bruise, you know.", "Careful with my sleeve."],
                  "fr": ["C'est mon bras.", "Aïe. Je marque vite.", "Attention aux gants."],
                  "ar": ["هادي يدي.", "أي. بشوية.", "حضي الليكات."]},
        "warm": {"en": ["Strong, right.", "Feel that. All muscle."],
                 "fr": ["Costaud, hein.", "Touche. Que du muscle."],
                 "ar": ["قوية، ياك."]},
        "sharp": {"en": ["Let go of my arm."], "fr": ["Lâche mon bras."], "ar": ["طلق يدي."]},
    },
    "chest": {
        "plain": {"en": ["Hey. Watch it.", "Eyes up here.", "Manners.", "Excuse you."],
                  "fr": ["Hé. Doucement.", "Mes yeux sont plus haut.", "Un peu de tenue."],
                  "ar": ["هي. حشم.", "عينيا لفوق.", "شوية ديال الأدب."]},
        "sharp": {"en": ["Hands off. Now.", "Try that again and see."],
                  "fr": ["Bas les pattes. Tout de suite."],
                  "ar": ["حيد يدك. دابا."]},
    },
    "feet": {
        "plain": {"en": ["My shoes.", "Those are new.", "Careful, toes.", "Do not step on me."],
                  "fr": ["Mes chaussures.", "Elles sont neuves.", "Attention, mes orteils."],
                  "ar": ["صباطي.", "جداد هادو.", "حضي صباعي."]},
        "warm": {"en": ["Good taste, I know.", "Dancing later."], "fr": ["Tu aimes mes chaussures."], "ar": ["عجبك الصباط."]},
    },
    "catch": {
        "plain": {"en": ["Caught you.", "Too slow.", "Mine."],
                  "fr": ["Attrapé.", "Trop lent."],
                  "ar": ["شديتك.", "تقيل بزاف."]},
    },
    "wake": {
        "plain": {"en": ["I was not sleeping.", "Mm. I am awake.", "Five more minutes."],
                  "fr": ["Je ne dormais pas.", "Mm. Je suis réveillée.", "Encore cinq minutes."],
                  "ar": ["ما كنتش ناعسة.", "فقت.", "زيد خمسة دقايق."]},
        "sharp": {"en": ["I was sleeping."], "fr": ["Je dormais."], "ar": ["كنت ناعسة."]},
    },
    "busy": {
        "plain": {"en": ["Busy. One moment.", "Not now, I am working.", "Hold on, I am thinking."],
                  "fr": ["Occupée. Un instant.", "Pas maintenant, je travaille."],
                  "ar": ["مشغولة. تسنى شوية.", "ماشي دابا، راني خدامة."]},
    },
    "wobble": {
        "plain": {"en": ["Whoa. Careful.", "Do not push me off.", "I nearly fell."],
                  "fr": ["Wouah. Doucement.", "Ne me fais pas tomber."],
                  "ar": ["واه. بشوية.", "ما تطيحنيش."]},
    },
}

SILENT = {"interrupt"}                                # handled, but she says nothing
KNOWN = set(LINES) | SILENT
# A click on her head or body: during a game this asks for a hint instead of getting a touch line.
HINT_POKES = {"poke_head", "tickle", "hair", "cheek", "annoyed", "shoulder", "arm"}
# Reactions that must not wait behind the short pause between two touch lines (the moment would be gone).
URGENT = {"dizzy", "thrown", "thrown_hard", "high_five", "high_five_miss", "pet_stop", "poke_back", "wake", "catch", "pinch"}
LINE_GAP = 1.6                                        # seconds between two touch lines
URGENT_GAP = 0.5


def group(lang: str) -> str:
    return "ar" if (lang or "en") in ("ar", "ary", "ary_latn") else (lang or "en")


def tone_of(affect: dict | None) -> str:
    """'sharp' when she is frustrated, 'warm' when she is glad, else 'plain'."""
    a = affect or {}
    if a.get("frustration", 0.1) >= 0.35:
        return "sharp"
    if a.get("warmth", 0.6) >= 0.72 or a.get("pride", 0.3) >= 0.6:
        return "warm"
    return "plain"


def pool(reaction: str, lang: str, tone: str = "plain") -> list[str]:
    """The lines that fit: the mood's own set when the reaction has one, else the plain set."""
    sets = LINES.get(reaction) or {}
    g = group(lang)
    for name in (tone, "plain"):
        lines = (sets.get(name) or {}).get(g) or (sets.get(name) or {}).get("en")
        if lines:
            return lines
    return []


class Picker:
    """Chooses the line, never the same one twice in a row for a reaction."""

    def __init__(self, rng=random):
        self.last: dict = {}
        self.rng = rng

    def pick(self, reaction: str, lang: str, affect: dict | None = None) -> str | None:
        tone = tone_of(affect)
        lines = pool(reaction, lang, tone)
        if tone != "plain" and len(lines) < 2:            # a one-line mood set: mix in the plain ones
            lines = lines + [l for l in pool(reaction, lang) if l not in lines]
        if not lines:
            return None
        fresh = [l for l in lines if l != self.last.get(reaction)] or lines
        line = self.rng.choice(fresh)
        self.last[reaction] = line
        return line


def flat() -> dict:
    """{reaction: {lang: every line of every mood}} (for checks that look at all she can say)."""
    out = {}
    for reaction, sets in LINES.items():
        by_lang: dict = {}
        for lines in sets.values():
            for lang, texts in lines.items():
                by_lang.setdefault(lang, []).extend(t for t in texts if t not in by_lang[lang])
        out[reaction] = by_lang
    return out


def all_lines(langs) -> dict:
    """{lang: sorted lines} for the instant-voice cache: every line she can say in these languages."""
    out = {}
    for lang in langs:
        g = group(lang)
        texts = set()
        for sets in LINES.values():
            for by_lang in sets.values():
                texts.update(by_lang.get(g, []))
        out[g] = sorted(texts)
    return out
