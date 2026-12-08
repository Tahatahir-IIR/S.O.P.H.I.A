"""
Lightweight language detection for the four languages Sophia speaks.

Codes:
  en        English
  fr        French
  ar        Modern Standard Arabic (Arabic script)
  ary       Moroccan Darija in Arabic script
  ary_latn  Moroccan Darija in Latin letters ("arabizi": labas, wach, 3lach…)
"""
import re

LANG_NAMES = {
    "en": "English",
    "fr": "French",
    "ar": "Arabic (Modern Standard Arabic)",
    "ary": "Moroccan Darija written in Arabic script",
    "ary_latn": "Moroccan Darija written in Latin letters (arabizi, e.g. 'labas', 'wach', '3lach', 'bghit')",
}

# Language the TTS engine should be told about (Edge-TTS voices are per locale).
TTS_LANG = {"en": "en", "fr": "fr", "ar": "ar", "ary": "ary", "ary_latn": "ary_latn"}

_AR_RE = re.compile(r"[؀-ۿ]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z0-9éèàçùêâîôûëïü']+")
_AR_WORD_RE = re.compile(r"[؀-ۿ]+")

_FR = set("""le la les des une un est et je tu il elle nous vous ils elles sont pas pour avec que qui dans sur
peux peut mon ma mes ton tes ce cette ça bonjour salut merci ouvrir ouvre ferme quelle quel comment pourquoi
aujourd'hui demain s'il plaît stp oui non très bien fais faire mets met joue lance donne dis moi toi""".split())

_EN = set("""the a an is are am and i you he she we they it not for with that this can could would my your
hello hi hey thanks thank open close please what how why when where who yes no very good do does did make
play put tell me give today tomorrow time weather news""".split())

_DARIJA_LATN = set("""wach wash labas labass salam slm kif kifach kifash 3lach 3lash fin fen chno chnou shno ach
ash bghit bghiti bghina t9dr t9dri t9der 3awni 3awnini 3awn dyali dyalk dyal daba wakha wkha safi mzyan mezyan
bzaf bzzaf hna 7na nta nti ana wlh ghir rah machi mashi 7el hel sed sdd chouf shouf 3tini 3tini goul gol gouli
dir diri khdma khedma lyoum lyom ghda lbare7 chwiya shwiya khoya sahbi a wld bnt kbir sghir zwin zwina drari
mchit mchiti nmchi ja jat jit kayn kayna makayn walo ewa iwa yak hadi hada hadchi rani rak raki f3l fach fash
nhar lil sb7 3chiya 9hwa atay lma khobz""".split())

_DARIJA_AR = set("""واش لاباس كيداير كيدايرة كيفاش علاش فين شنو اش بغيت بغيتي تقدر تقدري عاوني عاونيني ديالي ديالك
ديال دابا واخا صافي مزيان بزاف حنا نتا نتي غير راه ماشي حل سد شوف عطيني قول قولي دير ديري خدمة ليوم غدا البارح
شوية خويا صاحبي ولد بنت كبير صغير زوين زوينة دراري مشيت نمشي جا جات كاين كاينة ماكاين والو ايوا ياك هادي هادا هادشي
راني راك راكي فاش نهار ليل صباح عشية قهوة اتاي الما خبز فالدار كيداير كيدايرين وقت شحال""".split())


def detect(text: str) -> str:
    """Return one of en / fr / ar / ary / ary_latn. Defaults to English."""
    if not text:
        return "en"
    if _AR_RE.search(text):
        words = set(_AR_WORD_RE.findall(text))
        return "ary" if words & _DARIJA_AR else "ar"

    words = set(_LATIN_WORD_RE.findall(text.lower()))
    scores = {
        "fr": len(words & _FR),
        "en": len(words & _EN),
        "ary_latn": len(words & _DARIJA_LATN) * 2,  # darija markers are rarer, weigh them more
    }
    # Arabizi digits (3, 7, 9 used as letters) are a very strong Darija signal.
    if re.search(r"[a-z][379][a-z]|\b[379][a-z]", text.lower()):
        scores["ary_latn"] += 2
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "en"


def whisper_code(lang: str) -> str:
    """Map our codes to the ISO codes Whisper understands."""
    return {"en": "en", "fr": "fr", "ar": "ar", "ary": "ar", "ary_latn": "ar"}[lang]
