"""
Games she plays with him. Python keeps the facts (the secret word, the count, the score, the webcam
result) so the small brain never loses track; the brain only gets a rule note each turn and plays in character.

    twenty_questions   she thinks of something, he asks yes/no questions (20 max)
    trivia             she asks five general-knowledge questions and keeps score
    word_chain         each word must start with the last letter of the previous one
    guess_the_song     she SINGS four lines of her own that hint at a famous song (never its lyrics), he guesses
    rock_paper_scissors  through the webcam: she counts down, looks at his hand, plays her own move
"""
import random
import re
import time

START = re.compile(
    r"\b(?:let'?s|can we|wanna|want to|could we|on joue|jouons)\b.*\b(?:play|joue\w*)\b.*?"
    r"(20 questions|twenty questions|vingt questions|trivia|quiz|word chain|word game|cha[iî]ne de mots|"
    r"guess the song|devine la chanson|rock[ ,]+paper[ ,]+scissors|pierre[ ,]+feuille[ ,]+ciseaux|a game|un jeu)", re.I)
STOP = re.compile(r"\b(stop (the|this) game|end (the|this) game|i('?m| am) done playing|let'?s stop|game over|"
                  r"arr[eê]te le jeu|on arr[eê]te|enough playing)\b", re.I)
GIVE_UP = re.compile(r"\b(i give up|tell me (what it is|the answer)|je donne ma langue|j'abandonne)\b", re.I)

KINDS = {
    "20 questions": "twenty_questions", "twenty questions": "twenty_questions", "vingt questions": "twenty_questions",
    "trivia": "trivia", "quiz": "trivia", "word chain": "word_chain", "word game": "word_chain",
    "chaine de mots": "word_chain", "chaîne de mots": "word_chain", "guess the song": "guess_the_song",
    "devine la chanson": "guess_the_song", "rock paper scissors": "rock_paper_scissors",
    "pierre feuille ciseaux": "rock_paper_scissors",
}
NAMES = {"twenty_questions": "20 questions", "trivia": "trivia", "word_chain": "word chain",
         "guess_the_song": "guess the song", "rock_paper_scissors": "rock paper scissors"}

SECRETS = ["a cat", "a dog", "an elephant", "a penguin", "a dolphin", "an owl", "a bee", "a giraffe", "a camel",
           "a banana", "a pizza", "a cup of mint tea", "a croissant", "an orange", "chocolate", "a couscous",
           "a smartphone", "a laptop", "a guitar", "a piano", "a bicycle", "an umbrella", "a mirror", "a candle",
           "a toothbrush", "a backpack", "headphones", "a clock", "a camera", "a football", "the moon", "the sun",
           "a rainbow", "a volcano", "the ocean", "a desert", "a snowman", "a lighthouse", "a castle", "a bridge",
           "a rocket", "a train", "a pirate ship", "a robot", "a dragon", "a key", "a book", "a pillow"]
OPENERS = ["apple", "garden", "rainbow", "mountain", "pencil", "orange", "window", "dragon", "lemon", "castle"]
AGAIN = re.compile(r"\b(another|again|next|one more|encore|une autre|suivante)\b", re.I)
# Guess the song: (title, artist, what his guess must contain). Titles only: she sings a riddle of her own
# about the song, never its real words.
SONGS = [
    ("Bohemian Rhapsody", "Queen", r"bohemian"), ("Billie Jean", "Michael Jackson", r"billie jean"),
    ("Imagine", "John Lennon", r"\bimagine\b"), ("Hotel California", "Eagles", r"hotel california"),
    ("Shape of You", "Ed Sheeran", r"shape of you"), ("Someone Like You", "Adele", r"someone like you"),
    ("Thriller", "Michael Jackson", r"thriller"), ("Let It Be", "The Beatles", r"let it be"),
    ("Yesterday", "The Beatles", r"yesterday"), ("Smells Like Teen Spirit", "Nirvana", r"teen spirit"),
    ("Rolling in the Deep", "Adele", r"rolling in the deep"), ("Blinding Lights", "The Weeknd", r"blinding lights"),
    ("Despacito", "Luis Fonsi", r"despacito"), ("Happy", "Pharrell Williams", r"\bhappy\b"),
    ("Believer", "Imagine Dragons", r"believer"), ("Let It Go", "the film Frozen", r"let it go"),
    ("My Heart Will Go On", "Celine Dion", r"heart will go on|titanic"), ("Eye of the Tiger", "Survivor", r"eye of the tiger"),
    ("We Will Rock You", "Queen", r"rock you"), ("Stairway to Heaven", "Led Zeppelin", r"stairway"),
    ("Viva la Vida", "Coldplay", r"viva la vida"), ("Bad Guy", "Billie Eilish", r"bad guy"),
    ("Papaoutai", "Stromae", r"papaoutai"), ("La Vie en Rose", "Edith Piaf", r"vie en rose"),
    ("Lose Yourself", "Eminem", r"lose yourself"), ("Hallelujah", "Leonard Cohen", r"hallelujah"),
    ("Counting Stars", "OneRepublic", r"counting stars"), ("Take On Me", "a-ha", r"take on me"),
    ("Africa", "Toto", r"\bafrica\b"), ("Waka Waka", "Shakira", r"waka"),
]

ROCK, PAPER, SCISSORS = "rock", "paper", "scissors"
BEATS = {ROCK: SCISSORS, PAPER: ROCK, SCISSORS: PAPER}


def hand_shape(pts) -> str | None:
    """rock / paper / scissors from 21 hand landmarks (MediaPipe order), or None if unclear.
    A finger counts as stretched when its tip is clearly farther from the wrist than its middle joint."""
    import numpy as np
    pts = np.asarray(pts, dtype=float)
    if pts.shape != (21, 2):
        return None
    wrist = pts[0]
    size = np.linalg.norm(pts[9] - wrist) or 1.0           # wrist → middle knuckle: the hand's scale
    stretched = [np.linalg.norm(pts[tip] - wrist) > np.linalg.norm(pts[pip] - wrist) + 0.25 * size
                 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]   # index, middle, ring, little finger
    n = sum(stretched)
    if n == 0:
        return ROCK
    if n >= 3 and stretched[2]:
        return PAPER
    if stretched[0] and stretched[1] and not stretched[2] and not stretched[3]:
        return SCISSORS
    return None


class Games:
    def __init__(self):
        self.kind = None
        self.started = 0.0
        self.secret = None
        self.turns = 0
        self.score = [0, 0]                  # [him, her]
        self.used_words: list[str] = []
        self.last_her_word = None
        self.song = None                     # (title, artist, pattern) he is guessing right now
        self.songs_done: list[str] = []
        self.tries = 0
        self.sing_reply = False
        self.hints = 0                       # hints he got by poking her (three per game, or per song)

    @property
    def active(self) -> bool:
        if self.kind and time.time() - self.started > 30 * 60:   # forgotten game: end it quietly
            self.stop()
        return self.kind is not None

    def start(self, text: str) -> str | None:
        """Start the game named in `text`. Returns the game kind, or None if no game was asked for."""
        m = START.search(text)
        if not m:
            return None
        key = re.sub(r"[ ,]+", " ", m.group(1).lower())
        kind = KINDS.get(key) or random.choice(["twenty_questions", "trivia", "word_chain", "guess_the_song"])
        self.stop()
        self.kind, self.started = kind, time.time()
        if kind == "twenty_questions":
            self.secret = random.choice(SECRETS)
        return kind

    def stop(self):
        self.__init__()

    # ── brain games: the rule note for this turn ─────────────────────────────
    def note(self, text: str, first: bool = False) -> tuple[str, bool]:
        """(note for the brain, game ends after this reply)."""
        k = self.kind
        ends = False
        if k == "twenty_questions":
            if first:
                return ("You are starting a game of 20 questions. You have secretly chosen: " + self.secret +
                        ". Never say it. Tell him you have something in mind and he can ask up to 20 yes-or-no "
                        "questions.", False)
            self.turns += 1
            guessed = self._mentions_secret(text)
            if guessed:
                ends = True
                return (f"20 questions: he just guessed it, the answer was {self.secret}. He wins after {self.turns} "
                        "questions. Congratulate him warmly in one or two sentences and say the game is over.", ends)
            if GIVE_UP.search(text) or self.turns >= 20:
                ends = True
                return (f"20 questions is over ({'he gave up' if GIVE_UP.search(text) else 'that was question 20'}). "
                        f"Reveal that it was {self.secret}, playfully, in one or two sentences.", ends)
            return (f"20 questions, question {self.turns} of 20. Your secret is {self.secret}; never say it. Answer his "
                    "question truthfully with yes, no, or partly, plus at most one short playful remark.", False)
        if k == "trivia":
            if first:
                return ("You are starting a trivia game of five questions. Ask the first general-knowledge question now "
                        "(not too hard, one question only).", False)
            self.turns += 1
            if self.turns >= 5:
                ends = True
                return (f"Trivia, his answer to question 5. Judge it fairly (accept close answers), starting with "
                        f"'Correct.' or 'Not quite.' and the right answer, then announce the final score: he had "
                        f"{self.score[0]} correct before this one, so add one if this answer is right. Then say the "
                        "game is over.", ends)
            return (f"Trivia, his answer to question {self.turns}. Judge it fairly (accept close answers), starting "
                    "with 'Correct.' or 'Not quite.' and the right answer in a few words, then ask the next question "
                    "(different topic, one question only).", False)
        if k == "word_chain":
            word = self._last_word(text)
            if first:
                opener = random.choice(OPENERS)
                self.last_her_word, self.used_words = opener, [opener]
                self.opening = True                  # her first reply explains the rules: do not read a word from it
                return ("You are starting a word chain game: each word must begin with the last letter of the previous "
                        f"word, no repeats. Explain it in one sentence, then give the first word: '{opener}' (say it "
                        f"last, and say his word must start with '{opener[-1]}').", False)
            problem = None
            if word and self.last_her_word and word[0] != self.last_her_word[-1]:
                problem = f"his word '{word}' does not start with '{self.last_her_word[-1]}'"
            elif word and word in self.used_words:
                problem = f"'{word}' was already used"
            if word:
                self.used_words.append(word)
            if problem:
                ends = True
                return f"Word chain: {problem}, so he loses this round. Say it kindly and say the game is over.", ends
            used = ", ".join(self.used_words[-12:])
            return (f"Word chain: his word is '{word}'. Answer with ONE new word that starts with the letter "
                    f"'{(word or 'a')[-1]}', never one of these: {used}. Say only the word, maybe with two or three "
                    "playful words after it.", False)
        if k == "guess_the_song":
            return self._song_note(text, first), False
        return "", True

    # ── guess the song: she sings a riddle of her own, Python knows the answer ──
    def _song_note(self, text: str, first: bool) -> str:
        more = "He can say 'another one' for a new song or 'stop the game'."
        if first or (self.song is None and AGAIN.search(text)):
            left = [s for s in SONGS if s[0] not in self.songs_done] or SONGS
            self.song, self.tries, self.hints = random.choice(left), 0, 0
            self.songs_done.append(self.song[0])
            self.sing_reply = True               # main sings this reply instead of saying it
            title, artist, _ = self.song
            return (f"Guess the song. The song is '{title}' by {artist}. Never say its title or the artist's name. "
                    "Write FOUR short rhyming lines of your own that hint at this song: what it is about, its mood, "
                    "where or when it happens. Entirely your own words: not one line or phrase from the real song. "
                    "You will sing these four lines to him. Only the four lines, nothing before or after.")
        if self.song is None:
            return "Guess the song: no song is running. Ask him in one short sentence if he wants another one or to stop."
        title, artist, pattern = self.song
        if re.search(pattern, text, re.I):
            self.score[0] += 1
            self.song = None
            return (f"Guess the song: he got it, it was '{title}' by {artist} (he has found {self.score[0]} so far). "
                    f"Congratulate him in one short sentence. {more}")
        if GIVE_UP.search(text) or self.tries >= 2:
            self.song = None
            return (f"Guess the song: {'he gives up' if GIVE_UP.search(text) else 'that was his third wrong guess'}. "
                    f"Tell him it was '{title}' by {artist}, kindly, in one sentence. {more}")
        self.tries += 1
        clue = ("the decade it came out and its genre" if self.tries == 1
                else "where the artist is from and the first letter of the title")
        return (f"Guess the song (the answer is '{title}' by {artist}; never say the title or the artist): his guess is "
                f"wrong, guess {self.tries} of 3. Say it is not that one and give ONE new spoken clue: {clue}.")

    # ── a poke on her avatar during a game = "give me a hint" ──
    def hint_note(self) -> str | None:
        """The note for a hint in the game that is running, or None when a poke means nothing here
        (no game, or rock paper scissors). Hints never count as a question, an answer or a guess."""
        k = self.kind
        if not k or k == "rock_paper_scissors":
            return None
        if k == "guess_the_song" and self.song is None:
            return ("Guess the song: he poked you, but no song is running. Ask him in one short sentence if he "
                    "wants another one or to stop.")
        self.hints += 1
        n = self.hints
        poked = "He just poked you on the screen, which is his way of asking for a hint"
        if n > 3:
            return (f"{poked}, but he has already had his three hints in this game of {NAMES[k]}. Tell him so "
                    "playfully in one short sentence. Give no hint.")
        if k == "twenty_questions":
            what = ("what kind of thing it is (an animal, a food, an object, a place...)", "where you would find it "
                    "or what it is for", "its size or colour, or the letter it starts with")[n - 1]
            return (f"20 questions. {poked} (hint {n} of 3). Your secret is {self.secret}; never say it. Give ONE "
                    f"small true hint: {what}. One short sentence. This does not count as one of his questions.")
        if k == "trivia":
            return (f"Trivia. {poked} on the question you just asked (hint {n} of 3). Give ONE small hint without "
                    "saying the answer, then repeat the question in a few words. Do not ask a new question and do "
                    "not judge an answer.")
        if k == "word_chain":
            letter = (self.last_her_word or "a")[-1]
            return (f"Word chain. {poked} (hint {n} of 3). His word must start with the letter '{letter}'. Remind "
                    "him of the letter and suggest what kind of thing to think of (an animal, a food, a place), "
                    "without saying any word that would work. One short sentence. Do not play a word yourself.")
        title, artist, _ = self.song
        clue = ("the decade it came out and its genre", "where the artist is from and the first letter of the title",
                "how many words the title has and what the song is about")[n - 1]
        return (f"Guess the song (the answer is '{title}' by {artist}; never say the title or the artist). {poked} "
                f"(hint {n} of 3). Give ONE spoken clue: {clue}. One short sentence. This is not a wrong guess.")

    def pop_sing(self) -> bool:
        """True once after a note that asked for a sung reply."""
        sing, self.sing_reply = self.sing_reply, False
        return sing

    def after_reply(self, reply: str):
        """Learn from what she said (trivia score, her word in the chain)."""
        if self.kind == "trivia" and self.turns and reply.strip().lower().startswith("correct"):
            self.score[0] += 1
        if self.kind == "word_chain":
            if getattr(self, "opening", False):
                self.opening = False                 # the opener was chosen in Python; nothing to read here
                return
            word = self._first_word(reply)
            if word:
                self.last_her_word = word
                self.used_words.append(word)

    # ── rock paper scissors ──────────────────────────────────────────────────
    def rps_round(self, his: str | None) -> tuple[str, str]:
        """(her move, note for the brain). `his` is what the webcam saw, or None."""
        mine = random.choice([ROCK, PAPER, SCISSORS])
        if his is None:
            return mine, ("Rock paper scissors: you could not see his hand clearly on the webcam. Say so in one short "
                          "sentence and ask him to hold his hand up in front of the camera and say 'again'.")
        if his == mine:
            result = "a draw"
        elif BEATS[his] == mine:
            result, self.score[0] = "his win", self.score[0] + 1
        else:
            result, self.score[1] = "your win", self.score[1] + 1
        return mine, (f"Rock paper scissors: he showed {his}, you played {mine}: {result}. Score: him {self.score[0]}, "
                      f"you {self.score[1]}. React in one or two short sentences, in character, and say he can say "
                      "'again' or 'stop'.")

    # ── helpers ───────────────────────────────────────────────────────────────
    def _mentions_secret(self, text: str) -> bool:
        core = re.sub(r"^(a|an|the|a cup of)\s+", "", self.secret or "")
        return bool(core) and re.search(rf"\b{re.escape(core)}s?\b", text.lower()) is not None

    @staticmethod
    def _last_word(text: str) -> str | None:
        words = re.findall(r"[a-zà-ÿ]+", text.lower())
        return words[-1] if words else None

    @staticmethod
    def _first_word(text: str) -> str | None:
        words = re.findall(r"[a-zà-ÿ]+", text.lower())
        return words[0] if words else None
