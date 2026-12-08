# Sophia Ego Architecture — implementation plan

Source: Taha's layered diagram (External world → Perception → World model → Cognitive core →
Ego/Motivation → Memory → Goal manager → Executive planner → Action → Outcome → Self update).

## 1. Reading of the design

The diagram describes a **two-loop agent**:

1. **Reactive loop** (exists today): hear → command/brain → speak. This is *System 1*.
2. **Autonomous loop** (new): a slow "tick" that perceives, updates a world model, lets drives compete,
   picks a goal, acts or stays silent, observes the outcome, and updates the self model.

The insight that makes it buildable on a 1.7B brain: **almost every box is state, not intelligence.**
Identity, values, preferences, drives, affect, goals, competence scores are small data structures that
change by simple rules. The LLM is only asked three kinds of narrow questions:

| Question | Where | How often |
|---|---|---|
| "Say this in character, given your inner state" | Speech (System 1) | every reply |
| "Given this situation, which of these options, and why?" | Executive planner | only when a tick has candidates |
| "Summarise what happened / what did I learn" | Memory consolidation, self-update | end of session, hourly |

Everything else is Python, SQLite and JSON on the CPU. VRAM stays at today's ~2.4 GB.

## 2. Box-by-box mapping to code

### External world → Perception (`core/perception/`)
| Sense | Source | Cost | Status |
|---|---|---|---|
| Audio | Whisper (exists), speaker verification (later) | GPU 0.3 GB | done |
| Vision: who is here | `core/face_id.py` (exists) — poll 1 frame every 2 s | CPU 5 ms | done, not wired |
| Vision: user state | `core/face_mesh.py` blendshapes → looking at screen / away / tired (eye closure) | CPU 11 ms | partial |
| Screen | foreground window title + process name (pywin32), fullscreen detection | ~0 | new, trivial |
| Telemetry | CPU/GPU load, battery, time since last input (GetLastInputInfo), idle | ~0 | new, trivial |
| Files / network | watchdog on chosen folders; online/offline; weather cache | ~0 | new |
| Events | derived: user arrived / left / started game / stopped working / new person | ~0 | new |

Each sensor writes to one dict; **event detection** = comparing the new dict with the previous one.
**Uncertainty** = per-sensor confidence (face score, whisper prob, stale age).
No multimodal embeddings: not needed for these signals and they would cost VRAM.

### World model (`core/world.py`)
One structured object, refreshed every tick (2 s), persisted every minute:
```
world = { time, part_of_day, present: [{name, score, since}], user_present: bool, user_idle_sec,
          foreground: {app, title, fullscreen, category: game|work|browsing|media|idle},
          system: {cpu, gpu, battery}, last_interaction_sec, mood_of_user (from face/voice, later),
          predictions: {likely_to_leave_soon, in_focus_session, ...} }
```
Predictions come from the habit log (event table already exists): e.g. "usually stops at 23:30".

### Cognitive core
- **System 1** = current path (regex commands + streamed brain, think=false). Keep.
- **System 2** = *same model, thinking on* (`think: true`), max ~400 thinking tokens, used only when
  meta-cognition asks for it. Same VRAM, 2–6 s slower. No model swap (4B does not fit the budget).
- **Meta-cognition** (`core/metacog.py`) = a cheap router + a verifier:
  - route to System 2 when: request is multi-step ("then", "and after"), contains planning/coding/math,
    the fast reply had low confidence (model says "not sure"), or a previous attempt failed.
  - verify after actions: did the process appear? did the URL open? Did the user react negatively
    ("no", "not that", "stop")? → produces an **Outcome** record.
- **Self model** (`state/self_model.json`) — identity text, capability list with **competence scores**
  (0–1 per action type, updated from outcomes), current confidence, known limits ("my Darija is weak"),
  fears (things she avoids: interrupting games, acting without asking for destructive actions).

### Ego / Motivation (`core/ego.py`) — the heart of the request
All numeric, all deterministic, all persisted:
```
identity   = {name, story (how Taha built her), personality traits (Rem)}          # static + slow growth
values     = ordered principles: protect Taha > be honest > be useful > be curious  # static
preferences= {likes: [...], dislikes: [...]}  learned from outcomes and stated by her
affect     = {valence -1..1, arousal 0..1, confidence 0..1, frustration 0..1, pride 0..1}
             each decays toward baseline every tick; events push them (praise → pride↑, failure → frustration↑)
drives     = {curiosity, mastery, exploration, improvement, connection}  0..1
             rise slowly with time since last satisfied; satisfied by matching actions
agency     = {initiative 0..1, persistence, independence, risk_tolerance}  set by Taha, nudged by outcomes
```
**Motivational competition** each tick: every candidate action has a utility =
drive match × urgency × competence − cost − interruption penalty (huge while gaming/fullscreen/idle-talking).
Highest utility above a threshold wins; otherwise she stays silent. This is "What should I do, and WHY" —
the *why* is the winning drive, and it is passed to the brain so she can say it ("I was curious…").

**How the ego reaches her voice:** the system prompt gets a compact inner-state block
(mood word, confidence, current goal, what she noticed, why she is speaking). That single addition makes
her sound like a person with continuity instead of a reply machine.

### Memory system (`core/memory.py` extended)
| Store | Table | Written by | Read by |
|---|---|---|---|
| Semantic (facts) | `facts` (exists) | fact extraction | prompt |
| Episodic | `episodes` (start, end, summary, people, mood) | brain summarises every 30 min / session end | prompt ("earlier today…"), predictions |
| Autobiographical | `outcomes` (action, goal, result, lesson) | verifier | self model, planner |
| Graph | `relations` (subject, relation, object) e.g. Meriem –sister– Taha | fact extraction (triples) | prompt when a person is present |
| Vector | embeddings of facts/episodes for recall | small CPU ONNX embedder (multilingual-e5-small, ~120 MB RAM) | "do I remember anything like this?" |
| Core | `state/self_model.json`, `state/ego.json` | self update | every prompt |

### Goal manager (`core/goals.py`)
`goals` table: {text, origin: user|self|drive, priority, status, deadline, progress}.
- User goals: "remind me…", "I want to finish the project this week" (fact extractor flags goals).
- Self goals: generated by drives, e.g. curiosity → "learn what Taha is building in Antigravity IDE";
  mastery → "practice Darija phrases"; connection → "greet Meriem by name next time".

### Executive planner (`core/executive.py`)
Runs on ticks that have candidates: takes world + top goal + winning drive + competence, and either
(a) picks a **known skill** directly (no LLM) or (b) asks System 2 for a 1–3 step plan in JSON,
then executes step by step with verification between steps. Refuses steps that violate values
(destructive file/system actions need Taha's yes).

### Action / actuation (`core/actions/`)
Existing `commands.py` becomes the skill library; add: speak-proactively, ask-question, open/close,
type text (pyautogui), take note, set reminder, run allowed shell command, browser search, avatar emote.
Every skill returns a structured result for the verifier.

### Outcome → Self update (`core/reflect.py`)
After every action: outcome record → competence[action] moves by ±0.05; affect pushed; preferences
learned ("Taha dislikes being interrupted while in Elden Ring"); goals progressed/closed.
Hourly and at shutdown: brain writes an episode summary and one "lesson" line → autobiographical memory.
Weekly (later): conversation logs → LoRA fine-tune (already exported by `export_training_pairs`).

## 3. Phases (each = 1–2 evenings, each independently useful)

| # | Deliverable | New files | LLM use |
|---|---|---|---|
| 1 | **Inner state in the voice**: ego.json (affect, drives, agency), decay + event rules, inner-state block in prompt; "how do you feel" answered from state | `core/ego.py`, `state/ego.json` | none extra |
| 2 | **Perception + world model**: foreground app, idle time, fullscreen, face presence poll, event detection, world persisted | `core/perception.py`, `core/world.py` | none |
| 3 | **Presence behaviours** (first proactive acts): greet on arrival by name, notice return after absence, go quiet in games, welcome known guests (Meriem) | `core/executive.py` (v0: rule-based) | System 1 to phrase |
| 4 | **Memory upgrade**: episodes, outcomes, relations tables; episodic summariser; relations in prompt when the person is present | `memory.py` | summariser call / 30 min |
| 5 | **Self model + meta-cognition**: competence scores, verifier for open/close/play, System 2 routing with think=true | `core/metacog.py`, `state/self_model.json` | System 2 on demand |
| 6 | **Goals + drives → planner**: goals table, drive-generated goals, utility competition, JSON plans, safety gate | `core/goals.py`, executive v1 | System 2 per plan |
| 7 | **Vector recall** on CPU + autobiographical lessons in prompt | embedder | none |
| 8 | **Self-improvement loop**: weekly LoRA from logs; competence-aware prompt ("I'm still bad at X") | training scripts | offline |

## 4. Rules that keep it light and safe
- The tick loop never calls the LLM unless a candidate action wins; idle cost ≈ 0.
- Interruption penalty is maximal in fullscreen/game/idle-typing; she only speaks unprompted when
  `agency.initiative` × utility clears a threshold Taha sets in settings.ini.
- Destructive actions (delete, kill, send, pay) always require a spoken yes.
- All ego state is plain JSON: Taha can read, edit or reset her mood and drives by hand.
- Everything stays within the current ~2.4 GB VRAM; new work is CPU-only.

## 5. What the diagram asks for that a 1.7B model cannot do well (yet)
- Deep multi-step planning with tools: keep plans ≤ 3 steps, verify each, fall back to asking.
- Rich Darija/Arabic reasoning: will improve with the LoRA phase, not with architecture.
- True "predictions" of intent: start with habit statistics, not learned models.
