# S.O.P.H.I.A

**Synthetic Optimized Personalized Holistic Intelligent Assistant**

A local, always-on voice companion for Windows. Sophia listens in English, French,
Moroccan Darija and Arabic, answers in the language you used, remembers who you are,
speaks with the "egirl" RVC voice, and shows up as a lip-synced VRM avatar.
Her personality is modeled on Rem from Re:Zero, under the name Sophia.

Designed to stay light enough to run in the background while gaming:
the language model is the only thing on the GPU (about 2 GB of VRAM), everything else
(speech recognition, voice, memory) runs on a few CPU threads and sleeps when idle.

## What she does

- **Listens without a wake word** (or with one, see `REQUIRE_WAKE_WORD`) using an energy VAD
  and faster-whisper on CPU. A language-ID pass restricted to en / fr / ar stops Whisper from
  "going crazy" in multilingual mode; Arabic audio goes to a Darija fine-tuned model.
- **Thinks** with a small local LLM through Ollama (`qwen3:1.7b` by default), wrapped in
  Sophia's persona, your remembered facts, your habits, and a hard rule to answer in your language.
- **Remembers**: after each exchange the brain extracts durable facts about you into SQLite.
  Say "remember that…", "forget…", or "what do you know about me". An event log builds a
  habit summary (when you talk to her, what you ask for) that she sees in every prompt.
- **Acts**: time, weather (Casablanca), Hespress news, open/close apps and sites, play on
  YouTube, media play/pause, mute, screenshot, lock PC, Lively wallpaper, jokes,
  triggered in any of the four languages.
- **Speaks** through Edge-TTS (a female neural voice per language: Aria, Denise, Mouna) converted by RVC
  to the egirl model, with emotion and lip-sync streamed to the avatar.
- **Learns over time**: `Memory.export_training_pairs()` dumps every conversation as JSONL,
  the raw material for a periodic LoRA fine-tune of the brain (see Roadmap).

## Architecture

```mermaid
flowchart LR
    Mic["Microphone"] --> VAD["Energy VAD"] --> LID["Language ID (en/fr/ar)"]
    LID -->|en, fr| W1["faster-whisper small"]
    LID -->|ar| W2["faster-whisper Darija"]
    W1 --> CMD["Commands (regex, 4 languages)"]
    W2 --> CMD
    CMD -->|system note| Brain["Brain: Ollama qwen3:1.7b + persona + memory"]
    CMD -->|no match| Brain
    Brain --> TTS["Edge-TTS (male voice per language)"] --> RVC["RVC egirl +8"] --> Speaker["Speakers"]
    Brain --> Mem["SQLite memory: facts / turns / events"]
    Mem --> Brain
    Brain -. WebSocket :8080 .-> Avatar["VRM desktop avatar"]
    RVC -. lipsync .-> Avatar
```

## Requirements

- Windows 11, NVIDIA GPU with 3 GB+ free VRAM (uses about 2.2 GB), 16 GB RAM
- **Python 3.10** (the environment that already has torch / onnxruntime / edge-tts):
  `py -3.10 -m pip install -r requirements.txt`
- [Ollama](https://ollama.com) with `ollama pull qwen3:1.7b`
  (optional Darija-native brain: `atlas-chat:2b`, built from `models/atlas/Modelfile`)
- `RVC1006Nvidia` next to this folder, with `egirl.pth` in `assets/weights` and
  `egirl.index` in `logs` (both copied from `c:\projet sofia\egirl`)
- Node.js for the avatar in `A.L.I.C.E/sophia-desktop-buddy`
- Darija speech model: `models/whisper-darija-ct2` (converted from
  `TaloCreations/whisper-darija-finetuned` with `ct2-transformers-converter --quantization int8`)

Recommended Ollama settings (user environment variables, then restart Ollama):
`OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` to shrink the KV cache.

## Run

```powershell
cd "C:\projet sofia\S.O.P.H.I.A"
.\start_sophia.bat                # voice mode with avatar
py -3.10 main.py --text            # type instead of speaking (still speaks back)
py -3.10 main.py --text --mute     # silent text mode, fastest way to test the brain
py -3.10 main.py --no-avatar       # voice mode without the 3D buddy
```

## Settings

Edit **`settings.ini`** (voice names, RVC model and pitch, brain model, wake word, microphone,
GPU/CPU for the ears…), save, restart. Anything not set there falls back to `config.py`.

Say "stop" / "safi" / "arrête" while she talks to interrupt her. "bye" / "bslama" exits.

## Project structure

```
S.O.P.H.I.A/
├── main.py              # loop: listen → command → brain → voice → memory
├── config.py            # every path, model name and knob
├── start_sophia.bat
├── core/
│   ├── stt.py           # microphone VAD + faster-whisper, language-restricted
│   ├── lang.py          # en / fr / ar / ary / ary_latn detection
│   ├── brain.py         # Ollama chat, persona (from persona/system_prompt.txt), memory + ego injection
│   ├── ego.py           # her inner state: moods, drives, agency, competence → state/ego.json
│   ├── perception.py    # eyes (webcam thread: who is here, his mood, hands), foreground app, idle time, battery
│   ├── world.py         # world model: one picture of "what is happening" + events (arrived, left, game, long work…)
│   ├── executive.py     # proactive behaviours (greet, welcome back, break, late night, mood check, reminders)
│   ├── skills.py        # PC control: type, press, click, scroll, switch window, volume, search, notes, timers, run
│   ├── metacog.py       # System 2 router (think=true for hard requests) + action verifier → outcomes/competence
│   ├── recall.py        # CPU multilingual embeddings (e5-small) for vector recall
│   ├── resident.py      # Ollama autostart, log tee, settings hot-reload, tray icon, Silero speech gate
│   ├── commands.py      # multilingual instant commands
│   ├── memory.py        # SQLite facts / turns / events, habit summary, training export
│   ├── tts.py           # Edge-TTS → RVC → playback + lip-sync
│   ├── avatar.py        # WebSocket bridge to the VRM buddy
│   ├── face_id.py       # standalone face recognition (OpenCV YuNet + SFace, CPU) — not wired into Sophia yet
│   ├── face_mesh.py     # face mesh + head scan + hands + held objects + mood window (MediaPipe, CPU)
│   ├── emotion.py       # HSEmotion network + blendshape/hand rules → mood label for one face
│   └── indexer.py       # scans installed apps into outputs/apps.json
├── persona/             # sophia_persona.md (who she is, single source of truth) + system_prompt.txt
├── state/               # ego.json — her moods/drives, editable by hand
├── docs/EGO_PLAN.md     # the cognitive architecture plan and phases
├── models/              # whisper-darija-ct2, atlas GGUF (git-ignored)
├── outputs/             # sophia.db, apps.json (git-ignored)
├── legacy/              # previous LangGraph / LlamaIndex / Google-STT version
└── data/                # optional knowledge files
```

## Latency notes

- Ollama is addressed as `127.0.0.1`, never `localhost`: on Windows the IPv6 fallback costs 2 s per request.
- The brain streams sentence by sentence; the first sentence reaches the voice in ~0.2 s.
- Voice = Edge-TTS (~0.4 s, network) + RVC (~0.3 s GPU) per chunk, in a 3-stage pipeline (TTS → RVC → play),
  so chunk 2 is prepared while chunk 1 plays. A long first sentence is split at its first comma.
- RVC's faiss index is cached in memory (`RVC1006Nvidia/infer/modules/vc/pipeline.py`, original kept as `.orig`);
  stock RVC re-reads the 268 MB index from disk on every call.
- Playback is a sounddevice output stream (sample-accurate, no cut words) with a 10 ms fade at chunk edges.
- Echo guard: transcripts that match what she just said, or arrive within 0.8 s of her last word, are dropped.
- Whisper small on GPU ≈ 0.3 s per phrase. Total from end of speech to first sound ≈ 1 s.

## Tuning

| Knob (settings.ini / config.py) | Effect |
|---|---|
| `BRAIN_MODEL` | `qwen3:1.7b` (best EN/FR, weak Darija) or `atlas-chat:2b` (native Darija, +0.7 GB VRAM) |
| `BRAIN_CTX` | context length; 2048 keeps VRAM low |
| `STT_THREADS` | CPU threads for Whisper; lower = lighter while gaming |
| `[ears] device` | `cuda` = 0.3 s per phrase (+0.3 GB VRAM), `cpu` = ~3 s |
| `[ears] languages` | `en` / `en, fr` / `en, fr, ar` — fewer languages = fewer mishearings (currently `en`) |
| `REQUIRE_WAKE_WORD` | only react when "Sophia" is heard |
| `RVC_PITCH`, `RVC_DEVICE` | voice pitch; `"cpu"` frees ~0.45 GB VRAM |

## Face ID (standalone for now)

```powershell
py -3.10 -m core.face_id enroll Taha   # ~10 s in front of the webcam, saves a face signature (no photos kept)
py -3.10 -m core.face_id watch         # live window with boxes, names and confidence; q to quit
py -3.10 -m core.face_id who           # one-shot: who is in front of the camera
py -3.10 -m core.face_id list | forget Taha | check   # check = warn if two people's signatures overlap
```
Detection + recognition ≈ 5 ms per frame on CPU. Signatures live in `outputs/faces.json`.

Face wireframe (the "mesh on your face" effect), with the recognised name on the forehead.
Learning a face is phone-style: click **SCAN HEAD** (or press `e`), type the name, Enter, then follow the
14 prompts: straight, left, right, far left, far right, up, down, the four diagonals, tilt left, tilt right,
straight again. Each pose only records when your head is really there (yaw/pitch from the nose position,
roll from the eye line), so she knows your whole head. Every face also shows a live **mood** from
`core/emotion.py`: a real expression network (HSEmotion EfficientNet-B0 trained on AffectNet, ~9 ms CPU) gives
angry / contempt / disgust / fear / happy / neutral / sad / surprised, and rules on MediaPipe's 52 blendshapes,
head pose and hand position add confused, thinking, overwhelmed (hands on face), smirking (one-sided smile or
eye-roll), yawning, dozing and talking. Smoothed over ~1.5 s. `EmotionReader.read()` is what Sophia will read
as "how is he doing".
Recognised faces get a thin outline only (the real face stays visible); unknown faces keep the mesh.
**Hands** (21-point skeleton, MediaPipe HandLandmarker, ~20 ms) and **small objects** (phone, cup, bottle,
book, mouse, keyboard, remote…, EfficientDet-Lite0, ~35 ms every 3rd frame) are drawn too; only objects
held in a hand are shown, labelled "holding, left/right hand". Keys `h` / `o` toggle them. Models live in `models/face/`. Detection works down to a
face ~22 px wide (about 3 m from a laptop webcam).
Several people at once: faces are tracked by position, a name can only be on one face per frame, labels are
smoothed over 12 frames, and frames that clearly show an already-known person are rejected during a recording.
```powershell
py -3.10 -m core.face_mesh                 # SCAN HEAD/e learn, click+d forget, m style, n names, h hands, o objects, q quit
py -3.10 -m core.face_mesh --style contours
```
478 landmarks at ~11 ms per frame on CPU (MediaPipe 1.0 `face_landmarker.task` in `models/face/`).

## Eyes, world model, proactive behaviour, PC control (phases 2, 3 and skills — done)

- **Eyes** (`[eyes]` in settings.ini): a webcam thread looks every 2 s: who is present (face ID), his mood
  (core/emotion.py), hands. When someone known but not Taha is at the screen, she answers them as a guest.
- **World model** (`core/world.py`): time, presence, mood, foreground app and category (game / work / browsing /
  media), fullscreen, idle time, activity streak, battery. Persisted to `state/world.json`. Events: user_arrived,
  returned_after:N, user_left, person_arrived:Name, game_started/ended, work_started, long_work, idle_long,
  mood:<state>, late_night. The brain sees a one-line SITUATION block in every prompt.
- **Proactive** (`[behaviour]`): she may speak first for a greeting, a welcome back, a guest, a break after
  3 h, late night (01–05 h), a sustained sad/overwhelmed mood, a stranger while he is away, low battery, and
  reminders/timers. Never during a game or fullscreen app, never while anyone is talking, each with a cooldown,
  gated by `initiative`. Text mode disables it.
- **Skills** (`core/skills.py`): "type …", "press ctrl s", "click", "scroll down", "switch to chrome",
  "show desktop", "close this window", "volume 40" / "volume up by 20", "next track", "search …",
  "read file notes.txt", "note …", "remind me in 10 minutes to …", "remind me at 18:30 to …", "timer 5 minutes",
  "what are my reminders", "run <whitelisted command>", "what's on my screen". Destructive requests are refused.

## Memory that grows, System 2, the womb, resident (phases 4, 5, 7, 8 — done)

- **Memory** (`core/memory.py`): facts; **episodes** (every 30 min and at exit the brain summarises the
  conversation into one sentence + a lesson + his mood; "earlier today…" goes into the prompt); **relations**
  graph (Meriem —sister— Taha, extracted when a name is mentioned, shown when that person is present or named);
  **outcomes** (what she did, whether it worked, lesson); **vector recall** on CPU with
  `intfloat/multilingual-e5-small` — memories similar to what he just said are added to the prompt.
- **System 2** (`core/metacog.py`): multi-step / planning / maths / long requests run the same Qwen3 with
  thinking on ("Let me think." is spoken first). **Verifier**: 3 s after open / close / switch / volume /
  reminder it checks the real outcome (process list, foreground window, audio API, queue), writes an outcome
  and moves her competence; a "no / not that" right after an action counts as a failure with a lesson.
- **The womb** (`training/`): `generate_persona_data.py` writes seed dialogues locally (atlas-chat for
  Darija/Arabic, qwen3.5 for EN/FR) from `persona/sophia_persona.md`; `build_dataset.py` merges them with her
  filtered logs; `train_lora.py` (in `training/.venv`, Python 3.11) does QLoRA on Qwen3-1.7B and merges;
  `evaluate.py` scores a model on a fixed 55-prompt persona test; `womb.py` runs the whole cycle and promotes
  `sophia:latest` only if it beats the current brain; `install_womb_task.bat` schedules it nightly at 03:30.
  Ollama 0.22 cannot import Qwen3 safetensors, so the merged model is converted to GGUF with
  `training/llama.cpp/convert_hf_to_gguf.py` (shallow clone) and quantized on import. The cycle needs ~12 GB of
  free disk during the run (checked first) and deletes its 3.4 GB intermediates afterwards.
- **Resident** (`core/resident.py`): starts Ollama herself, logs to `outputs/sophia.log`, reloads
  `settings.ini` live, tray icon (mute / stop listening / open settings / open log / quit), Silero VAD gate so
  fans and keyboards never reach Whisper, `install_autostart.bat` to start with Windows.

## Ego (phase 1 of docs/EGO_PLAN.md — done)

Sophia has a persistent inner state in `state/ego.json`: moods (confidence, pride, frustration, warmth, energy)
that events push and that drift back to her baseline; drives (connection, curiosity, mastery, order,
improvement) that rise with time and are satisfied by matching events; agency knobs; per-skill competence
updated from command outcomes. A few plain words from this state go into every prompt, and "how do you feel"
(in any of her languages) is answered from the real numbers. Praise, harshness and self-put-downs are detected
by keywords; commands that fail lower her confidence in that skill.

## Roadmap

1. **Identity**: wire `core/face_id.py` into the loop (`speaker` field already flows through the pipeline)
   and add speaker verification from the microphone.
2. **Darija brain**: LoRA fine-tune of the brain on Atlas-Chat / DODa Darija data plus
   Sophia-style dialogues generated from her own logs (`export_training_pairs`).
3. **Speech fine-tune**: adapt the Darija Whisper to Taha's own voice from ~30 min of recordings.
4. **Proactive behaviour**: use the habit log to greet, remind and suggest without being asked.

## Team

Developed by **Taha Tahir** and **Othmane Amaadour**.
Supervised by **Ahmed Azouaoui**, **Asmahane Tahiri**, and **Hind Ouzif**.
