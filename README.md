# S.O.P.H.I.A

**Synthetic Optimized Personalized Holistic Intelligent Assistant**

A multi-agent voice assistant with a cloned voice and an animated 3D desktop avatar, built as a school capstone project.

The reasoning runs locally: a LangGraph pipeline of specialised agents backed by a local LLM (Ollama) and a local document index (LlamaIndex). Speech recognition and speech synthesis currently use online services; see [Status and limitations](#status-and-limitations).

## Features

- **Voice-first interaction**: continuous listening with ambient-noise calibration, no wake word. The assistant can be interrupted while it is speaking.
- **Multi-agent pipeline**: a [LangGraph](https://github.com/langchain-ai/langgraph) graph routes each query to a specialist: a system-command agent, a RAG researcher, a mathematician, and a writer that composes the final spoken reply.
- **Local knowledge base (RAG)**: documents placed in `data/` are indexed with LlamaIndex and Ollama embeddings, so the assistant can answer questions about your own files.
- **Cloned voice**: replies are synthesised with Edge-TTS and then converted in real time by an [RVC](https://github.com/RVC-Project) model so the assistant speaks with a custom voice.
- **3D avatar**: a VRM avatar (Electron + Three.js, separate project) mirrors the assistant's state (idle, thinking, talking) over a local WebSocket.
- **Short-term memory**: the last conversation turns are kept for context. Exchanges containing the word "private" are never written to disk.
- **Built-in commands**: time, weather, news headlines, opening and closing apps and websites, YouTube playback, screenshots, mute, lock the PC, change the wallpaper, jokes.

## Architecture

```mermaid
flowchart LR
    Mic["Microphone"] --> STT["Speech-to-Text (Google Speech API)"]
    STT --> Router["Router Agent"]

    subgraph Brain["LangGraph Multi-Agent Pipeline (local, Ollama)"]
        Router -->|system command| Commander["Commander Agent"]
        Router -->|knowledge query| Researcher["Researcher Agent (RAG)"]
        Router -->|calculation| Mathematician["Mathematician Agent"]
        Commander --> Writer["Writer Agent (LLM)"]
        Researcher --> Writer
        Mathematician --> Writer
        Router -->|chit-chat| Writer
    end

    Writer --> TTS["Edge-TTS (online)"]
    TTS --> RVC["RVC Voice Conversion (local GPU)"]
    RVC --> Speaker["Speaker"]
    Writer -. WebSocket :8080 .-> Avatar["VRM Desktop Avatar"]
```

This repository contains the assistant core (the pipeline above). Two companion projects complete the demo but are not part of this repository: the **VRM desktop avatar** (`sophia-desktop-buddy`, an Electron + Three.js app) and the **voice-conversion engine** (an RVC fork with a trained voice model). Their locations are configured with environment variables (see [Configuration](#configuration)).

## Tech stack

| Layer | Technology | Runs |
|---|---|---|
| Orchestration | Python 3.10+, LangChain Core, LangGraph | local |
| LLM | [Ollama](https://ollama.com) `llama3.2:1b` | local |
| RAG | LlamaIndex + Ollama embeddings (`nomic-embed-text`) | local |
| Speech-to-text | `SpeechRecognition` (Google Web Speech API) | online |
| Text-to-speech | `edge-tts` (Microsoft neural voices) | online |
| Voice conversion | RVC (CUDA inference), separate project | local |
| Avatar | Electron, Three.js, `@pixiv/three-vrm`, separate project | local |
| Realtime bridge | WebSocket on `localhost:8080` | local |

## Project structure

```
S.O.P.H.I.A/
├── main.py               # Entry point: voice loop, WebSocket server, OS commands
├── core/
│   ├── paths.py          # Project-relative paths and environment overrides
│   ├── multi_agent.py    # LangGraph pipeline (router/researcher/commander/mathematician/writer)
│   ├── voice_engine.py   # STT + TTS + RVC pipeline
│   ├── memory.py         # Short-term conversation memory (outputs/memory.json)
│   ├── rag.py            # LlamaIndex RAG pipeline over data/
│   ├── router.py         # Layered (L0-L3) task router
│   └── indexer.py        # Scans installed Windows apps into outputs/apps.json
├── levels/
│   ├── l0_commander.py   # Regex-based instant system commands
│   └── models.py         # LLM wrappers per routing level
├── data/                 # Knowledge base read by the RAG pipeline
├── outputs/              # Created at runtime (memory, app index); git-ignored
├── requirements.txt
└── LICENSE
```

## Getting started

### Prerequisites

- Windows 10/11. The system commands rely on `pywin32`, `winreg`, `winsound` and PowerPoint COM automation.
- Python 3.10 or newer.
- [Ollama](https://ollama.com) installed and running.
- An internet connection for speech recognition and TTS.
- The RVC engine with a trained model (required for speech output, see [Configuration](#configuration)).
- Optional: the desktop avatar project (Node.js).

### Install

```bash
git clone https://github.com/Tahatahir-IIR/S.O.P.H.I.A.git
cd S.O.P.H.I.A
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

`PyAudio` (microphone input) may need a prebuilt wheel on Windows if the regular install fails.

### Prepare the knowledge base and the app index

- Put the text files you want the assistant to know about in `data/` (a sample `knowledge.txt` is included). The index is rebuilt in memory on every RAG query.
- Optionally build the list of installed applications used by "open ..." commands:

```bash
python -m core.indexer
```

This writes `outputs/apps.json`. The `outputs/` folder is created relative to the repository and is git-ignored.

### Configuration

All paths are resolved relative to the repository root in `core/paths.py`. The following environment variables override the defaults.

| Variable | Purpose | Default |
|---|---|---|
| `SOPHIA_DATA_DIR` | Folder of documents for RAG | `./data` |
| `SOPHIA_OUTPUT_DIR` | Memory and app index | `./outputs` |
| `SOPHIA_BUDDY_DIR` | VRM desktop avatar project (`npm start` is run there) | `../A.L.I.C.E/sophia-desktop-buddy` |
| `SOPHIA_RVC_DIR` | RVC engine folder (expects `runtime\python.exe`, `tools\infer_cli_persistent.py`, `2BEN.pth`, `2BEN.index`) | `../RVC1006Nvidia` |
| `SOPHIA_PRESENTATION` | PowerPoint file for the "open the presentation" demo | `./SOPHIA_Presentation.pptx` |
| `SOPHIA_PRESENTATION_AUDIO` | Narration WAV for the "present yourself" demo | `./TEMP/presentation/slide2/presentation_audio.wav` |
| `SOPHIA_LIVELY_EXE` | Lively Wallpaper executable | Microsoft Store install path |
| `SOPHIA_LIVELY_WALLPAPER` | Lively wallpaper folder to apply | a folder under `%LOCALAPPDATA%` |

The cloned voice is a trained RVC model (`2BEN.pth` + `2BEN.index`) that lives in the RVC folder, not in this repository. To use your own voice, train an RVC model on your reference recordings (a few minutes of clean speech), place the resulting `.pth` and `.index` files in `SOPHIA_RVC_DIR`, and change `model_name` and `index_path` in `core/voice_engine.py` if the file names differ.

### Run

```bash
python main.py
```

This starts the WebSocket server, tries to launch the desktop avatar, initialises the voice engine and starts listening on the default microphone. Say "goodbye" to exit.

## Example commands

| Say... | Result |
|---|---|
| "What time is it?" | Reads the current time |
| "What's the weather?" | Fetches current conditions for Casablanca (Open-Meteo) |
| "Open chrome" / "Open spotify.com" | Launches an app or opens a site |
| "Play believer" | Searches and plays a YouTube video |
| "Tell me a joke" | Fetches a joke |
| "Change my wallpaper" | Applies a Lively wallpaper |
| "Take a screenshot" | Opens the Windows snipping tool |
| "Lock my PC" | Locks the workstation |
| Anything else | Routed through the LangGraph pipeline for a spoken reply |

## Status and limitations

- **Not fully offline.** Reasoning, routing and RAG run locally through Ollama, but speech recognition uses the Google Web Speech API (`recognize_google`) and speech synthesis uses Edge-TTS, both of which need an internet connection. The weather, news and joke commands also call public web APIs. A fully offline setup would replace them with a local STT model such as Whisper and a local TTS engine such as Piper; this is not implemented yet.
- **Avatar and voice-conversion engine are not included.** The VRM desktop avatar and the RVC engine (with the trained voice model) are separate projects that are not published in this repository. Without the avatar the assistant still runs. Without the RVC engine the speech worker fails to start and replies are only printed to the console; there is no plain Edge-TTS fallback yet.
- **Windows only.** App launching, registry scanning, mute/lock/screenshot shortcuts, wallpaper switching and the PowerPoint demo use Windows-specific APIs (`pywin32`, `winreg`, `winsound`, `rundll32`).
- **Presentation demo assets are not included.** The "open the presentation" and "present yourself" commands expect a `.pptx` file and a narration WAV that are not part of the repository.
- **Memory is a plain JSON file** (`outputs/memory.json`), limited to the last 10 turns; there is no long-term memory.
- The RAG index is rebuilt on every query rather than persisted, which is slow for large document sets.
- Developed and tested on a single machine; portability has not been verified elsewhere.

## License

MIT, see [LICENSE](LICENSE).

## Team

Developed by **Taha Tahir** and **Othmane Amaadour**.
Supervised by **Ahmed Azouaoui**, **Asmahane Tahiri**, and **Hind Ouzif**.
