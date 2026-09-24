"""Project-relative paths and environment overrides.

Everything the assistant reads or writes is resolved from the repository root
so the project works from any clone location. External tools that live outside
the repo (the VRM desktop avatar, the RVC engine, Lively Wallpaper) can be
pointed to with environment variables.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = Path(os.environ.get("SOPHIA_DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("SOPHIA_OUTPUT_DIR", ROOT / "outputs"))
INDEX_DIR = Path(os.environ.get("SOPHIA_INDEX_DIR", ROOT / "storage"))
VOICES_DIR = Path(os.environ.get("SOPHIA_VOICES_DIR", ROOT / "voices"))
TEMP_DIR = Path(os.environ.get("SOPHIA_TEMP_DIR", ROOT / "TEMP"))

MEMORY_FILE = OUTPUT_DIR / "memory.json"
APPS_DB_FILE = OUTPUT_DIR / "apps.json"
PRESENTATION_FILE = Path(
    os.environ.get("SOPHIA_PRESENTATION", ROOT / "SOPHIA_Presentation.pptx")
)
PRESENTATION_AUDIO = Path(
    os.environ.get(
        "SOPHIA_PRESENTATION_AUDIO",
        TEMP_DIR / "presentation" / "slide2" / "presentation_audio.wav",
    )
)

# External projects (not part of this repository)
BUDDY_DIR = Path(
    os.environ.get("SOPHIA_BUDDY_DIR", ROOT.parent / "A.L.I.C.E" / "sophia-desktop-buddy")
)
RVC_DIR = Path(os.environ.get("SOPHIA_RVC_DIR", ROOT.parent / "RVC1006Nvidia"))
