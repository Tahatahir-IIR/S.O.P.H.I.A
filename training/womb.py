"""
The womb: the nightly self-improvement cycle. Run it while Sophia is asleep (it needs the GPU).

    py -3.10 training\womb.py               # full cycle
    py -3.10 training\womb.py --smoke       # tiny end-to-end check (minutes)
    py -3.10 training\womb.py --seed 4000   # also (re)generate the seed dialogues first (hours)

Steps
  1. stop Sophia if she is running (asks nicely via the log; kills main.py after 20 s)
  2. build the dataset: seed dialogues + filtered logs
  3. train a LoRA and merge it (training/.venv)
  4. convert the merged model to GGUF (llama.cpp converter) and import it into Ollama as
     sophia:candidate (quantized q4_K_M); the 3.4 GB intermediates are deleted right after
  5. evaluate candidate vs the current brain; on PASS promote it to sophia:latest and point settings.ini at it
  6. write training/womb.log
Everything local. Nothing is promoted unless it beats the current brain on the fixed test.
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

PY310 = sys.executable
VENV_PY = ROOT / "training" / ".venv" / "Scripts" / "python.exe"
CONVERTER = ROOT / "training" / "llama.cpp" / "convert_hf_to_gguf.py"
LOG = ROOT / "training" / "womb.log"
MIN_FREE_GB = 12.0     # training + merge + GGUF + Ollama copy need this much headroom


def free_gb() -> float:
    import shutil
    return shutil.disk_usage(str(ROOT)).free / 1e9


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, **kw) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], **kw).returncode


def stop_sophia():
    try:
        import psutil
        for p in psutil.process_iter(["name", "cmdline"]):
            cl = " ".join(p.info.get("cmdline") or [])
            if "main.py" in cl and "S.O.P.H.I.A" in cl:
                log(f"stopping Sophia (pid {p.pid})")
                p.terminate()
    except Exception as e:
        log(f"could not check running Sophia: {e}")
    subprocess.run(["ollama", "stop", config.BRAIN_MODEL], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="generate this many seed dialogues first")
    a = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("===== womb cycle start" + (" (smoke)" if a.smoke else "") + " =====")

    if free_gb() < MIN_FREE_GB:
        log(f"only {free_gb():.1f} GB free on the disk; the womb needs {MIN_FREE_GB:.0f} GB. Aborting."); return 1
    stop_sophia()
    if a.seed or a.smoke and not (ROOT / "training" / "data" / "seed.jsonl").exists():
        n = a.seed or 24
        if run([PY310, ROOT / "training" / "generate_persona_data.py", "--limit", n]) != 0:
            log("seed generation failed"); return 1
    if run([PY310, ROOT / "training" / "build_dataset.py"]) != 0:
        log("dataset build failed"); return 1
    subprocess.run(["ollama", "stop", "qwen3.5:4b"], capture_output=True)
    subprocess.run(["ollama", "stop", "atlas-chat:2b"], capture_output=True)

    if not VENV_PY.exists():
        log("training venv missing (training/.venv)"); return 1
    cmd = [VENV_PY, ROOT / "training" / "train_lora.py"] + (["--smoke"] if a.smoke else [])
    if run(cmd) != 0:
        log("training failed"); return 1

    stamp = (ROOT / "training" / "merged" / "LATEST").read_text(encoding="utf-8").strip()
    mdir = ROOT / "training" / "merged" / stamp
    gguf = mdir / "sophia-f16.gguf"
    if not CONVERTER.exists():
        log("llama.cpp converter missing: git clone --depth 1 https://github.com/ggml-org/llama.cpp training/llama.cpp"); return 1
    if run([VENV_PY, CONVERTER, mdir, "--outfile", gguf, "--outtype", "f16"]) != 0:
        log("GGUF conversion failed"); return 1
    for f in mdir.glob("*.safetensors"):        # 3.4 GB no longer needed
        f.unlink()
    modelfile = mdir / "Modelfile"
    modelfile.write_text(f"FROM {gguf}\nPARAMETER num_ctx 2048\n", encoding="utf-8")
    rc = run(["ollama", "create", "sophia:candidate", "-f", modelfile, "--quantize", "q4_K_M"])
    gguf.unlink(missing_ok=True)                 # Ollama keeps its own quantized copy
    if rc != 0:
        log("ollama import failed"); return 1
    # keep only the two newest adapters/merged folders
    for folder in ("adapters", "merged"):
        dirs = sorted((d for d in (ROOT / "training" / folder).iterdir() if d.is_dir()), key=lambda d: d.name)
        for d in dirs[:-2]:
            import shutil
            shutil.rmtree(d, ignore_errors=True)

    rc = run([PY310, ROOT / "training" / "evaluate.py", "sophia:candidate", "--compare", config.BRAIN_MODEL])
    if rc == 0:
        run(["ollama", "cp", "sophia:candidate", "sophia:latest"])
        ini = config.SETTINGS_FILE.read_text(encoding="utf-8")
        ini = re.sub(r"(?m)^model\s*=.*$", "model = sophia:latest", ini, count=1)
        config.SETTINGS_FILE.write_text(ini, encoding="utf-8")
        log("PROMOTED sophia:candidate → sophia:latest (settings.ini updated)")
    else:
        log("candidate did not beat the current brain; nothing changed")
    log("===== womb cycle end =====")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
