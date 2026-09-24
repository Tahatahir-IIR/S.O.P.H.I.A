import threading
import queue
import time
import subprocess
import os
import winsound
from math import gcd

from core.paths import RVC_DIR

def preprocess_for_rvc(input_path: str, target_sr: int = 48000, target_rms: float = 0.022):
    """
    Post-processes Edge-TTS audio before sending to RVC.
    Fixes 3 key mismatches vs the Hu Tao training data:
      1. Sample rate  : resample 40kHz → 48kHz (model was trained at 48kHz)
      2. Energy (RMS) : normalize down to ~0.022 (target voice is quieter)
      3. Spectral     : gentle low-pass to warm brightness from 3743 Hz → ~3135 Hz
    """
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly, butter, sosfilt

        audio, sr = sf.read(input_path, always_2d=False)

        # -- 1. Resample to target sample rate (48 kHz) --
        if sr != target_sr:
            g = gcd(target_sr, sr)
            audio = resample_poly(audio, target_sr // g, sr // g)
            sr = target_sr
            print(f"[Preprocess] Resampled to {target_sr} Hz", flush=True)

        # -- 2. Gentle low-pass to reduce harshness (target spectral centroid ~3135 Hz) --
        # 6-pole Butterworth low-pass at 7 kHz removes the bright "Aria" edge
        sos = butter(6, 7000 / (sr / 2), btype='low', output='sos')
        audio = sosfilt(sos, audio)

        # -- 3. Normalize RMS energy to match Hu Tao reference level --
        current_rms = float(np.sqrt(np.mean(audio ** 2)))
        if current_rms > 1e-6:
            audio = audio * (target_rms / current_rms)
        audio = np.clip(audio, -1.0, 1.0)
        print(f"[Preprocess] RMS {current_rms:.4f} → {target_rms:.4f}", flush=True)

        sf.write(input_path, audio, sr)
    except Exception as e:
        print(f"[Preprocess Warning] Could not preprocess audio: {e}", flush=True)


class VoiceEngine:
    def __init__(self):
        import speech_recognition as sr
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        self.r = sr.Recognizer()
        self.r.dynamic_energy_threshold = False  # Use fixed threshold for reliability
        self.r.energy_threshold = 300  # Lower = more sensitive; raise if too much noise
        self.r.pause_threshold = 0.8   # Seconds of silence before phrase ends
        self._calibrated = False        # One-time ambient calibration flag
        
        self.worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.worker_thread.start()

    def _speech_worker(self):
        """Dedicated thread to handle the TTS engine loop safely"""
        try:
            print("[VoiceWorker] Starting initialization...", flush=True)
            import asyncio
            import edge_tts

            # Edge-TTS voice (Microsoft Neural voices — very fast, ~0.5s)
            EDGE_VOICE = "en-US-AriaNeural"

            # RVC Paths and Settings
            rvc_dir = str(RVC_DIR)
            rvc_python = os.path.join(rvc_dir, r"runtime\python.exe")
            infer_cli = os.path.join(rvc_dir, r"tools\infer_cli_persistent.py")
            model_name = "2BEN.pth"
            index_path = "2BEN.index"
            
            # Need to modify the python script to use 2BEN if infer_cli_persistent hardcodes HuTao.
            # Actually, infer_cli_persistent usually reads args or is hardcoded.
            # We can create a temp script that replaces HuTao48000 with 2BEN
            cli_content = open(infer_cli, 'r', encoding='utf-8').read()
            cli_content = cli_content.replace('HuTao48000.pth', model_name).replace('HuTao48000.index', index_path)
            
            temp_cli = os.path.join(rvc_dir, r"tools\infer_cli_sofia_2ben.py")
            with open(temp_cli, 'w', encoding='utf-8') as f:
                f.write(cli_content)
            
            temp_wav = os.path.join(rvc_dir, "TEMP", "sofia_temp.wav")
            opt_wav = os.path.join(rvc_dir, "TEMP", "sofia_opt.wav")
            os.makedirs(os.path.dirname(temp_wav), exist_ok=True)
            
            import json
            self.rvc_process = subprocess.Popen(
                [rvc_python, temp_cli],
                cwd=rvc_dir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, # Hide PyTorch spam
                text=True,
                bufsize=1
            )
            
            # Wait for READY signal
            while True:
                line = self.rvc_process.stdout.readline()
                if not line:
                    raise Exception("RVC server crashed during startup.")
                if "READY" in line:
                    break
                    
            print("[VoiceWorker] RVC Server READY. Waiting for speech...", flush=True)
        except Exception as e:
            print(f"\n[VoiceWorker Init Error]: {e}", flush=True)
            return

        while True:
            try:
                # Wait for text to speak
                text = self.speech_queue.get(timeout=1)
                if text:
                    import time
                    t0 = time.time()
                    # 1. Generate TTS via Edge-TTS (Microsoft Neural, ~0.5s)
                    async def _edge_tts(txt, out):
                        comm = edge_tts.Communicate(txt, EDGE_VOICE, rate="+5%")
                        await comm.save(out)

                    asyncio.run(_edge_tts(text, temp_wav))
                    t1 = time.time()
                    print(f"\n[Debug] Edge-TTS took: {t1 - t0:.2f}s", flush=True)

                    t1b = t1
                    
                    # 2. Transform with persistent RVC
                    req = {
                        "input_path": temp_wav,
                        "opt_path": opt_wav,
                        "f0up_key": 0   # 0 = no pitch shift, let the model use its native pitch
                    }
                    self.rvc_process.stdin.write(json.dumps(req) + "\n")
                    self.rvc_process.stdin.flush()
                    
                    # Wait for DONE signal
                    while True:
                        line = self.rvc_process.stdout.readline()
                        if not line:
                            print("\n[RVC Error]: RVC process died unexpectedly.", flush=True)
                            break
                        if "DONE" in line:
                            break
                        elif "ERROR" in line:
                            print(f"\n[RVC Error]: {line.strip()}", flush=True)
                            break
                    t2 = time.time()
                    print(f"[Debug] Modified RVC voice took: {t2 - t1b:.2f}s | Total pipeline: {t2 - t0:.2f}s", flush=True)
                    
                    # 3. Play transformed audio
                    if os.path.exists(opt_wav):
                        try:
                            # Try to send VRM animation command to Electron via WebSocket
                            import soundfile as sf
                            from main import send_vrm_action
                            f = sf.SoundFile(opt_wav)
                            duration = len(f) / f.samplerate
                            
                            import random
                            
                            # Advanced emotion and animation logic
                            emotion = "relaxed"
                            anim_choices = ["vrma:standing_loop.vrma:0", "vrma:waiting.vrma:0"]
                            anim = random.choice(anim_choices)
                            
                            text_lower = text.lower()
                            
                            if "boom" in text_lower or "shot" in text_lower or "gun" in text_lower:
                                emotion = "angry"
                                anim = "vrma:pistolshot.vrma:0"
                            elif "turn around" in text_lower:
                                emotion = "relaxed"
                                anim = "vrma:fullturnidle.vrma:0"
                            elif "victory" in text_lower or "success" in text_lower or "!" in text:
                                emotion = "happy"
                                anim = "vrma:victorypose.vrma:0"
                            elif "love" in text_lower or "like" in text_lower or "nice" in text_lower:
                                emotion = "happy"
                                anim = "vrma:liked-JMZZ3B47.vrma:0"
                            elif "sad" in text_lower or "sorry" in text_lower or "apologize" in text_lower:
                                emotion = "sad"
                                anim = "vrma:tiredofwaitingidle2.vrma:0"
                            elif "?" in text:
                                emotion = "surprised"
                                anim = "vrma:tiredofwaitingidle.vrma:0"
                            elif len(text) > 80:
                                emotion = "relaxed"
                                anim = random.choice(["vrma:fullturnidle.vrma:0", "vrma:fullturnidle2.vrma:0"])
                            elif "hello" in text_lower or "hi" in text_lower:
                                emotion = "happy"
                                anim = "vrma:appearing.vrma:0"

                            # Send JSON payload
                            send_vrm_action({
                                "type": "speak",
                                "text": text,
                                "duration": duration,
                                "emotion": emotion,
                                "anim": anim
                            })
                        except Exception as e:
                            print(f"[VRM Error]: {e}")

                        self.current_speech_text = text
                        self.is_speaking = True
                        self.interrupt_flag = False
                        
                        try:
                            import soundfile as sf
                            import numpy as np
                            from main import send_vrm_action
                            import time
                            
                            # Load audio data for lip sync amplitude analysis
                            audio_data, samplerate = sf.read(opt_wav, always_2d=False)
                            duration = len(audio_data) / samplerate
                            
                            # Play async
                            winsound.PlaySound(opt_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
                            
                            # Stream RMS amplitude chunks to Electron for real-time lip sync
                            CHUNK_SEC = 0.05   # 50ms chunks → ~20 msgs/sec
                            chunk_size = int(samplerate * CHUNK_SEC)
                            start_t = time.time()
                            chunk_idx = 0
                            
                            while time.time() - start_t < duration:
                                if getattr(self, "interrupt_flag", False):
                                    winsound.PlaySound(None, winsound.SND_PURGE)
                                    send_vrm_action({"type": "stop_anim"})
                                    while not self.speech_queue.empty():
                                        try: self.speech_queue.get_nowait()
                                        except: pass
                                    break
                                
                                # Compute RMS of current audio chunk
                                start_s = chunk_idx * chunk_size
                                end_s   = start_s + chunk_size
                                if start_s < len(audio_data):
                                    chunk = audio_data[start_s:end_s]
                                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                                    # Normalise: audio was normalised to RMS ~0.022, scale up for display
                                    amplitude = min(1.0, rms / 0.04)
                                    send_vrm_action({"type": "lipsync", "amplitude": round(amplitude, 3)})
                                
                                chunk_idx += 1
                                time.sleep(CHUNK_SEC)
                                
                        finally:
                            # Decay mouth closed + small buffer for mic clarity
                            time.sleep(0.4)
                            self.is_speaking = False
                            self.current_speech_text = ""
                    else:
                        print("[VoiceWorker] Error: RVC failed to produce output.", flush=True)

                self.speech_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Voice Error]: {e}", flush=True)
                time.sleep(1)

    def speak(self, text):
        """Add text to the speech queue"""
        if text:
            print(f"\n[S.O.P.H.I.A. Speaking...]")
            self.speech_queue.put(text)

    def _correct_stt(self, query: str) -> str:
        """Fix common Google STT misrecognitions for command words."""
        corrections = {
            # 'close' variants
            "closest": "close",
            "clothes": "close",
            "ghost": "close",
            "coast": "close",
            "cloves": "close",
            "clos": "close",
            # 'open' variants
            "opening": "open",
            # 'stop' safety
            "top": "stop",  # only at start
        }
        words = query.lower().split()
        if not words:
            return query
        # Fix 'top' → 'stop' only when it's the first word
        if words[0] == "top":
            words[0] = "stop"
        corrected = []
        for w in words:
            corrected.append(corrections.get(w, w))
        return " ".join(corrected)

    def listen(self):
        """Speech-to-Text using speech_recognition"""
        import speech_recognition as sr
        import time
        
        with sr.Microphone() as source:
            # One-time ambient noise calibration on first call
            if not self._calibrated:
                print("[S.O.P.H.I.A] Calibrating microphone for ambient noise (1s)...", flush=True)
                self.r.adjust_for_ambient_noise(source, duration=1)
                print(f"[S.O.P.H.I.A] Energy threshold set to {self.r.energy_threshold:.0f}", flush=True)
                self._calibrated = True

            if not getattr(self, "is_speaking", False):
                print("\n[S.O.P.H.I.A] Listening...", flush=True)
            
            try:
                # If she's speaking, use a short phrase limit to catch "stop" quickly
                if getattr(self, "is_speaking", False):
                    audio = self.r.listen(source, timeout=1, phrase_time_limit=2)
                else:
                    audio = self.r.listen(source, timeout=5, phrase_time_limit=15)
                
                query = self.r.recognize_google(audio, language="en-US")
                
                if getattr(self, "is_speaking", False):
                    current_text = getattr(self, "current_speech_text", "").lower()
                    # Only interrupt if "stop" is said AND she wasn't saying the word "stop" herself
                    if "stop" in query.lower() and "stop" not in current_text:
                        print(f"\n[S.O.P.H.I.A] Interrupted by user! (Heard: {query})")
                        self.interrupt_flag = True
                    return ""
                
                print("[S.O.P.H.I.A] Analyzing...", flush=True)
                corrected = self._correct_stt(query)
                if corrected != query.lower():
                    print(f"[STT Correction] '{query}' → '{corrected}'", flush=True)
                return corrected
            except sr.WaitTimeoutError:
                # Normal: no speech detected within timeout, keep looping
                return ""
            except sr.UnknownValueError:
                # Speech detected but couldn't be understood
                print("[S.O.P.H.I.A] I didn't catch that.", flush=True)
                return ""
            except sr.RequestError as e:
                # Network / Google API issue — make this clearly visible
                print(f"[S.O.P.H.I.A] *** Google Speech API ERROR (check internet): {e} ***", flush=True)
                time.sleep(2)  # Avoid spamming error on every loop
                return ""
            except Exception as e:
                print(f"[S.O.P.H.I.A] Unexpected error: {e}", flush=True)
                return ""
