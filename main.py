from core.multi_agent import process_query
from core.memory import MemoryManager
from core.voice_engine import VoiceEngine
from core.paths import BUDDY_DIR, PRESENTATION_FILE, PRESENTATION_AUDIO
import re

def clean_for_speech(text):
    """Remove code blocks, JSON artifacts, and brackets so the voice engine speaks naturally."""
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL) # Remove code blocks
    text = re.sub(r'\{.*?\}', '', text) # Remove inline JSON/brackets
    text = re.sub(r'\[.*?\]', '', text) # Remove square brackets
    
    # Fix S.O.P.H.I.A reading issue
    text = text.replace("S.O.P.H.I.A.", "Sophia")
    text = text.replace("S.O.P.H.I.A", "Sophia")
    
    # Remove unwanted punctuation that TTS might read aloud
    text = re.sub(r'[*()~^_{}\[\]\\]', '', text)
    
    return text.strip()

import subprocess
import win32com.client
import win32api
import win32con
import threading
import winsound
import time
import asyncio
import websockets
import json
import os
import glob
import random
import datetime
import webbrowser
import urllib.request
import feedparser
import requests
from urllib.parse import quote


# Global state for PowerPoint
ppt_app = None
presentation = None

# Global list of connected websocket clients
ws_clients = set()
ws_loop = None

# Global boolean to control deafen state
IS_DEAFENED = False

# Global memory for last opened app
LAST_OPENED_APP = None

async def ws_handler(websocket):
    global IS_DEAFENED
    ws_clients.add(websocket)
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                if data.get("type") == "set_deafen":
                    IS_DEAFENED = bool(data.get("value"))
                    print(f"\n[S.O.P.H.I.A] Microphone {'DEAFENED' if IS_DEAFENED else 'ACTIVE'}.")
            except Exception as e:
                print(f"[WS Parse Error] {e}")
    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception as e:
        print(f"[WS Error] {e}")
    finally:
        ws_clients.remove(websocket)

async def ws_server_main():
    global ws_loop
    ws_loop = asyncio.get_running_loop()
    async with websockets.serve(ws_handler, "localhost", 8080):
        await asyncio.Future()  # run forever

def start_ws_server():
    asyncio.run(ws_server_main())

def send_vrm_action(action_data):
    """Utility to send JSON to the desktop buddy."""
    if not ws_clients or not ws_loop: return
    msg = json.dumps(action_data)
    for ws in list(ws_clients):
        asyncio.run_coroutine_threadsafe(ws.send(msg), ws_loop)


def main():
    print("--- Starting S.O.P.H.I.A Background Services ---")
    
    # Start WebSocket Server
    threading.Thread(target=start_ws_server, daemon=True).start()
    
    # Start Desktop Buddy
    buddy_dir = str(BUDDY_DIR)
    try:
        subprocess.Popen(["npm", "start"], cwd=buddy_dir, shell=True)
        print("Desktop Buddy started.")
    except Exception as e:
        print(f"Failed to start Desktop Buddy: {e}")
        
    memory = MemoryManager()
    voice = VoiceEngine()

    print("--- S.O.P.H.I.A. Multi-Agent System (LangGraph + RAG) ---")
    print("Système en ligne. 4 Agents prêts. Pipeline RAG activé.")
    
    while True:
        try:
            if IS_DEAFENED:
                time.sleep(1)
                continue

            query = voice.listen()
            if not query:
                continue
                
            print(f"[Vous]: {query}")
            
            if query.lower() in ["exit", "quit", "goodbye", "au revoir", "bye"]:
                voice.speak("Goodbye.")
                break

            if not query.strip():
                continue

            # Handle explicit presentation commands
            if "open the presentation" in query.lower():
                print("[S.O.P.H.I.A] Opening presentation...")
                try:
                    global ppt_app, presentation
                    ppt_app = win32com.client.Dispatch("PowerPoint.Application")
                    ppt_app.Visible = True
                    presentation = ppt_app.Presentations.Open(str(PRESENTATION_FILE))
                    presentation.SlideShowSettings.Run()
                except Exception as e:
                    print(f"Failed to open presentation: {e}")
                continue

            if "present yourself" in query.lower():
                print("[S.O.P.H.I.A] Presenting slide 2...")
                try:
                    def presentation_sequence():
                        wav_path = str(PRESENTATION_AUDIO)
                        winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                        
                        # Wait until she reaches "Let's start with the summary"
                        time.sleep(30) 
                        try:
                            global ppt_app
                            if ppt_app is not None:
                                ppt_app.ActivePresentation.SlideShowWindow.View.GotoSlide(2)
                        except Exception as e:
                            print(f"Could not go to slide 2: {e}")
                            
                    threading.Thread(target=presentation_sequence, daemon=True).start()
                except Exception as e:
                    print(f"Failed to play presentation audio: {e}")
                continue

            # ─── BASIC OS COMMANDS ───
            q_lower = query.lower()
            
            if "what time is it" in q_lower or "the time" in q_lower:
                current_time = datetime.datetime.now().strftime("%I:%M %p")
                voice.speak(f"The current time is {current_time}.")
                continue
                
            if "weather" in q_lower:
                print("[S.O.P.H.I.A] Fetching weather via Open-Meteo...")
                try:
                    url = (
                        "https://api.open-meteo.com/v1/forecast"
                        "?latitude=33.5731"
                        "&longitude=-7.5898"
                        "&current=temperature_2m,relative_humidity_2m,wind_speed_10m"
                    )
                    data = requests.get(url, timeout=5).json()
                    current = data["current"]

                    t_now    = round(current['temperature_2m'])
                    humidity = current['relative_humidity_2m']
                    wind_spd = round(current['wind_speed_10m'])

                    report = (
                        f"In Casablanca it is currently {t_now} degrees Celsius. "
                        f"Humidity at {humidity} percent, wind at {wind_spd} kilometres per hour."
                    )
                    print(f"[S.O.P.H.I.A] Weather: {report}")
                    voice.speak(report)
                except Exception as e:
                    print(f"[S.O.P.H.I.A] Open-Meteo Error: {e}")
                    voice.speak("I couldn't reach the weather service right now.")
                continue
                
            if "news" in q_lower:
                print("[S.O.P.H.I.A] Fetching news from Hespress...")
                try:
                    feed = feedparser.parse("https://www.hespress.com/feed")
                    headlines = [article.title for article in feed.entries[:2]]
                    summary = " Here are the top headlines from Hespress. " + ". ".join(headlines) + "."
                    voice.speak(summary)
                except Exception as e:
                    print(f"[S.O.P.H.I.A] News Error: {e}")
                    voice.speak("I couldn't fetch the latest news headlines right now.")
                webbrowser.open("https://www.hespress.com/")
                continue

            if q_lower.startswith("open "):
                global LAST_OPENED_APP
                target = q_lower.replace("open ", "").strip()
                if target:
                    LAST_OPENED_APP = target
                    local_apps = {
                        "steam": "steam://open/main",
                        "discord": "discord:",
                        "calculator": "calc.exe",
                        "notepad": "notepad.exe",
                        "edge": "msedge.exe",
                        "chrome": "chrome.exe",
                        "settings": "ms-settings:",
                    }
                    if target in local_apps:
                        print(f"[S.O.P.H.I.A] Opening app {target}...")
                        voice.speak(f"Opening {target} for you.")
                        os.system(f"start {local_apps[target]}")
                    else:
                        print(f"[S.O.P.H.I.A] Opening site {target}...")
                        voice.speak(f"Opening {target} for you.")
                        if "." not in target:
                            target += ".com"
                        webbrowser.open(f"https://www.{target}")
                continue

            # ─── 5 NEW SMART COMMANDS ───
            # 1. Play / Pause Music
            if "pause music" in q_lower or "play music" in q_lower:
                print("[S.O.P.H.I.A] Toggling media playback...")
                voice.speak("Toggling media playback.")
                win32api.keybd_event(win32con.VK_MEDIA_PLAY_PAUSE, 0, 0, 0)
                continue

            # 1b. Play specific music on YouTube
            if "play " in q_lower and "play music" not in q_lower:
                song = q_lower.split("play ", 1)[1].strip()
                if song:
                    print(f"[S.O.P.H.I.A] Playing '{song}' on YouTube...")
                    voice.speak(f"Playing {song} for you.")
                    try:
                        url = f"https://www.youtube.com/results?search_query={quote(song)}"
                        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                        html = urllib.request.urlopen(req, timeout=5)
                        # Find the first YouTube video ID in the search results
                        video_ids = re.findall(r"watch\?v=([a-zA-Z0-9_-]{11})", html.read().decode())
                        if video_ids:
                            webbrowser.open(f"https://www.youtube.com/watch?v={video_ids[0]}")
                        else:
                            webbrowser.open(url)
                    except Exception as e:
                        print(f"[S.O.P.H.I.A] YouTube play error: {e}")
                        voice.speak("I couldn't reach YouTube right now.")
                    continue

            # 2. Mute / Unmute
            if "mute volume" in q_lower or "unmute" in q_lower:
                print("[S.O.P.H.I.A] Toggling mute...")
                voice.speak("Toggling mute.")
                win32api.keybd_event(win32con.VK_VOLUME_MUTE, 0, 0, 0)
                continue

            # 3. Take a screenshot
            if "screenshot" in q_lower:
                print("[S.O.P.H.I.A] Taking screenshot...")
                voice.speak("Opening snipping tool.")
                os.system("start ms-screenclip:")
                continue

            # 4. Lock PC
            if "lock my pc" in q_lower or "lock my computer" in q_lower:
                print("[S.O.P.H.I.A] Locking PC...")
                voice.speak("Locking your computer.")
                os.system("rundll32.exe user32.dll,LockWorkStation")
                continue

            # 5b. Change Lively Wallpaper (specific)
            if any(p in q_lower for p in ["change wallpaper", "change the wallpaper", "change my wallpaper", "new wallpaper"]):
                print("[S.O.P.H.I.A] Applying specific Lively wallpaper...")


                LIVELY_EXE = os.environ.get(
                    "SOPHIA_LIVELY_EXE",
                    os.path.join(
                        os.environ.get("ProgramFiles", r"C:\Program Files"),
                        "WindowsApps",
                        "12030rocksdanister.LivelyWallpaper_1.0.163.0_x64__97hta09mmv6hy",
                        "Build", "Lively.exe",
                    ),
                )

                # Folder of the Lively wallpaper to apply (contains LivelyInfo.json)
                chosen_dir = os.environ.get(
                    "SOPHIA_LIVELY_WALLPAPER",
                    os.path.join(
                        os.environ.get("LOCALAPPDATA", ""),
                        "Packages", "12030rocksdanister.LivelyWallpaper_97hta09mmv6hy",
                        "LocalCache", "Local", "Lively Wallpaper", "Library", "SaveData",
                        "wptmp", "cdh3upzb.eh1",
                    ),
                )
                chosen_json = chosen_dir + r"\LivelyInfo.json"
                
                try:
                    info = json.loads(open(chosen_json, encoding="utf-8").read())
                    title = info.get("Title", "a mystery wallpaper")
                except Exception:
                    title = "the spaceman jellyfish wallpaper"
                
                print(f"[S.O.P.H.I.A] Applying wallpaper: {title}")
                print(f"[S.O.P.H.I.A] Path: {chosen_dir}")
                try:
                    subprocess.Popen(
                        [LIVELY_EXE, "setwp", "--file", chosen_dir, "--monitor", "-1"],
                        shell=False,
                        creationflags=subprocess.CREATE_NO_WINDOW
                    )
                    # Instead of returning instantly, we let Sofia's ego LLM respond naturally!
                    query += f" [SYSTEM NOTE: You just successfully changed the wallpaper to '{title}'. Mention this elegantly as if YOU did it.]"
                except Exception as e:
                    print(f"[S.O.P.H.I.A] Lively error: {e}")
                    voice.speak("I couldn't change the wallpaper. Make sure Lively Wallpaper is running.")
                    continue
                
            # 5. Tell a joke
            if "tell me a joke" in q_lower:
                print("[S.O.P.H.I.A] Fetching a joke...")
                try:
                    req = urllib.request.Request("https://v2.jokeapi.dev/joke/Any?blacklistFlags=nsfw,religious,political,racist,sexist,explicit&type=single")
                    req.add_header('User-Agent', 'Mozilla/5.0')
                    with urllib.request.urlopen(req, timeout=5) as response:
                        joke_data = json.loads(response.read().decode('utf-8'))
                        joke = joke_data.get("joke", "I couldn't think of a joke right now.")
                        voice.speak(joke)
                except Exception as e:
                    voice.speak("I'm sorry, my humor module is currently offline.")
                continue

            if q_lower.startswith("close "):
                app = q_lower.replace("close ", "").strip()
                if app == "it" and LAST_OPENED_APP:
                    app = LAST_OPENED_APP
                    
                if app and app != "it":
                    print(f"[S.O.P.H.I.A] Closing {app}...")
                    voice.speak(f"Closing {app}.")
                    # Map common names to their exe
                    exe_map = {
                        "chrome": "chrome.exe",
                        "notepad": "notepad.exe",
                        "calculator": "calc.exe",
                        "spotify": "Spotify.exe",
                        "discord": "Discord.exe",
                        "microsoft edge": "msedge.exe",
                        "edge": "msedge.exe",
                        "steam": "steam.exe",
                        "settings": "SystemSettings.exe",
                    }
                    exe_name = exe_map.get(app, f"{app}.exe")
                    # Using quotes around exe_name to prevent taskkill parameter errors
                    os.system(f'taskkill /IM "{exe_name}" /F')
                continue
            # ─────────────────────────

            # Orchestration via le graphe LangGraph
            print("S.O.P.H.I.A analyse la requête... ", end="", flush=True)
            
            # Signal the avatar to play a thinking anim while LLM processes
            send_vrm_action({"type": "thinking"})
            
            t0 = time.time()
            final_response = process_query(query)
            t1 = time.time()
            print(f"\n[Debug] Text generation took: {t1 - t0:.2f}s")
            
            # Signal thinking finished
            send_vrm_action({"type": "thinking_done"})
            
            print(f"\nS.O.P.H.I.A : {final_response}")
            speech_text = clean_for_speech(final_response)
            if speech_text:
                voice.speak(speech_text)
                
            # Update Memory
            is_sensitive = "private" in query.lower()
            memory.add_entry("user", query, is_sensitive)
            memory.add_entry("assistant", final_response, is_sensitive)

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n[Erreur Système] : {e}")

if __name__ == "__main__":
    main()
