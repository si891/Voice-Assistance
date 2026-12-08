
import os
import re
import time
import random
import shutil
import tempfile
import subprocess
import sys
import webbrowser
import urllib.parse
import urllib.request
import urllib.error
import json
import html
import base64
import io
import threading
import calendar
from pathlib import Path
from datetime import datetime

import sounddevice as sd
import numpy as np
import speech_recognition as sr
import pyttsx3
import pyautogui

import psutil

# Optional local language model (no Ollama and no API key).
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

from pycaw.pycaw import AudioUtilities

# Optional laptop-screen brightness control. JARVIS still runs without it.
try:
    import screen_brightness_control as sbc
except ImportError:
    sbc = None

# Website generation calls the Gemini REST API directly; no Ollama or AI SDK is needed.
OpenAI = None

try:
    import yt_dlp
except ImportError:
    yt_dlp = None

# Optional English spelling correction for dictated text.
try:
    from autocorrect import Speller
    _spell_corrector = Speller(lang="en")
except ImportError:
    _spell_corrector = None


# ============================================================
# JARVIS SETTINGS
# ============================================================

ASSISTANT_NAME = "jarvis"
LANGUAGE = "en-IN"

# Local-only operation. Website generation never imports or calls online AI.
AI_ENABLED = False
AI_MODEL = os.environ.get("JARVIS_AI_MODEL", "")  # Retained for compatibility; unused by local brain
AI_REQUEST_TIMEOUT = 2.5  # Retained for compatibility
AI_CONVERSATION_MEMORY = []
_ai_client = None

# Put your downloaded GGUF model at: JARVIS_eDEX\models\Qwen2.5-3B-Instruct-Q4_K_M.gguf
LOCAL_MODEL_PATH = Path(__file__).resolve().parent / "models" / "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
LOCAL_MODEL_CONTEXT = 4096
_LOCAL_LLM = None
_LOCAL_LLM_LOCK = threading.Lock()

# Persistent personal notes and reminders are stored beside this script.
DATA_DIR = Path(__file__).resolve().parent / "jarvis_data"
MEMORY_FILE = DATA_DIR / "memory.json"
REMINDERS_FILE = DATA_DIR / "reminders.json"
_REMINDER_THREAD_STARTED = False
_DASHBOARD_THREAD_STARTED = False

# Smart Screen Guardian settings. Set GEMINI_API_KEY in Windows environment.
GUARDIAN_MODEL = os.environ.get("JARVIS_GUARDIAN_MODEL", "gemini-2.5-flash")
GUARDIAN_INTERVAL_SECONDS = 8
GUARDIAN_WARNING_COOLDOWN = 45
GUARDIAN_EXCLUDED_WINDOW_KEYWORDS = (
    "password", "credential", "1password", "bitwarden", "keepass",
    "incognito", "inprivate", "private browsing", "banking"
)
_GUARDIAN_THREAD = None
_GUARDIAN_STOP = threading.Event()
_GUARDIAN_STATE_LOCK = threading.Lock()
_GUARDIAN_PENDING_ACTION = None
_GUARDIAN_LAST_WARNING = ""
_GUARDIAN_LAST_WARNING_AT = 0.0

# Use the microphone's normal/default sample rate.
try:
    _default_input_device = sd.query_devices(kind="input")
    SAMPLE_RATE = int(_default_input_device["default_samplerate"])
except Exception:
    SAMPLE_RATE = 44100

BLOCK_SIZE = 1024
SILENCE_LIMIT = 0.70
MAX_RECORD_SECONDS = 8
START_TIMEOUT = 6

# Uses the Windows default microphone through sounddevice. No PyAudio,
# custom frequency filter, adaptive sensitivity trigger, or artificial gain.

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01


# ============================================================
# VOICE ENGINE
# ============================================================

_JARVIS_UI_QUEUE = None
_SPEAK_LOCK = threading.RLock()

engine = pyttsx3.init("sapi5")
engine.setProperty("rate", 205)
engine.setProperty("volume", 1.0)

voices = engine.getProperty("voices")

if voices:
    for voice in voices:
        if "english" in voice.name.lower():
            engine.setProperty("voice", voice.id)
            break


def speak(message):
    print("\nJARVIS:", message)
    if _JARVIS_UI_QUEUE is not None:
        try:
            _JARVIS_UI_QUEUE.put(("response", str(message)))
        except Exception:
            pass

    try:
        with _SPEAK_LOCK:
            engine.say(str(message))
            engine.runAndWait()
    except Exception as error:
        print("Voice error:", error)


# ============================================================
# ADVANCED VOLUME CONTROL (0-100%)
# ============================================================

def get_volume():
    try:
        device = AudioUtilities.GetSpeakers()
        volume = device.EndpointVolume
        return round(volume.GetMasterVolumeLevelScalar() * 100)

    except Exception as error:
        print("Volume error:", error)
        return 0


def set_volume(level):
    try:
        level = max(0, min(100, int(level)))

        device = AudioUtilities.GetSpeakers()
        volume = device.EndpointVolume

        volume.SetMasterVolumeLevelScalar(level / 100, None)
        volume.SetMute(0, None)

        speak(f"Volume set to {level} percent.")

    except Exception as error:
        print("Volume error:", error)
        speak("Sorry, I could not change the volume.")


def increase_volume(amount=10):
    current = get_volume()
    set_volume(min(100, current + amount))


def decrease_volume(amount=10):
    current = get_volume()
    set_volume(max(0, current - amount))


def mute_volume():
    try:
        device = AudioUtilities.GetSpeakers()
        device.EndpointVolume.SetMute(1, None)
        speak("Volume muted.")

    except Exception as error:
        print("Mute error:", error)
        speak("Could not mute volume.")


def unmute_volume():
    try:
        device = AudioUtilities.GetSpeakers()
        device.EndpointVolume.SetMute(0, None)
        speak("Volume unmuted.")

    except Exception as error:
        print("Unmute error:", error)
        speak("Could not unmute volume.")


# ============================================================
# SPEECH RECOGNITION (ENGLISH ONLY)
# ============================================================

def listen():
    """Listen on the default mic and stop shortly after the user finishes speaking.

    Uses sounddevice directly (not PyAudio), a short noise-floor calibration,
    and a moderate adaptive threshold. This avoids recording a fixed 5 seconds
    for every short command while keeping normal microphone sensitivity.
    """
    print("\nListening... speak now")
    if _JARVIS_UI_QUEUE is not None:
        _JARVIS_UI_QUEUE.put(("status", "LISTENING", "Speak now"))

    try:
        device = sd.query_devices(kind="input")
        sample_rate = int(device["default_samplerate"])
        block_size = BLOCK_SIZE
        silence_blocks_needed = max(1, int(SILENCE_LIMIT * sample_rate / block_size))
        max_blocks = max(1, int(MAX_RECORD_SECONDS * sample_rate / block_size))
        timeout_blocks = max(1, int(START_TIMEOUT * sample_rate / block_size))

        frames = []
        noise_levels = []
        started = False
        silent_blocks = 0
        speech_blocks = 0

        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            blocksize=block_size,
            device=None,
        ) as stream:
            # Brief calibration while waiting; no aggressive gain or filtering.
            calibration_blocks = max(4, int(0.22 * sample_rate / block_size))
            for _ in range(calibration_blocks):
                chunk, _overflowed = stream.read(block_size)
                samples = np.asarray(chunk, dtype=np.int16).reshape(-1)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0
                noise_levels.append(rms)

            noise_floor = float(np.median(noise_levels)) if noise_levels else 0.0
            threshold = max(260.0, min(900.0, noise_floor * 2.4 + 90.0))

            for block_index in range(max_blocks):
                chunk, _overflowed = stream.read(block_size)
                samples = np.asarray(chunk, dtype=np.int16).reshape(-1)
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0

                if not started:
                    if rms >= threshold:
                        started = True
                        frames.append(samples.copy())
                        speech_blocks = 1
                    elif block_index >= timeout_blocks:
                        break
                    continue

                frames.append(samples.copy())
                if rms >= threshold:
                    speech_blocks += 1
                    silent_blocks = 0
                else:
                    silent_blocks += 1
                    if silent_blocks >= silence_blocks_needed:
                        break

        if not started or speech_blocks < 2 or not frames:
            if _JARVIS_UI_QUEUE is not None:
                _JARVIS_UI_QUEUE.put(("status", "READY", "Waiting for your command"))
            return ""

        audio_bytes = np.concatenate(frames).astype(np.int16, copy=False).tobytes()
        audio = sr.AudioData(audio_bytes, sample_rate, 2)

    except Exception as error:
        print("Microphone error:", error)
        print("Check Windows Settings > System > Sound > Input and select your microphone.")
        return ""

    recognizer = sr.Recognizer()
    recognizer.operation_timeout = 5
    try:
        command = recognizer.recognize_google(audio, language=LANGUAGE)
    except sr.UnknownValueError:
        print("I could not understand that. Please speak in English and try again.")
        return ""
    except sr.RequestError:
        print("Speech recognition request failed. Check your internet connection.")
        return ""
    except Exception as error:
        print("Speech recognition error:", error)
        return ""

    command = str(command).strip()
    if command:
        print("YOU:", command)
        if _JARVIS_UI_QUEUE is not None:
            _JARVIS_UI_QUEUE.put(("heard", command))
            _JARVIS_UI_QUEUE.put(("status", "THINKING", "Processing your command"))
    elif _JARVIS_UI_QUEUE is not None:
        _JARVIS_UI_QUEUE.put(("status", "READY", "Waiting for your command"))
    return command

def open_chrome(url):
    paths = [
        os.path.join(
            os.environ.get("PROGRAMFILES", ""),
            "Google", "Chrome", "Application", "chrome.exe"
        ),
        os.path.join(
            os.environ.get("PROGRAMFILES(X86)", ""),
            "Google", "Chrome", "Application", "chrome.exe"
        ),
        os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Google", "Chrome", "Application", "chrome.exe"
        )
    ]

    chrome = next(
        (p for p in paths if p and os.path.exists(p)),
        None
    )

    try:
        if chrome:
            subprocess.Popen([chrome, url])
        else:
            webbrowser.open(url)

        return True

    except Exception as error:
        print("Browser error:", error)
        webbrowser.open(url)
        return True


# ============================================================
# WEBSITE DIRECTORY + UNIVERSAL WINDOWS/WEB OPENER
# ============================================================

# This dictionary was missing in the previous file, causing the WEBSITES
# NameError. Add or edit website shortcuts here whenever needed.
WEBSITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "whatsapp": "https://web.whatsapp.com",
    "gmail": "https://mail.google.com",
    "chatgpt": "https://chatgpt.com",
    "spotify": "https://open.spotify.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.in",
    "flipkart": "https://www.flipkart.com",
    "google maps": "https://maps.google.com",
    "maps": "https://maps.google.com",
    "github": "https://github.com",
    "linkedin": "https://www.linkedin.com",
    "reddit": "https://www.reddit.com",
    "canva": "https://www.canva.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
    "bing": "https://www.bing.com",
    "wikipedia": "https://www.wikipedia.org",
    "browser": "https://www.google.com",
    "notion": "https://www.notion.so",
    "discord": "https://discord.com/app",
    "twitch": "https://www.twitch.tv",
    "pinterest": "https://www.pinterest.com",
    "tiktok": "https://www.tiktok.com",
    "yahoo": "https://www.yahoo.com",
    "outlook": "https://outlook.live.com",
    "microsoft": "https://www.microsoft.com",
    "office": "https://www.office.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google docs": "https://docs.google.com",
    "docs": "https://docs.google.com",
    "google sheets": "https://sheets.google.com",
    "sheets": "https://sheets.google.com",
    "google slides": "https://slides.google.com",
    "slides": "https://slides.google.com",
    "google calendar": "https://calendar.google.com",
    "calendar": "https://calendar.google.com",
    "google translate": "https://translate.google.com",
    "translate": "https://translate.google.com",
    "prime video": "https://www.primevideo.com",
    "hotstar": "https://www.hotstar.com",
    "jio cinema": "https://www.jiocinema.com",
    "coursera": "https://www.coursera.org",
    "udemy": "https://www.udemy.com",
    "stack overflow": "https://stackoverflow.com",
    "medium": "https://medium.com",
    "quora": "https://www.quora.com",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com"
}

WINDOWS_LOCATIONS = {
    "recycle bin": "shell:RecycleBinFolder",
    "recyclebin": "shell:RecycleBinFolder",
    "this pc": "shell:MyComputerFolder",
    "my computer": "shell:MyComputerFolder",
    "control panel": "control.exe",
    "settings": "ms-settings:",
    "windows settings": "ms-settings:",
    "display settings": "ms-settings:display",
    "sound settings": "ms-settings:sound",
    "wifi settings": "ms-settings:network-wifi",
    "network settings": "ms-settings:network",
    "bluetooth settings": "ms-settings:bluetooth",
    "camera": "microsoft.windows.camera:",
    "microsoft store": "ms-windows-store:",
    "task manager": "taskmgr.exe",
    "device manager": "devmgmt.msc",
    "run": "explorer.exe shell:AppsFolder\\Microsoft.Windows.Explorer",
    "downloads folder": str(Path.home() / "Downloads"),
    "documents folder": str(Path.home() / "Documents"),
    "desktop folder": str(Path.home() / "Desktop"),
    "pictures folder": str(Path.home() / "Pictures"),
    "music folder": str(Path.home() / "Music"),
    "videos folder": str(Path.home() / "Videos")
}


def _normal_name(value):
    return re.sub(r"\s+", " ", str(value).lower().strip())


def _start_windows_target(target):
    """Open a Windows shell target, URL, file, folder, or app."""
    try:
        if os.name == "nt":
            # os.startfile understands shell: locations, URLs, files and folders.
            os.startfile(str(target))
        else:
            subprocess.Popen([str(target)])
        return True
    except Exception as error:
        print("Open target error:", error)
        return False


def _find_start_menu_shortcut(target):
    """Find an installed app shortcut by its visible Start Menu name."""
    wanted = _normal_name(target)
    roots = [
        Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs"
    ]
    for root in roots:
        if not root.is_dir():
            continue
        try:
            # Start Menu folders are normally small; match shortcut names only.
            for shortcut in root.rglob("*.lnk"):
                if _normal_name(shortcut.stem) == wanted:
                    return shortcut
        except (OSError, PermissionError):
            continue
    return None


def open_anything(target, allow_web_search=True):
    """Open almost any spoken Windows target or web destination quickly."""
    target = str(target).strip().strip('"').strip("'")
    name = _normal_name(target)
    if not name:
        return False

    # 1) Known Windows shell destinations and system pages.
    if name in WINDOWS_LOCATIONS:
        destination = WINDOWS_LOCATIONS[name]
        ok = _start_windows_target(destination)
        if ok:
            speak("Opening " + target)
            return True

    # 2) Known apps and user folders already supported by JARVIS.
    if name in APPS:
        try:
            subprocess.Popen(APPS[name], shell=isinstance(APPS[name], str) and any(c in APPS[name] for c in " &|"))
            speak("Opening " + target)
            return True
        except Exception as error:
            print("Application launch error:", error)

    if name in FOLDERS:
        folder = FOLDERS[name]
        if folder.exists():
            ok = _start_windows_target(folder)
            if ok:
                speak("Opening " + target)
                return True

    # 3) Direct path, including paths containing spaces.
    expanded = os.path.expandvars(os.path.expanduser(target))
    try:
        candidate = Path(expanded)
        if candidate.exists():
            ok = _start_windows_target(candidate)
            if ok:
                speak("Opening " + target)
                return True
    except (OSError, ValueError):
        pass

    # 4) Website shortcuts and arbitrary domains/URLs.
    if name in WEBSITES:
        open_chrome(WEBSITES[name])
        speak("Opening " + target)
        return True

    if re.match(r"^(https?://|www\.)", target, re.I):
        url = target if re.match(r"^https?://", target, re.I) else "https://" + target
        open_chrome(url)
        speak("Opening website")
        return True

    # A bare domain such as example.com is treated as a website.
    if re.fullmatch(r"[a-z0-9][a-z0-9.-]*\.[a-z]{2,}(?::\d+)?(?:/[^ ]*)?", target, re.I):
        open_chrome("https://" + target)
        speak("Opening website")
        return True

    # 5) App aliases available through PATH or Start Menu shortcuts.
    executable = shutil.which(target) or shutil.which(target + ".exe")
    if executable:
        try:
            subprocess.Popen([executable])
            speak("Opening " + target)
            return True
        except Exception as error:
            print("Executable launch error:", error)

    shortcut = _find_start_menu_shortcut(target)
    if shortcut:
        ok = _start_windows_target(shortcut)
        if ok:
            speak("Opening " + target)
            return True

    # 6) Use Windows Search for apps/files that were not in the quick lists.
    if os.name == "nt":
        try:
            search_uri = "search-ms:query=" + urllib.parse.quote(target)
            os.startfile(search_uri)
            speak("Searching your PC for " + target)
            return True
        except Exception as error:
            print("Windows Search error:", error)

    # 7) Last resort: search the web rather than failing silently.
    if allow_web_search:
        google_search(target)
        return True
    return False


def open_youtube_video(query):
    """Open YouTube search results for the requested video."""
    query = query.strip()
    if not query:
        return False
    url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
    open_chrome(url)
    speak("Here are YouTube results for " + query + ". Select the video to play it.")
    return True

def open_website(name):
    key = _normal_name(name)
    url = WEBSITES.get(key)
    if url:
        open_chrome(url)
        speak("Opening " + name)
        return True
    return open_anything(name)


def google_search(query):
    url = "https://www.google.com/search?q=" + urllib.parse.quote(query)
    open_chrome(url)
    speak("Searching Google for " + query)


def youtube_search(query):
    url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
    open_chrome(url)
    speak("Searching YouTube for " + query)


def open_youtube_shorts():
    speak("Opening YouTube Shorts.")
    open_chrome("https://www.youtube.com/shorts/")


def open_instagram_reels():
    speak("Opening Instagram Reels.")
    open_chrome("https://www.instagram.com/reels/")


# ============================================================
# ADVANCED BROWSER CONTROL
# ============================================================

def close_browser_tab():
    speak("Closing current browser tab.")
    pyautogui.hotkey("ctrl", "w")


def close_previous_tab():
    speak("Closing previous tab.")
    pyautogui.hotkey("ctrl", "shift", "tab")
    time.sleep(0.3)
    pyautogui.hotkey("ctrl", "w")


def close_all_tabs():
    speak(
        "Closing the current browser window. "
        "This may close all its tabs."
    )
    pyautogui.hotkey("ctrl", "shift", "w")


def switch_tab():
    speak("Switching to next tab.")
    pyautogui.hotkey("ctrl", "tab")


def previous_tab():
    speak("Switching to previous tab.")
    pyautogui.hotkey("ctrl", "shift", "tab")


def reopen_tab():
    speak("Reopening last closed tab.")
    pyautogui.hotkey("ctrl", "shift", "t")


def refresh_browser():
    speak("Refreshing page.")
    pyautogui.press("f5")


def new_browser_tab():
    speak("Opening a new tab.")
    pyautogui.hotkey("ctrl", "t")


def browser_home():
    speak("Going to browser home.")
    pyautogui.hotkey("alt", "home")


# ============================================================
# REELS AND SHORTS SCROLL CONTROL
# ============================================================

def focus_browser_video():
    screen_width, screen_height = pyautogui.size()

    # Move the pointer over the video without clicking it. A click in the
    # middle of a video can accidentally pause or resume playback.
    pyautogui.moveTo(
        screen_width // 2,
        screen_height // 2,
        duration=0
    )


def scroll_reel_down():
    try:
        focus_browser_video()

        # Try moving to the next video.
        pyautogui.press("pagedown")
        time.sleep(0.4)

        # Scroll the feed as an additional navigation attempt.
        pyautogui.scroll(-5)

        speak("Next reel command sent.")

    except Exception as error:
        print("Next reel error:", error)
        speak("Could not move to the next reel.")


def scroll_reel_up():
    try:
        focus_browser_video()

        pyautogui.press("pageup")
        time.sleep(0.4)

        pyautogui.scroll(5)

        speak("Previous reel command sent.")

    except Exception as error:
        print("Previous reel error:", error)
        speak("Could not move to the previous reel.")


def scroll_reel_down_more():
    try:
        focus_browser_video()
        pyautogui.scroll(-10)
        speak("Scrolling down.")

    except Exception as error:
        print("Scroll error:", error)
        speak("Could not scroll down.")


def scroll_reel_up_more():
    try:
        focus_browser_video()
        pyautogui.scroll(10)
        speak("Scrolling up.")

    except Exception as error:
        print("Scroll error:", error)
        speak("Could not scroll up.")


# ============================================================
# BASIC VOLUME KEYBOARD CONTROL
# ============================================================

def volume_up():
    increase_volume(10)


def volume_down():
    decrease_volume(10)


# ============================================================
# MEDIA CONTROL
# ============================================================

def play_pause_media():
    pyautogui.press("playpause")
    speak("Toggling media playback.")


def resume_video():
    pyautogui.press("playpause")
    speak("Resuming video.")


def pause_video():
    pyautogui.press("playpause")
    speak("Pausing video.")


def next_media():
    pyautogui.press("nexttrack")
    speak("Next track.")


def previous_media():
    pyautogui.press("prevtrack")
    speak("Previous track.")


# ============================================================
# BLUETOOTH CONTROL
# ============================================================

def open_bluetooth_settings():
    speak("Opening Bluetooth settings.")

    try:
        subprocess.Popen(
            ["cmd", "/c", "start", "", "ms-settings:bluetooth"],
            shell=False
        )

    except Exception as error:
        print("Bluetooth error:", error)
        speak("Could not open Bluetooth settings.")


def bluetooth_help():
    speak(
        "Turn on Bluetooth. Select Add device, "
        "choose Bluetooth, and select your device. "
        "Make sure your device is in pairing mode."
    )

    open_bluetooth_settings()


def open_device_manager():
    speak("Opening Windows Device Manager.")
    subprocess.Popen("devmgmt.msc", shell=True)


def open_windows_settings(page="home"):
    """Open a supported Windows Settings page without changing its settings."""
    pages = {
        "home": "",
        "wifi": "network-wifi",
        "network": "network-status",
        "bluetooth": "bluetooth",
        "display": "display",
        "sound": "sound",
        "apps": "appsfeatures",
        "updates": "windowsupdate",
        "personalization": "personalization",
        "storage": "storagesense",
        "power": "powersleep",
        "privacy": "privacy",
    }
    target = pages.get(page, "")
    uri = "ms-settings:" + target
    try:
        if os.name == "nt":
            os.startfile(uri)
        else:
            speak("Windows Settings controls are available on Windows.")
            return False
        label = "Windows Settings" if page == "home" else page + " settings"
        speak("Opening " + label + ".")
        return True
    except Exception as error:
        print("Windows Settings error:", error)
        speak("I could not open that Settings page.")
        return False


def change_brightness(amount):
    """Adjust laptop display brightness when supported by the hardware."""
    if sbc is None:
        speak("Brightness control needs the optional screen-brightness-control package. Opening display settings instead.")
        open_windows_settings("display")
        return False
    try:
        current_values = sbc.get_brightness()
        current = int(current_values[0] if isinstance(current_values, list) else current_values)
        target = max(0, min(100, current + int(amount)))
        sbc.set_brightness(target)
        speak(f"Brightness set to {target} percent.")
        return True
    except Exception as error:
        print("Brightness control error:", error)
        speak("This display does not support direct brightness control. Opening display settings.")
        open_windows_settings("display")
        return False


def set_brightness(level):
    if sbc is None:
        speak("Brightness control needs the optional screen-brightness-control package. Opening display settings instead.")
        open_windows_settings("display")
        return False
    try:
        target = max(0, min(100, int(level)))
        sbc.set_brightness(target)
        speak(f"Brightness set to {target} percent.")
        return True
    except Exception as error:
        print("Brightness control error:", error)
        speak("I could not change brightness on this display.")
        return False


def report_battery_status():
    try:
        battery = psutil.sensors_battery()
        if battery is None:
            speak("Battery information is not available. Your computer may be a desktop PC.")
            return
        state = "charging" if battery.power_plugged else "not charging"
        remaining = ""
        if battery.secsleft not in (psutil.POWER_TIME_UNLIMITED, psutil.POWER_TIME_UNKNOWN) and battery.secsleft >= 0:
            minutes = int(battery.secsleft // 60)
            remaining = f", approximately {minutes // 60} hours and {minutes % 60} minutes remaining"
        speak(f"Battery is at {battery.percent:.0f} percent and {state}{remaining}.")
    except Exception as error:
        print("Battery status error:", error)
        speak("I could not read the battery status.")


KEYBOARD_SHORTCUTS = {
    "copy": ("ctrl", "c"),
    "paste": ("ctrl", "v"),
    "cut": ("ctrl", "x"),
    "select all": ("ctrl", "a"),
    "undo": ("ctrl", "z"),
    "redo": ("ctrl", "y"),
    "save": ("ctrl", "s"),
    "find": ("ctrl", "f"),
    "print": ("ctrl", "p"),
    "task manager": ("ctrl", "shift", "esc"),
    "snip screen": ("win", "shift", "s"),
}


def run_keyboard_shortcut(name):
    keys = KEYBOARD_SHORTCUTS.get(name)
    if not keys:
        speak("That shortcut is not available.")
        return False
    try:
        pyautogui.hotkey(*keys)
        speak(name.capitalize() + ".")
        return True
    except Exception as error:
        print("Keyboard shortcut error:", error)
        speak("I could not perform that keyboard shortcut.")
        return False


# ============================================================
# APPLICATION CONTROL
# ============================================================

APPS = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "command prompt": "cmd.exe",
    "task manager": "taskmgr.exe",
    "control panel": "control.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "snipping tool": "SnippingTool.exe"
}


def open_app(name):
    if name not in APPS:
        return False

    try:
        subprocess.Popen(APPS[name])
        speak("Opening " + name)
        return True

    except Exception as error:
        print(error)
        speak("Could not open " + name)
        return True


# ============================================================
# FOLDER CONTROL
# ============================================================

FOLDERS = {
    "downloads": Path.home() / "Downloads",
    "documents": Path.home() / "Documents",
    "desktop": Path.home() / "Desktop",
    "pictures": Path.home() / "Pictures",
    "music": Path.home() / "Music",
    "videos": Path.home() / "Videos"
}


def open_folder(name):
    folder = FOLDERS.get(name)

    if folder is None:
        return False

    if folder.exists():
        os.startfile(str(folder))
        speak("Opening " + name)
    else:
        speak("Folder does not exist.")

    return True


# ============================================================
# MUSIC LIBRARY
# ============================================================

MUSIC_LIBRARY = {
    "romantic": [
        "Tum Se Hi Mohit Chauhan",
        "Kesariya Arijit Singh",
        "Apna Bana Le Arijit Singh",
        "Raataan Lambiyan",
        "Hawayein Arijit Singh"
    ],

    "sad": [
        "Channa Mereya Arijit Singh",
        "Agar Tum Saath Ho",
        "Phir Bhi Tumko Chaahunga",
        "Hamari Adhuri Kahani"
    ],

    "energetic": [
        "Zinda Bhaag Milkha Bhaag",
        "Malhari Bajirao Mastani",
        "Kar Har Maidaan Fateh",
        "Apna Time Aayega"
    ],

    "party": [
        "Kala Chashma",
        "Nashe Si Chadh Gayi",
        "London Thumakda"
    ],

    "relaxing": [
        "Iktara",
        "Kun Faya Kun",
        "Ilahi",
        "Safarnama"
    ],


    "english": [
        "Perfect Ed Sheeran",
        "Believer Imagine Dragons",
        "Night Changes One Direction",
        "Shape of You Ed Sheeran"
    ],

    "bhajan": [
        "Shri Krishna Govind Hare Murari",
        "Achyutam Keshavam",
        "Hanuman Chalisa",
        "Ram Siya Ram"
    ]
}

recent_songs = []


def find_youtube_video(query):
    if yt_dlp is None:
        speak("Install yt-dlp for automatic song selection.")
        return None

    try:
        options = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True
        }

        with yt_dlp.YoutubeDL(options) as ydl:
            results = ydl.extract_info(
                "ytsearch1:" + query,
                download=False
            )

        entries = results.get("entries", [])

        if not entries:
            return None

        video_id = entries[0].get("id")

        if not video_id:
            return None

        return "https://www.youtube.com/watch?v=" + video_id

    except Exception as error:
        print("YouTube error:", error)
        return None


def play_song(song):
    speak("Finding " + song)

    url = find_youtube_video(song)

    if url:
        speak("Opening " + song)
        open_chrome(url)
    else:
        youtube_search(song)


def play_music_mood(mood):
    global recent_songs

    songs = MUSIC_LIBRARY.get(mood)

    if not songs:
        speak("Unknown music category.")
        return

    available = [
        song for song in songs
        if song not in recent_songs
    ]

    if not available:
        recent_songs.clear()
        available = songs[:]

    song = random.choice(available)

    recent_songs.append(song)

    if len(recent_songs) > 5:
        recent_songs.pop(0)

    play_song(song)


def play_next_song():
    play_music_mood("english")


# ============================================================
# COMPUTER STATUS
# ============================================================

def format_size(size):
    if size >= 1024 ** 3:
        return f"{size / 1024**3:.2f} GB"

    if size >= 1024 ** 2:
        return f"{size / 1024**2:.2f} MB"

    if size >= 1024:
        return f"{size / 1024:.2f} KB"

    return f"{size} bytes"


def computer_status():
    cpu = psutil.cpu_percent(interval=1)
    memory = psutil.virtual_memory()

    disk = psutil.disk_usage(
        os.environ.get("SystemDrive", "C:") + "\\"
    )

    speak(
        f"Processor usage is {cpu} percent. "
        f"Memory usage is {memory.percent} percent. "
        f"Disk usage is {disk.percent} percent. "
        f"Free storage is {format_size(disk.free)}."
    )


# ============================================================
# WINDOWS PERFORMANCE CHECKS AND SAFE OPTIMISATION
# Added without removing or replacing existing JARVIS features.
# ============================================================

def _format_uptime():
    seconds = max(0, int(time.time() - psutil.boot_time()))
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes = remainder // 60
    parts = []
    if days: parts.append(f"{days} days")
    if hours: parts.append(f"{hours} hours")
    parts.append(f"{minutes} minutes")
    return ", ".join(parts)


def _top_processes(metric="cpu", limit=5):
    rows = []
    try:
        # Prime CPU counters, then sample briefly for meaningful percentages.
        for proc in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                proc.cpu_percent(None)
                rows.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        time.sleep(0.7)
        results = []
        for proc in rows:
            try:
                name = proc.info.get("name") or "Unknown"
                if metric == "memory":
                    value = proc.info.get("memory_info")
                    amount = value.rss if value else 0
                else:
                    amount = proc.cpu_percent(None)
                results.append((name, amount))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return sorted(results, key=lambda item: item[1], reverse=True)[:limit]
    except Exception as error:
        print("Process inspection error:", error)
        return []


def _list_startup_programs():
    """Read common Windows startup locations; never disable or change entries."""
    if os.name != "nt":
        return []
    items = []
    try:
        import winreg
        locations = [
            (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run"),
            (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Run"),
        ]
        for hive, key_path in locations:
            try:
                with winreg.OpenKey(hive, key_path) as key:
                    index = 0
                    while True:
                        try:
                            name, value, _ = winreg.EnumValue(key, index)
                            items.append((name, str(value)[:180]))
                            index += 1
                        except OSError:
                            break
            except OSError:
                continue
    except Exception as error:
        print("Startup app inspection error:", error)
    return items


def open_task_manager_performance():
    """Open Task Manager and report current CPU, RAM, disk and uptime."""
    try:
        if os.name == "nt":
            subprocess.Popen(["taskmgr.exe"])
    except Exception as error:
        print("Task Manager launch error:", error)
    try:
        cpu = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\")
        uptime = _format_uptime()
        print("\n===== WINDOWS PERFORMANCE =====")
        print(f"CPU: {cpu:.1f}% | RAM: {memory.percent:.1f}% ({format_size(memory.used)} / {format_size(memory.total)})")
        print(f"Disk: {disk.percent:.1f}% used | Free: {format_size(disk.free)}")
        print("System uptime:", uptime)
        cpu_rows = _top_processes("cpu")
        ram_rows = _top_processes("memory")
        print("\nTop CPU processes:")
        for name, value in cpu_rows: print(f"  {name}: {value:.1f}%")
        print("Top RAM processes:")
        for name, value in ram_rows: print(f"  {name}: {format_size(value)}")
        speak(f"Task Manager is open. CPU usage is {cpu:.0f} percent. RAM usage is {memory.percent:.0f} percent. Disk usage is {disk.percent:.0f} percent. System uptime is {uptime}.")
    except Exception as error:
        print("Performance check error:", error)
        speak("I could not read all performance details. Task Manager has been opened if available.")


def report_cpu_usage():
    rows = _top_processes("cpu")
    if rows:
        print("\nTop CPU processes:")
        for name, value in rows: print(f"{name}: {value:.1f}%")
        speak("I listed the processes using the most processor time in the terminal.")
    else:
        speak("I could not read process CPU usage.")


def report_ram_usage():
    memory = psutil.virtual_memory()
    rows = _top_processes("memory")
    print(f"RAM: {memory.percent:.1f}% used ({format_size(memory.used)} of {format_size(memory.total)})")
    for name, value in rows: print(f"{name}: {format_size(value)}")
    speak(f"RAM usage is {memory.percent:.0f} percent. I listed the largest memory-using processes in the terminal.")


def report_startup_apps():
    items = _list_startup_programs()
    print("\n===== WINDOWS STARTUP PROGRAMS =====")
    if not items:
        print("No startup entries found in the checked locations, or access was unavailable.")
        speak("I could not find startup entries in the checked locations.")
        return
    for name, command in items: print(f"- {name}: {command}")
    speak(f"I found {len(items)} startup entries. Their names are listed in the terminal. I have not disabled anything.")


def report_system_uptime():
    uptime = _format_uptime()
    print("System uptime:", uptime)
    speak("Windows has been running for " + uptime + ".")


def safe_windows_optimisation():
    """Perform a read-only health check; do not kill processes or change services."""
    speak("Starting a safe Windows performance check. I will not close apps or change startup settings automatically.")
    open_task_manager_performance()
    startup = _list_startup_programs()
    print(f"\nStartup programs found: {len(startup)}")
    print("Review the list before disabling anything in Windows Settings.")
    speak("Performance check complete. Review the CPU and memory lists and startup programs before making changes.")


# ============================================================
# SAFE TEMP FILE CLEANING
# ============================================================

def clean_temp_files():
    temp_dir = Path(tempfile.gettempdir())

    removed = 0
    recovered = 0

    cutoff = time.time() - (7 * 24 * 60 * 60)

    speak("Checking old temporary files.")

    for item in temp_dir.iterdir():
        try:
            if item.is_symlink():
                continue

            if item.stat().st_mtime > cutoff:
                continue

            if item.is_dir():
                size = sum(
                    f.stat().st_size
                    for f in item.rglob("*")
                    if f.is_file()
                )

                shutil.rmtree(item)

            else:
                size = item.stat().st_size
                item.unlink()

            removed += 1
            recovered += size

        except (PermissionError, OSError):
            continue

    speak(
        f"Cleanup completed. Removed {removed} items "
        f"and freed approximately {format_size(recovered)}."
    )


# ============================================================
# SCREENSHOT AND COMPUTER ACTIONS
# ============================================================

def take_screenshot():
    folder = Path.home() / "Pictures" / "JARVIS Screenshots"

    folder.mkdir(parents=True, exist_ok=True)

    filename = datetime.now().strftime(
        "Screenshot_%Y%m%d_%H%M%S.png"
    )

    path = folder / filename

    pyautogui.screenshot().save(str(path))

    speak("Screenshot saved successfully.")


def _active_window_title():
    """Return the title of the currently focused Windows window, if available."""
    if os.name != "nt":
        return ""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        length = user32.GetWindowTextLengthW(hwnd)
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value
    except Exception:
        return ""


def correct_spelling(text):
    """Correct common English spelling mistakes without changing the intent."""
    text = str(text).strip()
    if not text or _spell_corrector is None:
        return text

    try:
        corrected = _spell_corrector(text)
        # Keep the original if the correction library returns an empty value.
        return corrected.strip() if corrected and corrected.strip() else text
    except Exception as error:
        print("Spelling correction error:", error)
        return text


def type_text(text, target=None):
    """Type only into the text field currently focused by the user.

    This function never opens an app, website, browser tab, or search page,
    and never switches windows. The user chooses the destination by clicking
    the desired text field before speaking the Type command.
    """
    text = str(text).strip()
    if not text:
        speak("Tell me what to type.")
        return

    original_text = text
    text = correct_spelling(text)
    if text != original_text:
        print("SPELLING CORRECTED:", text)

    # Do not change focus. Whatever app or website currently owns the cursor
    # receives the text (for example WhatsApp, Instagram, Chrome, or Word).
    speak("Typing in the currently selected field.")
    time.sleep(0.15)
    try:
        pyautogui.write(text, interval=0.001)
        speak("Done.")
    except Exception as error:
        print("Typing error:", error)
        speak("I could not type there. Please click inside the text field and try again.")


def _load_json(path, default):
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
    except Exception as error:
        print("Data read error:", error)
    return default


def _save_json(path, value):
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
        return True
    except Exception as error:
        print("Data save error:", error)
        return False


def remember_fact(fact):
    fact = str(fact).strip().rstrip(".")
    if not fact:
        speak("Tell me what you want me to remember.")
        return
    items = _load_json(MEMORY_FILE, [])
    items.append({"text": fact, "saved_at": datetime.now().isoformat(timespec="seconds")})
    _save_json(MEMORY_FILE, items[-200:])
    speak("I will remember that.")


def recall_memory():
    items = _load_json(MEMORY_FILE, [])
    if not items:
        speak("I do not have any saved personal notes yet.")
        return
    recent = items[-10:]
    summary = "; ".join(item.get("text", "") for item in recent if item.get("text"))
    speak("Here are the latest things I remember: " + summary[:700])


def add_reminder(text, minutes):
    try:
        minutes = max(1, min(int(minutes), 60 * 24 * 30))
        due = datetime.now().timestamp() + minutes * 60
        reminders = _load_json(REMINDERS_FILE, [])
        reminders.append({"text": text.strip(), "due": due, "created": datetime.now().isoformat(timespec="seconds")})
        _save_json(REMINDERS_FILE, reminders)
        speak(f"Reminder set for {minutes} minutes from now: {text}.")
        start_reminder_service()
    except Exception as error:
        print("Reminder error:", error)
        speak("I could not set that reminder.")


def start_reminder_service():
    global _REMINDER_THREAD_STARTED
    if _REMINDER_THREAD_STARTED:
        return
    _REMINDER_THREAD_STARTED = True
    def worker():
        while True:
            try:
                reminders = _load_json(REMINDERS_FILE, [])
                now = datetime.now().timestamp()
                pending = []
                for item in reminders:
                    if float(item.get("due", 0)) <= now:
                        speak("Reminder: " + str(item.get("text", "Your reminder")))
                    else:
                        pending.append(item)
                if len(pending) != len(reminders):
                    _save_json(REMINDERS_FILE, pending)
            except Exception as error:
                print("Reminder service error:", error)
            time.sleep(5)
    threading.Thread(target=worker, daemon=True, name="JARVIS-Reminders").start()


# ============================================================
# SMART SCREEN GUARDIAN (GEMINI VISION + VOICE WARNINGS)
# ============================================================

def _guardian_should_skip_window(title):
    """Avoid sending screenshots from windows whose title suggests sensitive use."""
    lowered = (title or "").lower()
    return any(word in lowered for word in GUARDIAN_EXCLUDED_WINDOW_KEYWORDS)


def _guardian_capture_jpeg():
    """Capture the visible desktop in memory; never save monitoring screenshots."""
    image = pyautogui.screenshot()
    image.thumbnail((1440, 900))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=65, optimize=True)
    return buffer.getvalue()


def _guardian_analyse_image(image_bytes, window_title):
    """Ask Gemini to identify only clear, context-supported risks or mistakes."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    prompt = f"""You are JARVIS Smart Screen Guardian, an assistant reviewing a single computer screenshot.
Foreground window title: {window_title[:180]}

Find only a clear, meaningful risk or likely mistake visible in the screenshot.
Do not call normal browsing, gaming, typing, coding, or ordinary UI activity a mistake.
Do not infer intent from ambiguous context. If unsure, return no warning.
Look for concrete issues such as a likely phishing/scam warning, an obviously destructive confirmation,
a serious visible code/runtime error, an unintended dangerous setting, or a clear mismatch between
visible instructions and the current action. Do not claim a download is malware based only on its name.
Do not repeat or transcribe passwords, authentication codes, private messages, or personal data.
Never recommend clicking links, downloading/running files, entering credentials, deleting data,
submitting forms, or sending messages.

Return valid JSON only, with this schema:
{{"risk":"none|low|medium|high","warning":"short spoken warning or empty string","reason":"brief evidence-based reason","suggested_action":"none|undo|escape"}}
Only use suggested_action=undo when the screenshot clearly shows an immediately mistaken edit/action
that can plausibly be reverted with Ctrl+Z. Use escape only when a modal/dialog visibly appears accidental.
Otherwise use none. If risk is none or low, warning must be empty and suggested_action must be none.
"""
    payload = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(image_bytes).decode("ascii")}}
        ]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 220, "responseMimeType": "application/json"}
    }
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(GUARDIAN_MODEL, safe='')}:generateContent?key={urllib.parse.quote(api_key)}"
    )
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        result = json.loads(response.read().decode("utf-8"))
    text_value = result["candidates"][0]["content"]["parts"][0].get("text", "")
    text_value = text_value.strip()
    if text_value.startswith("```"):
        text_value = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_value, flags=re.IGNORECASE)
    parsed = json.loads(text_value)
    risk = str(parsed.get("risk", "none")).lower()
    if risk not in {"none", "low", "medium", "high"}:
        risk = "none"
    action = str(parsed.get("suggested_action", "none")).lower()
    if action not in {"none", "undo", "escape"}:
        action = "none"
    return {
        "risk": risk,
        "warning": str(parsed.get("warning", ""))[:280].strip(),
        "reason": str(parsed.get("reason", ""))[:350].strip(),
        "suggested_action": action,
    }


def _guardian_worker():
    global _GUARDIAN_PENDING_ACTION, _GUARDIAN_LAST_WARNING, _GUARDIAN_LAST_WARNING_AT
    print("[JARVIS Guardian] Monitoring started. Screenshots are sent to Google Gemini for analysis.")
    while not _GUARDIAN_STOP.is_set():
        try:
            title = _active_window_title()
            if _guardian_should_skip_window(title):
                _GUARDIAN_STOP.wait(GUARDIAN_INTERVAL_SECONDS)
                continue

            screenshot_bytes = _guardian_capture_jpeg()
            result = _guardian_analyse_image(screenshot_bytes, title)
            risk = result["risk"]
            warning = result["warning"]
            action = result["suggested_action"]

            if risk in {"medium", "high"} and warning:
                now = time.time()
                should_warn = (
                    warning.lower() != _GUARDIAN_LAST_WARNING.lower()
                    or now - _GUARDIAN_LAST_WARNING_AT >= GUARDIAN_WARNING_COOLDOWN
                )
                if should_warn:
                    _GUARDIAN_LAST_WARNING = warning
                    _GUARDIAN_LAST_WARNING_AT = now
                    speak("Screen Guardian warning. " + warning)

                if action in {"undo", "escape"}:
                    with _GUARDIAN_STATE_LOCK:
                        already_pending = (_GUARDIAN_PENDING_ACTION == action)
                        _GUARDIAN_PENDING_ACTION = action
                    if not already_pending:
                        speak(
                            "I can try " + ("undo" if action == "undo" else "pressing Escape") +
                            ". Say Jarvis guardian approve " + action +
                            " to allow it, or say Jarvis guardian deny. I will not act without approval."
                        )
        except Exception as error:
            message = str(error)
            print("[JARVIS Guardian]", message)
            if "GEMINI_API_KEY is not set" in message:
                speak("Screen Guardian needs a Gemini API key. Set GEMINI API KEY in Windows environment variables.")
                _GUARDIAN_STOP.set()
            else:
                # Do not repeatedly speak transient network/API errors.
                pass
        _GUARDIAN_STOP.wait(GUARDIAN_INTERVAL_SECONDS)
    print("[JARVIS Guardian] Monitoring stopped.")


def start_screen_guardian():
    global _GUARDIAN_THREAD
    if _GUARDIAN_THREAD is not None and _GUARDIAN_THREAD.is_alive():
        speak("Screen Guardian is already monitoring your screen.")
        return
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        speak("I cannot start screen analysis yet. Please set your Gemini API key first.")
        print("Set GEMINI_API_KEY in Windows environment variables. Get a key from Google AI Studio.")
        return
    _GUARDIAN_STOP.clear()
    _GUARDIAN_THREAD = threading.Thread(
        target=_guardian_worker, daemon=True, name="JARVIS-Screen-Guardian"
    )
    _GUARDIAN_THREAD.start()
    speak("Smart Screen Guardian is starting. I will monitor for clear risks and speak warnings.")


def stop_screen_guardian():
    _GUARDIAN_STOP.set()
    speak("Screen Guardian stop requested.")


def screen_guardian_status():
    running = _GUARDIAN_THREAD is not None and _GUARDIAN_THREAD.is_alive() and not _GUARDIAN_STOP.is_set()
    speak("Screen Guardian is currently monitoring." if running else "Screen Guardian is stopped.")


def approve_guardian_action(action):
    global _GUARDIAN_PENDING_ACTION
    with _GUARDIAN_STATE_LOCK:
        pending = _GUARDIAN_PENDING_ACTION
        if not pending:
            speak("There is no pending Guardian action to approve.")
            return
        if action != pending:
            speak("That does not match the pending action. Say guardian approve " + pending + ".")
            return
        _GUARDIAN_PENDING_ACTION = None
    try:
        if action == "undo":
            pyautogui.hotkey("ctrl", "z")
        elif action == "escape":
            pyautogui.press("esc")
        speak("Approved. I performed the requested " + action + " action.")
    except Exception as error:
        print("Guardian approved-action error:", error)
        speak("I could not complete that action.")


def deny_guardian_action():
    global _GUARDIAN_PENDING_ACTION
    with _GUARDIAN_STATE_LOCK:
        _GUARDIAN_PENDING_ACTION = None
    speak("Understood. I will not make that correction.")


def read_screen_text():
    """Optional OCR: requires pip install pytesseract and Tesseract OCR installed."""
    try:
        import pytesseract
        screenshot = pyautogui.screenshot()
        content = pytesseract.image_to_string(screenshot).strip()
        if content:
            print("SCREEN TEXT:\\n", content[:5000])
            speak("I read the visible screen. The text is printed in the JARVIS terminal.")
        else:
            speak("I could not find readable text on the screen.")
    except ImportError:
        speak("Screen text reading needs pytesseract and the Tesseract OCR application installed.")
    except Exception as error:
        print("Screen reading error:", error)
        speak("I could not read the screen.")


def start_dashboard():
    """Launch a lightweight optional Tkinter status window."""
    global _DASHBOARD_THREAD_STARTED
    if _DASHBOARD_THREAD_STARTED:
        speak("The dashboard is already running.")
        return
    _DASHBOARD_THREAD_STARTED = True
    def run_ui():
        try:
            import tkinter as tk
            root = tk.Tk()
            root.title("JARVIS Control Center")
            root.geometry("440x300")
            root.configure(bg="#101827")
            title = tk.Label(root, text="J.A.R.V.I.S.", font=("Segoe UI", 24, "bold"), fg="#64d8ff", bg="#101827")
            title.pack(pady=(20, 8))
            status = tk.Label(root, text="VOICE ASSISTANT ONLINE", font=("Segoe UI", 11), fg="#b8c7d9", bg="#101827")
            status.pack(pady=5)
            clock = tk.Label(root, font=("Consolas", 18), fg="white", bg="#101827")
            clock.pack(pady=12)
            stats = tk.Label(root, text="CPU: --   RAM: --", font=("Segoe UI", 10), fg="#64d8ff", bg="#101827")
            stats.pack(pady=8)
            def update():
                try:
                    clock.config(text=datetime.now().strftime("%A, %d %B %Y  %H:%M:%S"))
                    stats.config(text=f"CPU: {psutil.cpu_percent()}%   RAM: {psutil.virtual_memory().percent}%")
                    root.after(1000, update)
                except Exception:
                    pass
            update()
            root.mainloop()
        except Exception as error:
            print("Dashboard error:", error)
            speak("I could not start the dashboard.")
        finally:
            _DASHBOARD_THREAD_STARTED = False
    threading.Thread(target=run_ui, daemon=True, name="JARVIS-Dashboard").start()
    speak("Opening the JARVIS dashboard.")


def control_active_window(action):
    keys = {"minimize": "win", "maximize": None, "switch": "alt"}
    try:
        if action == "minimize":
            pyautogui.hotkey("win", "down")
        elif action == "maximize":
            pyautogui.hotkey("win", "up")
        elif action == "switch":
            pyautogui.hotkey("alt", "tab")
        elif action == "show desktop":
            pyautogui.hotkey("win", "d")
        speak("Done.")
    except Exception as error:
        print("Window control error:", error)
        speak("I could not control that window.")


def open_current_web_search(query):
    query = query.strip()
    if query:
        webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
        speak("Searching the web for " + query)


def lock_computer():
    speak("Locking your computer.")

    os.system(
        "rundll32.exe user32.dll,LockWorkStation"
    )


def close_current_window():
    speak("Closing current window.")
    pyautogui.hotkey("alt", "f4")


def press_key(key):
    allowed = {
        "enter", "space", "tab", "escape",
        "esc", "backspace", "delete",
        "up", "down", "left", "right",
        "home", "end", "pageup", "pagedown"
    }

    if key in allowed:
        speak("Pressing " + key)
        pyautogui.press(key)
    else:
        speak("That key is not allowed.")


# ============================================================
# TIME AND DATE
# ============================================================

def tell_time():
    current = datetime.now().strftime("%I:%M %p")
    speak("The current time is " + current)


def tell_date():
    current = datetime.now().strftime("%A, %d %B %Y")
    speak("Today is " + current)


# ============================================================
# CONVERSATION
# ============================================================

user_name = None


def conversation_response(command):
    global user_name

    text = command.lower().strip()

    if any(x in text for x in [
        "hello", "hi jarvis", "hey jarvis", "hey"
    ]):
        speak("Hello! How can I help you?")
        return True

    if "how are you" in text:
        speak("I am doing great. Ready to help.")
        return True

    if "your name" in text or "who are you" in text:
        speak("I am JARVIS, your personal computer assistant.")
        return True

    if "thank you" in text or "thanks" in text:
        speak("You are welcome.")
        return True

    if "good morning" in text:
        speak("Good morning! Have a great day.")
        return True

    if "good night" in text:
        speak("Good night. Take care.")
        return True

    if "what is my name" in text:
        if user_name:
            speak("Your name is " + user_name)
        else:
            speak("You have not told me your name.")
        return True

    if text.startswith("my name is "):
        user_name = text.replace(
            "my name is ", "", 1
        ).strip()

        speak("Nice to meet you, " + user_name)
        return True

    if "are you smart" in text:
        speak("I am improving every day.")
        return True

    return False


# ============================================================
# ENTERTAINMENT
# ============================================================

JOKES = [
    "Why did the computer go to the doctor? It had a virus.",
    "Why was the math book sad? It had too many problems.",
    "Why did the phone wear glasses? It lost its contacts.",
    "What do computers like to eat? Microchips."
]


def tell_joke():
    speak(random.choice(JOKES))


def play_random_video():
    query = random.choice([
        "funny videos",
        "amazing science videos",
        "technology videos",
        "interesting facts videos"
    ])

    youtube_search(query)


# ============================================================
# ONLINE AI COMMON-SENSE ENGINE
# ============================================================

def get_ai_client():
    """Create the online AI client only when it is first needed."""
    global _ai_client

    if not AI_ENABLED or OpenAI is None:
        return None

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    if _ai_client is None:
        try:
            _ai_client = OpenAI(
                api_key=api_key,
                timeout=AI_REQUEST_TIMEOUT,
                max_retries=0
            )
        except Exception as error:
            print("AI setup error:", error)
            return None

    return _ai_client


def online_ai_understand(command):
    """Understand English voice commands and return a safe intent.

    The model cannot directly control Windows. It may only translate the
    request into an existing JARVIS command, answer conversationally, or ask
    a clarification question. Existing Python handlers remain in control.
    """
    client = get_ai_client()
    if client is None:
        return None

    recent_context = "\n".join(
        f"User: {item['user']}\nJARVIS: {item['assistant']}"
        for item in AI_CONVERSATION_MEMORY[-4:]
    )

    available_commands = """
Existing supported command patterns include:
- open [website: YouTube, Google, Instagram, Facebook, WhatsApp, Gmail,
  ChatGPT, Spotify, Netflix, Amazon, Flipkart, Google Maps, GitHub, LinkedIn,
  Reddit, Canva, Twitter]
- open [app: Notepad, Calculator, Paint, Command Prompt, Task Manager,
  Control Panel, File Explorer, Snipping Tool]
- open [folder: Downloads, Documents, Desktop, Pictures, Music, Videos]
- search Google for <query>; search YouTube for <query>
- play <song name>; play <romantic/sad/energetic/party/relaxing/english/bhajan> music
- next song; pause music; play music; pause video; resume video
- next reel; previous reel; scroll down; scroll up
- volume up; volume down; set volume to <0-100>; mute volume; unmute volume
- new tab; close tab; close previous tab; close all tabs; next tab;
  previous tab; reopen tab; refresh page
- open Bluetooth; device manager
- take screenshot; computer status; clean my computer; lock computer
- close this window; minimize window; maximize window; switch window; show desktop
- remember that <fact>; what do you remember; remind me to <task> in <N> minutes/hours
- read my screen; open dashboard; search the web for <query>
- start screen guardian; stop screen guardian; screen guardian status; guardian approve undo/escape; guardian deny
- create/write/make a Python program or game (handled by the local coding generator)
- close this window; type <text>; press <allowed key>
- what is the time; today's date; tell me a joke; help me; exit jarvis
"""

    instructions = """You are the language-understanding brain for a Windows voice assistant named JARVIS.
Understand clear, everyday English only.
Use conversation context to resolve follow-ups such as 'make it louder', 'open it',
'or 'search that on YouTube'. Be sensible, concise, and never invent capabilities.

Return exactly ONE of these formats, with no markdown:
COMMAND: <one canonical command from the supported command patterns>
CHAT: <short friendly reply in English>
ASK: <one short clarification question in English>

Rules:
1. Translate the user's meaning, not just individual words. Correct obvious speech
   recognition mistakes when the intended meaning is clear.
2. For a computer action, output COMMAND only if the intent is clear and supported.
3. Never invent commands or claim an action has already happened.
4. If the request is ambiguous, output ASK rather than guessing.
5. Treat closing all tabs, closing a window, locking the PC, deleting/cleaning files,
   typing text, and pressing keys as actions needing clear explicit intent.
   Never infer these from vague phrases like 'clean this', 'get rid of it', or 'stop'. Ask for confirmation before destructive file actions or sending messages.
6. Do not convert ordinary questions into computer actions. Answer them with CHAT.
7. Keep CHAT and ASK short and in English.
8. The model must not execute code, use shell commands, access files, or make purchases.

Supported command patterns:
""" + available_commands

    user_input = (
        f"Recent conversation (may be empty):\n{recent_context}\n\n"
        f"Latest voice input: {command}\n"
        "Choose COMMAND, CHAT, or ASK."
    )

    try:
        response = client.responses.create(
            model=AI_MODEL,
            instructions=instructions,
            input=user_input,
            max_output_tokens=140
        )
        result = (response.output_text or "").strip()
        if not result:
            return None

        first_line = result.splitlines()[0].strip()
        if first_line.startswith(("COMMAND:", "CHAT:", "ASK:")):
            return first_line

        return None

    except Exception as error:
        print("Online AI error:", error)
        return None


def remember_ai_turn(user_text, assistant_text):
    AI_CONVERSATION_MEMORY.append({
        "user": str(user_text)[:300],
        "assistant": str(assistant_text)[:300]
    })
    del AI_CONVERSATION_MEMORY[:-8]


def is_website_creation_request(command):
    """Recognise natural requests to build a website, with or without 'code'."""
    value = _normalise_ai_text(command)
    action = re.search(r"\b(create|make|build|generate|develop|design|write)\b", value)
    website = re.search(r"\b(website|web site|webpage|web page|site)\b", value)
    return bool(action and website)


def _website_slug(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return "_".join(words[:6]) or "custom_website"


def _website_profile(request):
    """Infer a local website blueprint from the spoken request; no AI/network."""
    value = _normalise_ai_text(request)
    rules = [
        ("fashion", ("fashion", "clothing brand", "clothing store", "boutique", "apparel", "luxury fashion", "fashion label")),
        ("technology", ("technology", "tech company", "tech website", "cybersecurity", "artificial intelligence", "ai startup", "electronics", "software company")),
        ("ecommerce", ("ecommerce", "e commerce", "e-commerce", "online shop", "online store", "shopping", "shop website", "store website", "product store")),
        ("restaurant", ("restaurant", "cafe", "coffee shop", "food", "bakery", "pizza", "hotel restaurant")),
        ("school", ("school", "college", "university", "academy", "education institute")),
        ("gym", ("gym", "fitness", "workout", "yoga", "sports club")),
        ("travel", ("travel", "tourism", "tour", "holiday", "vacation", "travel agency")),
        ("realestate", ("real estate", "property", "properties", "housing", "apartments", "realtor")),
        ("healthcare", ("hospital", "clinic", "healthcare", "medical", "doctor", "dentist", "dental")),
        ("salon", ("salon", "barber", "beauty", "spa", "makeup")),
        ("blog", ("blog", "news", "magazine", "articles", "journal")),
        ("saas", ("saas", "software", "app landing", "startup", "tech product", "product landing", "subscription")),
        ("event", ("event", "conference", "concert", "festival", "wedding", "meetup")),
        ("portfolio", ("portfolio", "personal website", "developer website", "photographer", "artist")),
        ("gaming", ("gaming", "game website", "esports", "game community")),
        ("nonprofit", ("nonprofit", "non-profit", "charity", "ngo", "foundation", "donation")),
    ]
    kind = "custom"
    for candidate, terms in rules:
        if any(term in value for term in terms):
            kind = candidate
            break

    labels = {
        "fashion": ("ATELIER / STUDIO", "A considered wardrobe, expressive details, and a modern point of view."),
        "technology": ("NEXUS TECHNOLOGY", "Ideas, engineering, and intelligent tools for what comes next."),
        "ecommerce": ("NOVA MARKET", "A considered collection of everyday essentials and standout finds."),
        "restaurant": ("THE GATHERING TABLE", "Seasonal plates, warm hospitality, and good moments shared."),
        "school": ("NORTHSTAR ACADEMY", "A place to discover strengths, build confidence, and shape what comes next."),
        "gym": ("MOTION FITNESS", "Train with purpose. Build strength. Feel better every day."),
        "travel": ("OPEN ROAD TRAVEL", "Thoughtful journeys, memorable places, and experiences worth keeping."),
        "realestate": ("HOMESTEAD PROPERTY", "Find a place that feels right, from first viewing to move-in day."),
        "healthcare": ("WELLSPRING HEALTH", "Clear guidance, compassionate care, and healthier tomorrows."),
        "salon": ("STUDIO & CO.", "Personal care, considered details, and a little time just for you."),
        "blog": ("THE DAILY EDIT", "Fresh perspectives, useful stories, and ideas worth sharing."),
        "saas": ("NORTHSTAR", "A clearer way to plan, collaborate, and move work forward."),
        "event": ("GATHER / 2026", "Good people, bold ideas, and an experience made to remember."),
        "portfolio": ("YOUR NAME", "Independent creative work, thoughtful ideas, and selected projects."),
        "gaming": ("LEVEL UP", "Find your squad, follow the competition, and play beyond the ordinary."),
        "nonprofit": ("COMMON GROUND", "Small actions can create lasting change when we move together."),
        "custom": ("YOUR NEXT IDEA", "A clear, welcoming place to introduce your idea and help people take action."),
    }
    title, tagline = labels[kind]

    # Use a meaningful name supplied after words such as "for" or "called".
    name_match = re.search(r"\b(?:for|called|named)\s+([a-z0-9][a-z0-9 &'_-]{1,34})", value)
    if name_match:
        supplied = re.split(r"\b(?:with|and|that|which|including|having)\b", name_match.group(1))[0].strip(" _-")
        if supplied:
            title = supplied.upper()[:32]

    # A user-supplied subject not matched above becomes the identity of a custom site.
    if kind == "custom":
        subject = re.sub(r"\b(create|make|build|generate|develop|design|write|a|an|the|website|web|site|page|for|me|please|jarvis)\b", " ", value)
        subject = re.sub(r"\s+", " ", subject).strip(" -")
        if subject:
            title = subject[:32].upper()
            tagline = f"A dedicated digital experience for {subject[:70]}."

    return kind, title, tagline


def _website_project_files(request):
    """Build a distinct, responsive multi-section website locally from a request."""
    kind, title, tagline = _website_profile(request)
    safe_title = html.escape(title)
    safe_tagline = html.escape(tagline)

    # Every blueprint has its own information architecture and meaningful sample content.
    data = {
        "fashion": {
            "nav": [("Collections", "collections"), ("Our story", "story"), ("Visit the studio", "visit")],
            "hero_kicker": "THE NEW SEASON / COLLECTION 01", "hero_title": "Wear your story.<br><em>Define your look.</em>",
            "hero_text": "A modern fashion house exploring refined silhouettes, thoughtful fabrics, and pieces made to be worn your way.",
            "primary": "Explore collection", "primary_href": "#collections", "secondary": "Discover the label", "secondary_href": "#story",
            "section_title": "The latest edit", "section_text": "A curated selection of signature pieces and new-season essentials.",
            "cards": [("01", "The Sculpted Coat", "A clean silhouette with considered structure.", "₹8,900", "VIEW PIECE"), ("02", "Everyday Form", "Soft layers designed for effortless styling.", "₹3,200", "VIEW PIECE"), ("03", "Evening Line", "A refined statement for after-hours occasions.", "₹6,500", "VIEW PIECE")],
            "extra_title": "Less, but considered", "extra_text": "We believe personal style is built over time. Each collection focuses on shape, texture, and pieces that work together.",
            "feature_title": "The atelier approach", "features": ["Thoughtful fabric and fit choices", "Small, versatile seasonal edits", "A personal approach to styling"], "form": "newsletter"
        },
        "technology": {
            "nav": [("Platform", "platform"), ("Capabilities", "capabilities"), ("Contact", "contact")],
            "hero_kicker": "ENGINEERED FOR WHAT'S NEXT", "hero_title": "Think beyond.<br><em>Build the future.</em>",
            "hero_text": "Practical technology, intelligent systems, and secure digital experiences that help ambitious teams move forward.",
            "primary": "Explore capabilities", "primary_href": "#capabilities", "secondary": "Talk to our team", "secondary_href": "#contact",
            "section_title": "Technology with purpose", "section_text": "A clear overview of the tools, services, and engineering expertise behind the work.",
            "cards": [("01", "Intelligent Systems", "Useful AI and automation built around real workflows.", "AI / AUTOMATION", "EXPLORE"), ("02", "Digital Platforms", "Reliable software experiences designed to scale.", "ENGINEERING", "EXPLORE"), ("03", "Security First", "Modern safeguards for products, people, and data.", "CYBERSECURITY", "EXPLORE")],
            "extra_title": "Complex ideas, made useful", "extra_text": "We bring product thinking and engineering together to turn difficult challenges into clear, dependable digital experiences.",
            "feature_title": "Built around your goals", "features": ["Modern software development", "Responsible AI and automation", "Security-minded architecture"], "form": "contact"
        },
        "ecommerce": {
            "nav": [("Collection", "collection"), ("Our story", "story"), ("Shipping", "shipping")],
            "hero_kicker": "THE NEW SEASON / EDIT 01", "hero_title": "Good design.<br><em>Better everyday.</em>",
            "hero_text": "Useful pieces, thoughtful materials, and details that make daily life feel a little better.",
            "primary": "Shop the collection", "primary_href": "#collection", "secondary": "Our approach", "secondary_href": "#story",
            "section_title": "Customer favourites", "section_text": "A few well-loved pieces to get you started.",
            "cards": [("01", "Everyday Carry", "A compact essential made for daily routines.", "$38", "ADD TO BAG"), ("02", "Studio Bottle", "A durable companion for work, travel, and weekends.", "$24", "ADD TO BAG"), ("03", "Soft Form Tote", "A simple, roomy carryall with a clean silhouette.", "$32", "ADD TO BAG")],
            "extra_title": "Made to be used", "extra_text": "We focus on useful design, honest materials, and pieces that earn their place in your routine.",
            "feature_title": "Straightforward shopping", "features": ["Thoughtful product details", "Simple, secure checkout demo", "Clear delivery and return information"], "form": "newsletter"
        },
        "restaurant": {
            "nav": [("Menu", "menu"), ("Our story", "story"), ("Visit us", "visit")],
            "hero_kicker": "FRESH FROM OUR KITCHEN", "hero_title": "Come hungry.<br><em>Leave happy.</em>",
            "hero_text": "A relaxed neighbourhood table serving seasonal favourites, familiar comforts, and something new to discover.",
            "primary": "Explore the menu", "primary_href": "#menu", "secondary": "Book a table", "secondary_href": "#visit",
            "section_title": "A taste of the menu", "section_text": "A sample of the dishes we love to make.",
            "cards": [("01", "Garden Burrata", "Tomato, basil oil, toasted sourdough.", "₹420", "MENU ITEM"), ("02", "House Special Pasta", "Slow-cooked sauce, herbs, parmesan.", "₹520", "MENU ITEM"), ("03", "Warm Chocolate Cake", "Dark chocolate, vanilla cream.", "₹280", "MENU ITEM")],
            "extra_title": "Good food, no fuss", "extra_text": "Our kitchen follows the seasons and lets good ingredients do the talking. Drop in for a quick lunch or stay a little longer.",
            "feature_title": "A table for every occasion", "features": ["Freshly prepared seasonal dishes", "Comfortable dine-in atmosphere", "Takeaway enquiries welcome"], "form": "reservation"
        },
        "school": {
            "nav": [("Programs", "programs"), ("Campus life", "life"), ("Admissions", "admissions")],
            "hero_kicker": "LEARN / EXPLORE / GROW", "hero_title": "Curiosity starts<br><em>something great.</em>",
            "hero_text": "An encouraging learning community where strong foundations, creative thinking, and character grow together.",
            "primary": "Explore programs", "primary_href": "#programs", "secondary": "Admissions", "secondary_href": "#admissions",
            "section_title": "Learning pathways", "section_text": "Explore the areas where students build knowledge and confidence.",
            "cards": [("01", "Early Learning", "A joyful start built around discovery, language, and play.", "AGES 3–6", "PROGRAM"), ("02", "Middle Years", "Strong foundations in science, maths, arts, and communication.", "AGES 7–13", "PROGRAM"), ("03", "Senior Studies", "Focused pathways that prepare learners for their next step.", "AGES 14–18", "PROGRAM")],
            "extra_title": "More than a classroom", "extra_text": "Clubs, creative projects, sports, and community activities help students discover what motivates them.",
            "feature_title": "A supportive place to learn", "features": ["Experienced teaching team", "Project-based learning", "A welcoming student community"], "form": "admissions"
        },
        "gym": {
            "nav": [("Training", "training"), ("Classes", "classes"), ("Membership", "membership")],
            "hero_kicker": "YOUR GOALS / YOUR PACE", "hero_title": "Stronger every day.<br><em>One rep at a time.</em>",
            "hero_text": "A practical training space with expert support, energising classes, and room for every fitness level.",
            "primary": "See our classes", "primary_href": "#classes", "secondary": "Membership options", "secondary_href": "#membership",
            "section_title": "Find your training style", "section_text": "Build a routine that fits your goals and your life.",
            "cards": [("01", "Strength Lab", "Progressive strength sessions with coach guidance.", "45 MIN", "TRAINING"), ("02", "Conditioning", "Build stamina with varied, high-energy circuits.", "40 MIN", "CLASS"), ("03", "Mobility Flow", "Improve movement, balance, and recovery.", "35 MIN", "CLASS")],
            "extra_title": "Progress that lasts", "extra_text": "Start where you are. Our coaches help you set realistic goals and build a routine you can keep.",
            "feature_title": "Your membership includes", "features": ["Access to strength and cardio zones", "Group class timetable", "Introductory goal-setting session"], "form": "trial"
        },
        "travel": {
            "nav": [("Destinations", "destinations"), ("How we travel", "approach"), ("Plan a trip", "plan")],
            "hero_kicker": "GO SOMEWHERE THAT MOVES YOU", "hero_title": "The world is wide.<br><em>Let's explore it.</em>",
            "hero_text": "Personalised journeys shaped around local experiences, slower moments, and the places you have always wanted to see.",
            "primary": "Explore destinations", "primary_href": "#destinations", "secondary": "Plan your trip", "secondary_href": "#plan",
            "section_title": "Places to begin", "section_text": "A little inspiration for your next journey.",
            "cards": [("01", "Mountain Escapes", "Quiet trails, fresh air, and wide-open views.", "FROM 4 DAYS", "DESTINATION"), ("02", "Coastal Weekends", "Small towns, local food, and time by the water.", "FROM 3 DAYS", "DESTINATION"), ("03", "Culture Trails", "Markets, architecture, and stories behind every street.", "FROM 5 DAYS", "DESTINATION")],
            "extra_title": "Travel with more meaning", "extra_text": "We build flexible itineraries with local recommendations and enough breathing room to enjoy the journey.",
            "feature_title": "A better way to plan", "features": ["Trips shaped around your interests", "Local experiences and useful guidance", "Flexible planning support"], "form": "trip"
        },
        "realestate": {
            "nav": [("Properties", "properties"), ("Our process", "process"), ("Enquire", "enquire")],
            "hero_kicker": "YOUR NEXT CHAPTER STARTS HERE", "hero_title": "Find your place.<br><em>Make it home.</em>",
            "hero_text": "Explore considered homes and practical property guidance for your next move.",
            "primary": "View properties", "primary_href": "#properties", "secondary": "Talk to an advisor", "secondary_href": "#enquire",
            "section_title": "Featured properties", "section_text": "Example listings to demonstrate the property catalogue layout.",
            "cards": [("01", "The Garden Residence", "3 beds · 2 baths · Private garden", "₹85 Lakh", "VIEW DETAILS"), ("02", "Cityline Apartment", "2 beds · 2 baths · Near transit", "₹62 Lakh", "VIEW DETAILS"), ("03", "The Weekend Villa", "4 beds · 3 baths · Open terrace", "₹1.4 Cr", "VIEW DETAILS")],
            "extra_title": "A clearer property journey", "extra_text": "From the first shortlist to the final paperwork, get practical guidance at each step.",
            "feature_title": "How we help", "features": ["Property shortlist based on your needs", "Viewing coordination", "Guidance through the buying process"], "form": "property"
        },
        "healthcare": {
            "nav": [("Care services", "services"), ("Our approach", "approach"), ("Appointments", "appointments")],
            "hero_kicker": "CARE THAT STARTS WITH LISTENING", "hero_title": "Your health.<br><em>Our shared priority.</em>",
            "hero_text": "Clear information, respectful support, and care designed around the person—not just the appointment.",
            "primary": "Explore services", "primary_href": "#services", "secondary": "Request an appointment", "secondary_href": "#appointments",
            "section_title": "Care and services", "section_text": "An overview of common services. Contact the clinic to confirm availability.",
            "cards": [("01", "Primary Care", "Everyday health concerns and preventive guidance.", "GENERAL", "SERVICE"), ("02", "Wellness Checks", "Routine check-ups and practical health planning.", "PREVENTIVE", "SERVICE"), ("03", "Specialist Support", "Coordinated referrals and follow-up information.", "CONSULTATION", "SERVICE")],
            "extra_title": "People first, always", "extra_text": "We aim to make each step easier to understand, with time for questions and clear next steps.",
            "feature_title": "What to expect", "features": ["A respectful conversation about your needs", "Clear explanations and next steps", "Appointment requests reviewed by staff"], "form": "appointment"
        },
        "salon": {
            "nav": [("Services", "services"), ("The studio", "studio"), ("Bookings", "bookings")],
            "hero_kicker": "A MOMENT FOR YOURSELF", "hero_title": "Feel like you.<br><em>Only refreshed.</em>",
            "hero_text": "Thoughtful treatments, skilled hands, and a calm space to reset and feel your best.",
            "primary": "Explore services", "primary_href": "#services", "secondary": "Request a booking", "secondary_href": "#bookings",
            "section_title": "Studio favourites", "section_text": "A selection of services to help you plan your visit.",
            "cards": [("01", "Signature Cut", "A consultation-led cut and finish.", "FROM ₹700", "SERVICE"), ("02", "Refresh Colour", "A tailored colour refresh and care finish.", "FROM ₹1,800", "SERVICE"), ("03", "Relax & Restore", "A calming treatment with time to unwind.", "FROM ₹900", "SERVICE")],
            "extra_title": "Your time, your style", "extra_text": "Tell us what you have in mind. We will help you choose a service that suits your style and schedule.",
            "feature_title": "The studio experience", "features": ["Personal consultation", "Thoughtful product selection", "Relaxed, welcoming space"], "form": "booking"
        },
        "blog": {
            "nav": [("Latest stories", "stories"), ("Topics", "topics"), ("About", "about")],
            "hero_kicker": "IDEAS FOR THE CURIOUS", "hero_title": "Stories that stay<br><em>with you.</em>",
            "hero_text": "Useful perspectives, thoughtful interviews, and fresh ideas across culture, work, and everyday life.",
            "primary": "Read latest stories", "primary_href": "#stories", "secondary": "Explore topics", "secondary_href": "#topics",
            "section_title": "Editor's picks", "section_text": "Sample editorial cards ready for your own articles and images.",
            "cards": [("01", "The Art of Starting Small", "Why steady progress often beats the perfect plan.", "5 MIN READ", "FEATURE"), ("02", "A More Thoughtful Routine", "Simple ways to make space for what matters.", "4 MIN READ", "LIFESTYLE"), ("03", "What We Are Reading", "Books and ideas our editors keep returning to.", "7 MIN READ", "CULTURE")],
            "extra_title": "A publication with a point of view", "extra_text": "Use this space to explain your editorial mission, introduce contributors, and invite readers into the conversation.",
            "feature_title": "Explore the journal", "features": ["Ideas and opinion", "Culture and interviews", "Practical guides and resources"], "form": "newsletter"
        },
        "saas": {
            "nav": [("Product", "product"), ("How it works", "how"), ("Pricing", "pricing")],
            "hero_kicker": "LESS BUSYWORK / MORE MOMENTUM", "hero_title": "Make good work<br><em>flow better.</em>",
            "hero_text": "Bring plans, people, and progress into one clear workspace built to help teams do their best work.",
            "primary": "Explore the product", "primary_href": "#product", "secondary": "See plans", "secondary_href": "#pricing",
            "section_title": "Everything in one flow", "section_text": "A product story built around the outcomes your team cares about.",
            "cards": [("01", "Plan together", "Turn priorities into clear, manageable work.", "WORKSPACE", "FEATURE"), ("02", "See progress", "Know what is moving and where help is needed.", "INSIGHTS", "FEATURE"), ("03", "Stay aligned", "Keep decisions and updates in one shared place.", "TEAMWORK", "FEATURE")],
            "extra_title": "Designed for real teams", "extra_text": "Start with the essentials, invite your team, and build a workflow that fits the way you work.",
            "feature_title": "Simple plans that scale", "features": ["Starter — for trying the workflow", "Team — for growing collaboration", "Business — for advanced controls"], "form": "newsletter"
        },
        "event": {
            "nav": [("Experience", "experience"), ("Schedule", "schedule"), ("Tickets", "tickets")],
            "hero_kicker": "SAVE THE DATE / YOUR CITY", "hero_title": "One gathering.<br><em>Many new ideas.</em>",
            "hero_text": "A day of conversations, live experiences, and people who are excited to make things happen.",
            "primary": "See the schedule", "primary_href": "#schedule", "secondary": "Get event updates", "secondary_href": "#tickets",
            "section_title": "What is happening", "section_text": "A sample programme you can replace with your confirmed sessions.",
            "cards": [("09:30", "Doors Open", "Welcome, registration, and morning coffee.", "ARRIVAL", "SCHEDULE"), ("11:00", "Main Stage", "Ideas, stories, and conversations with guests.", "TALK", "SCHEDULE"), ("14:00", "Community Sessions", "Meet people, share work, and make connections.", "NETWORKING", "SCHEDULE")],
            "extra_title": "Made for shared moments", "extra_text": "Bring your curiosity, meet new collaborators, and leave with ideas you can put into action.",
            "feature_title": "Your event essentials", "features": ["A clear session schedule", "Community and networking time", "Ticket enquiry form"], "form": "tickets"
        },
        "portfolio": {
            "nav": [("About", "about"), ("Selected work", "work"), ("Contact", "contact")],
            "hero_kicker": "INDEPENDENT CREATIVE / AVAILABLE FOR SELECT PROJECTS", "hero_title": "Ideas made clear.<br><em>Work made meaningful.</em>",
            "hero_text": "A selection of projects, experiments, and collaborations shaped by curiosity and care.",
            "primary": "Explore selected work", "primary_href": "#work", "secondary": "Start a conversation", "secondary_href": "#contact",
            "section_title": "Selected projects", "section_text": "Replace these sample projects with your own case studies and outcomes.",
            "cards": [("01", "Identity & Direction", "A clear visual system for a growing independent brand.", "BRANDING", "CASE STUDY"), ("02", "Digital Experience", "A simple, accessible experience built around real user needs.", "WEB DESIGN", "CASE STUDY"), ("03", "Campaign & Story", "A visual story designed to connect with its audience.", "CREATIVE", "CASE STUDY")],
            "extra_title": "A little about my approach", "extra_text": "I enjoy turning complex ideas into thoughtful, useful work. Good collaboration, clear thinking, and attention to detail guide every project.",
            "feature_title": "What I can help with", "features": ["Creative direction and identity", "Web design and development", "Content and digital experiences"], "form": "contact"
        },
        "gaming": {
            "nav": [("Discover", "discover"), ("Community", "community"), ("Tournaments", "tournaments")],
            "hero_kicker": "PLAY TOGETHER / LEVEL UP", "hero_title": "Find your next<br><em>GG moment.</em>",
            "hero_text": "Discover games, meet your people, and follow the community events bringing players together.",
            "primary": "Discover games", "primary_href": "#discover", "secondary": "Join the community", "secondary_href": "#community",
            "section_title": "Featured worlds", "section_text": "A sample game discovery grid for your community or gaming brand.",
            "cards": [("01", "Neon Circuit", "Fast rounds, close teamwork, and high-energy competition.", "ACTION", "FEATURED GAME"), ("02", "Mythic Realms", "Explore strange lands and build your own adventure.", "ADVENTURE", "FEATURED GAME"), ("03", "Tactical Frontline", "Coordinate your squad and master every objective.", "STRATEGY", "FEATURED GAME")],
            "extra_title": "Better together", "extra_text": "Find teammates, share highlights, and keep up with the tournaments and creators you follow.",
            "feature_title": "Inside the community", "features": ["Game discovery and guides", "Community updates", "Tournament announcements"], "form": "newsletter"
        },
        "nonprofit": {
            "nav": [("Our mission", "mission"), ("Our work", "work"), ("Get involved", "involved")],
            "hero_kicker": "PEOPLE POWER / POSITIVE CHANGE", "hero_title": "A better future<br><em>starts together.</em>",
            "hero_text": "We connect people, practical support, and local action to help create stronger communities.",
            "primary": "See our work", "primary_href": "#work", "secondary": "Get involved", "secondary_href": "#involved",
            "section_title": "Where support makes a difference", "section_text": "Example programmes that can be replaced with your organisation's real work.",
            "cards": [("01", "Learning Access", "Helping young people find resources and learning support.", "EDUCATION", "PROGRAMME"), ("02", "Community Care", "Connecting neighbours with practical local support.", "WELLBEING", "PROGRAMME"), ("03", "Greener Places", "Bringing volunteers together for healthier shared spaces.", "ENVIRONMENT", "PROGRAMME")],
            "extra_title": "Every contribution counts", "extra_text": "Time, skills, resources, and local knowledge all help turn shared values into practical action.",
            "feature_title": "Ways to take part", "features": ["Volunteer your time", "Partner with a local project", "Share resources and awareness"], "form": "volunteer"
        },
        "custom": {
            "nav": [("Overview", "overview"), ("What we offer", "offer"), ("Contact", "contact")],
            "hero_kicker": "A NEW IDEA / BUILT AROUND YOU", "hero_title": "A fresh idea.<br><em>A clear next step.</em>",
            "hero_text": tagline,
            "primary": "Explore the idea", "primary_href": "#offer", "secondary": "Get in touch", "secondary_href": "#contact",
            "section_title": "What makes it useful", "section_text": "A flexible starting point with sections you can rename and expand for your exact project.",
            "cards": [("01", "Discover", "Introduce the main idea and what visitors can do here.", "OVERVIEW", "SECTION"), ("02", "Explore", "Explain the key information, services, or resources.", "DETAILS", "SECTION"), ("03", "Connect", "Give visitors a clear next step or way to contact you.", "CONTACT", "SECTION")],
            "extra_title": "Built around your concept", "extra_text": f"This starter site was generated locally from your request: {tagline} Update the sample content to match your exact project.",
            "feature_title": "A clear visitor journey", "features": ["Understand the idea quickly", "Find the most useful information", "Take the next step"], "form": "contact"
        },
    }
    d = data[kind]
    nav_html = "".join(f'<a href="#{html.escape(anchor)}">{html.escape(label)}</a>' for label, anchor in d["nav"])
    cards_html = "".join(
        '<article class="info-card"><div class="card-top"><span>' + html.escape(a) + '</span><span class="card-mark">✳</span></div>'
        '<h3>' + html.escape(b) + '</h3><p>' + html.escape(c) + '</p><div class="card-bottom"><strong>' + html.escape(price) + '</strong><button class="card-action" type="button" data-action="' + html.escape(action.lower().replace(" ", "-")) + '">' + html.escape(action) + '</button></div></article>'
        for a, b, c, price, action in d["cards"]
    )
    features_html = "".join(f'<li><span>↗</span>{html.escape(item)}</li>' for item in d["features"])

    form_labels = {
        "reservation": ("Request a table", "Name", "Email", "Preferred date", "Send reservation request"),
        "admissions": ("Ask about admissions", "Parent or student name", "Email", "Area of interest", "Send enquiry"),
        "trial": ("Book an introductory visit", "Your name", "Email", "Preferred day", "Request a visit"),
        "trip": ("Start planning your trip", "Your name", "Email", "Destination or travel dates", "Send trip enquiry"),
        "property": ("Tell us what you are looking for", "Your name", "Email", "Preferred location or budget", "Send property enquiry"),
        "appointment": ("Request an appointment", "Your name", "Email", "Preferred date or service", "Send appointment request"),
        "booking": ("Request a booking", "Your name", "Email", "Preferred service or date", "Send booking request"),
        "tickets": ("Get event information", "Your name", "Email", "Ticket type or question", "Send ticket enquiry"),
        "volunteer": ("Get involved", "Your name", "Email", "How would you like to help?", "Send volunteer enquiry"),
        "newsletter": ("Stay in the loop", "Your name", "Email", "What would you like updates about?", "Sign me up"),
        "contact": ("Let's start a conversation", "Your name", "Email", "Tell us a little about your idea", "Send message"),
    }
    form_title, name_label, email_label, detail_label, submit_label = form_labels[d["form"]]
    extra_field = '<input name="detail" placeholder="' + html.escape(detail_label) + '" required>'
    form_html = f'''<section class="contact-section" id="{html.escape(d['nav'][2][1])}">
      <div class="contact-copy"><p class="eyebrow">LET'S CONNECT</p><h2>{html.escape(form_title)}</h2><p>Send a demo enquiry using this form. It will show a confirmation in this browser; connect a backend to receive real submissions.</p><div class="contact-note"><span>✳</span><div><b>Made for your next step</b><small>Clear information. A simple way to get in touch.</small></div></div></div>
      <form class="enquiry-form" id="enquiry-form"><label>{html.escape(name_label)}<input name="name" autocomplete="name" required></label><label>{html.escape(email_label)}<input name="email" type="email" autocomplete="email" required></label><label>{html.escape(detail_label)}{extra_field}</label><button class="button button-dark" type="submit">{html.escape(submit_label)} ↗</button><p class="form-message" role="status" aria-live="polite"></p></form>
    </section>'''

    # Give each type a visual identity, not just a changed accent colour.
    theme = {
        "fashion": "fashion", "technology": "technology",
        "ecommerce": "market", "restaurant": "warm", "school": "campus", "gym": "motion", "travel": "journey",
        "realestate": "homes", "healthcare": "care", "salon": "studio", "blog": "editorial", "saas": "product",
        "event": "festival", "portfolio": "folio", "gaming": "arcade", "nonprofit": "community", "custom": "concept"
    }[kind]
    hero_visual = {
        "fashion": '<div class="visual-stack photo-caption"><span>ATELIER / COLLECTION 01</span></div>',
        "technology": '<div class="visual-stack photo-caption"><span>INTELLIGENCE / ENGINEERING / SECURITY</span></div>',
        "ecommerce": '<div class="visual-stack"><div class="visual-product product-a">01 <b>OBJECTS<br>FOR LIVING</b></div><div class="visual-product product-b">02 <b>DAILY<br>ESSENTIALS</b></div><div class="visual-stamp">GOOD<br>THINGS<br>ONLY</div></div>',
        "restaurant": '<div class="visual-stack food-stack"><div class="food-plate">✳</div><div class="food-label">FRESH<br>SEASONAL<br>LOCAL</div><div class="food-orbit"></div></div>',
        "school": '<div class="visual-stack campus-stack"><div class="campus-card">LEARN<br><b>WITHOUT<br>LIMITS</b></div><div class="campus-shape">✳</div><div class="campus-note">DISCOVER<br>YOUR NEXT</div></div>',
        "gym": '<div class="visual-stack motion-stack"><div class="motion-ring"></div><div class="motion-word">MOVE<br>BETTER.</div><div class="motion-chip">STRENGTH / ENERGY</div></div>',
        "travel": '<div class="visual-stack travel-stack"><div class="travel-sun"></div><div class="travel-mountain"></div><div class="travel-caption">GO BEYOND<br>THE USUAL</div></div>',
        "realestate": '<div class="visual-stack home-stack"><div class="home-frame"><div class="home-roof"></div><div class="home-body">HOME<br><span>STARTS HERE</span></div></div><div class="home-tag">FIND YOUR SPACE</div></div>',
        "healthcare": '<div class="visual-stack care-stack"><div class="care-cross">+</div><div class="care-circle"></div><div class="care-label">CARE<br>WITH CLARITY</div></div>',
        "salon": '<div class="visual-stack studio-stack"><div class="studio-arch"></div><div class="studio-letter">S<span>&</span></div><div class="studio-caption">A LITTLE<br>TIME FOR YOU</div></div>',
        "blog": '<div class="visual-stack editorial-stack"><div class="editorial-paper">THE<br><b>IDEA</b><br>ISSUE <span>№ 01</span></div><div class="editorial-orb"></div></div>',
        "saas": '<div class="visual-stack product-stack"><div class="product-window"><div class="window-dots">● ● ●</div><div class="window-line wide"></div><div class="window-line"></div><div class="window-grid"><i></i><i></i><i></i></div></div><div class="product-bubble">FLOW<br>STATE ↗</div></div>',
        "event": '<div class="visual-stack event-stack"><div class="event-disc">G<br><span>2026</span></div><div class="event-ribbon">IDEAS IN MOTION</div></div>',
        "portfolio": '<div class="visual-stack folio-stack"><div class="folio-shape">MAKE<br><em>MATTER.</em></div><div class="folio-index">SELECTED WORK / 01—03</div></div>',
        "gaming": '<div class="visual-stack arcade-stack"><div class="arcade-screen">LEVEL<br><b>UP!</b><span>PLAYER 01 READY</span></div><div class="arcade-pixel">✦</div></div>',
        "nonprofit": '<div class="visual-stack community-stack"><div class="community-sun">✳</div><div class="community-word">BETTER<br>TOGETHER</div><div class="community-orbit"></div></div>',
        "custom": '<div class="visual-stack concept-stack"><div class="concept-orbit"></div><div class="concept-core">IDEA<br><span>→</span></div><div class="concept-label">MAKE IT REAL</div></div>'
    }[kind]

    # Build genuinely different page structures for the six requested design families.
    # These are separate information architectures, not one portfolio template with new colours.
    common_header = f'''<header class="site-header"><a class="brand" href="#top">{safe_title}<span>✳</span></a><button class="menu-toggle" aria-label="Open navigation" aria-expanded="false">☰</button><nav class="nav">{nav_html}<a class="nav-pill" href="#{html.escape(d['nav'][2][1])}">Let's talk ↗</a></nav></header>'''
    hero_copy = f'''<p class="eyebrow">{html.escape(d['hero_kicker'])}</p><h1>{d['hero_title']}</h1><p class="hero-text">{html.escape(d['hero_text'])}</p><div class="hero-actions"><a class="button button-dark" href="{html.escape(d['primary_href'])}">{html.escape(d['primary'])} ↗</a><a class="button button-light" href="{html.escape(d['secondary_href'])}">{html.escape(d['secondary'])}</a></div>'''
    if kind == "fashion":
        layout_html = f'''<main id="top" class="layout-fashion"><section class="fashion-hero"><div class="fashion-copy">{hero_copy}<span class="fashion-season">SPRING / SUMMER — EDITION 01</span></div><div class="fashion-image"><span>FORM / FABRIC / FEELING</span></div></section><section class="fashion-intro" id="collections"><p>THE COLLECTION</p><h2>{html.escape(d['section_title'])}</h2><p>{html.escape(d['section_text'])}</p></section><section class="fashion-products"><div class="card-grid">{cards_html}</div></section><section class="fashion-story" id="story"><div><p class="eyebrow">OUR POINT OF VIEW</p><h2>{html.escape(d['extra_title'])}</h2></div><p>{html.escape(d['extra_text'])}</p></section>{form_html}</main>'''
    elif kind == "technology":
        layout_html = f'''<main id="top" class="layout-tech"><section class="tech-hero"><div class="tech-copy">{hero_copy}<div class="tech-proof"><span>01 / INTELLIGENCE</span><span>02 / ENGINEERING</span><span>03 / SECURITY</span></div></div><div class="tech-console"><div class="console-bar"><i></i><i></i><i></i><span>LIVE SYSTEM OVERVIEW</span></div><div class="console-main"><small>PLATFORM STATUS</small><b>All systems<br><em>operational.</em></b><div class="console-chart"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div><div class="console-stats"><span>99.9%<small>UPTIME</small></span><span>24/7<small>MONITORING</small></span></div></div></div></section><section class="tech-metrics"><div><b>01</b><span>Discover</span></div><div><b>02</b><span>Build</span></div><div><b>03</b><span>Scale</span></div></section><section class="tech-capabilities" id="capabilities"><p class="eyebrow">WHAT WE DO</p><h2>{html.escape(d['section_title'])}</h2><p>{html.escape(d['section_text'])}</p><div class="card-grid">{cards_html}</div></section><section class="tech-story" id="platform"><h2>{html.escape(d['extra_title'])}</h2><p>{html.escape(d['extra_text'])}</p><ul class="feature-list">{features_html}</ul></section>{form_html}</main>'''
    elif kind == "restaurant":
        layout_html = f'''<main id="top" class="layout-restaurant"><section class="food-hero"><div class="food-copy">{hero_copy}<span class="food-hours">TUES—SUN · 12:00—23:00</span></div><div class="food-photo"><span>MADE FRESH / SERVED WITH CARE</span></div></section><section class="menu-intro" id="menu"><p class="eyebrow">FROM OUR KITCHEN</p><h2>{html.escape(d['section_title'])}</h2><p>{html.escape(d['section_text'])}</p></section><section class="menu-board"><div class="menu-heading"><span>THE MENU</span><span>SEASONAL · LOCAL · MADE HERE</span></div><div class="menu-list">{''.join(f'<article><span>{html.escape(a)}</span><div><h3>{html.escape(b)}</h3><p>{html.escape(c)}</p></div><strong>{html.escape(price)}</strong></article>' for a,b,c,price,action in d['cards'])}</div></section><section class="restaurant-story" id="story"><h2>{html.escape(d['extra_title'])}</h2><p>{html.escape(d['extra_text'])}</p></section>{form_html}</main>'''
    elif kind == "realestate":
        layout_html = f'''<main id="top" class="layout-property"><section class="property-hero"><div class="property-copy">{hero_copy}</div><div class="property-image"><span>FIND A PLACE TO CALL HOME</span></div><form class="property-search" action="#properties"><label>Location<input placeholder="City, neighbourhood or postcode"></label><label>Property type<select><option>Any property</option><option>Apartment</option><option>House</option><option>Villa</option></select></label><label>Budget<select><option>Any budget</option><option>Under ₹50 lakh</option><option>₹50 lakh–₹1 crore</option><option>₹1 crore+</option></select></label><button class="button button-dark" type="button">Search homes ↗</button></form></section><section class="property-listings" id="properties"><p class="eyebrow">CURATED FOR YOU</p><h2>{html.escape(d['section_title'])}</h2><p>{html.escape(d['section_text'])}</p><div class="card-grid">{cards_html}</div></section><section class="property-process" id="process"><h2>{html.escape(d['extra_title'])}</h2><p>{html.escape(d['extra_text'])}</p><ul class="feature-list">{features_html}</ul></section>{form_html}</main>'''
    elif kind == "healthcare":
        layout_html = f'''<main id="top" class="layout-health"><section class="health-hero"><div class="health-copy">{hero_copy}<div class="health-trust"><span>✓ PATIENT-FOCUSED CARE</span><span>✓ CLEAR NEXT STEPS</span></div></div><div class="health-image"><div class="health-mark">+</div><span>HERE WHEN YOU NEED US</span></div></section><section class="health-services" id="services"><div class="health-heading"><p class="eyebrow">CARE THAT FITS YOUR NEEDS</p><h2>{html.escape(d['section_title'])}</h2><p>{html.escape(d['section_text'])}</p></div><div class="health-service-grid">{''.join(f'<article><span>0{i+1}</span><h3>{html.escape(b)}</h3><p>{html.escape(c)}</p><a href="#{html.escape(d["nav"][2][1])}">Learn more ↗</a></article>' for i,(a,b,c,price,action) in enumerate(d['cards']))}</div></section><section class="health-steps" id="approach"><h2>{html.escape(d['extra_title'])}</h2><p>{html.escape(d['extra_text'])}</p><ul class="feature-list">{features_html}</ul></section>{form_html}</main>'''
    elif kind == "portfolio":
        layout_html = f'''<main id="top" class="layout-portfolio"><section class="folio-hero"><div class="folio-copy">{hero_copy}<span class="folio-availability">✳ INDEPENDENT CREATIVE / AVAILABLE FOR SELECT PROJECTS</span></div><div class="folio-art"><b>MAKE<br><em>MATTER.</em></b><small>SELECTED WORK / 01—03</small></div></section><section class="folio-work" id="work"><div class="folio-section-head"><p class="eyebrow">SELECTED WORK</p><h2>{html.escape(d['section_title'])}</h2><p>{html.escape(d['section_text'])}</p></div><div class="folio-grid">{''.join(f'<article class="folio-project project-{i+1}"><div class="folio-project-image"><span>0{i+1}</span></div><div><small>{html.escape(price)}</small><h3>{html.escape(b)}</h3><p>{html.escape(c)}</p></div></article>' for i,(a,b,c,price,action) in enumerate(d['cards']))}</div></section><section class="folio-note" id="story"><h2>{html.escape(d['extra_title'])}</h2><p>{html.escape(d['extra_text'])}</p></section>{form_html}</main>'''
    else:
        layout_html = f'''<main id="top"><section class="hero"><div class="hero-copy">{hero_copy}<p class="hero-footnote">A locally generated website · Edit every file in this folder</p></div><div class="hero-art">{hero_visual}</div><div class="hero-index"><span>01</span><span>SCROLL TO EXPLORE ↓</span></div></section><section class="intro-section" id="{html.escape(d['nav'][0][1])}"><div><p class="eyebrow">A GOOD PLACE TO BEGIN</p><h2>{html.escape(d['section_title'])}</h2></div><p>{html.escape(d['section_text'])}</p></section><section class="cards-section"><div class="card-grid">{cards_html}</div></section><section class="story-section" id="{html.escape(d['nav'][1][1])}"><div class="story-number">02 / THE APPROACH</div><div class="story-content"><p class="eyebrow">THOUGHTFUL BY DESIGN</p><h2>{html.escape(d['extra_title'])}</h2><p>{html.escape(d['extra_text'])}</p><ul class="feature-list">{features_html}</ul></div><div class="story-aside"><span>✳</span><b>GOOD IDEAS<br>GROW HERE.</b><small>{safe_title}</small></div></section>{form_html}</main>'''
    page = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="description" content="{safe_tagline}"><meta name="theme-color" content="#17231f"><title>{safe_title} — {html.escape(d['hero_kicker'])}</title><link rel="stylesheet" href="styles.css"></head>
<body class="theme-{theme}" data-category="{kind}">{common_header}{layout_html}<footer class="site-footer"><a class="brand" href="#top">{safe_title}<span>✳</span></a><p>© <span id="year"></span> {safe_title}. Built locally with JARVIS.</p><a href="#top">Back to top ↑</a></footer><script src="script.js"></script></body></html>'''


    css = r'''@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Inter:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--ink:#17231f;--paper:#f2f0e9;--muted:#747b70;--accent:#d5ef77;--line:#d9d9ce;--display:'Arial',sans-serif;--body:'Arial',sans-serif}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--body);line-height:1.55}a{color:inherit;text-decoration:none}button,input{font:inherit}.site-header{height:84px;max-width:1440px;margin:auto;padding:0 6vw;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line)}.brand{font:800 1.08rem var(--display);letter-spacing:-.04em}.brand span{color:#7a8d39;margin-left:8px}.nav{display:flex;align-items:center;gap:34px;font-size:.88rem}.nav a:not(.nav-pill){color:#62695f}.nav a:hover{color:#17231f}.nav-pill{border:1px solid var(--ink);padding:10px 17px;border-radius:30px}.menu-toggle{display:none;border:0;background:none;font-size:1.5rem}.hero{max-width:1440px;min-height:650px;margin:auto;padding:90px 9vw 70px;display:grid;grid-template-columns:1fr 1fr;gap:6vw;align-items:center;position:relative}.eyebrow{font-size:.7rem;letter-spacing:.15em;font-weight:700;color:#777f5c}.eyebrow-mark{margin-right:10px;color:#87994b}.hero h1{font:800 clamp(3.3rem,6vw,6.4rem)/.99 var(--display);letter-spacing:-.075em;margin:25px 0}.hero h1 em,.story-content h2 em{font-style:normal;color:#788b43}.hero-text{max-width:470px;color:#697167;font-size:1.05rem}.hero-actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:30px}.button{display:inline-flex;align-items:center;justify-content:center;padding:14px 20px;border-radius:30px;font-weight:700;font-size:.86rem}.button-dark{background:var(--ink);color:white;border:0;cursor:pointer}.button-dark:hover{background:#35443c}.button-light{border:1px solid #aeb2a5}.hero-footnote{font-size:.72rem;color:#92978b;margin-top:25px}.hero-art{height:430px;position:relative;display:grid;place-items:center;overflow:hidden;background:#e5e5d8;border-radius:48% 48% 18px 18px}.visual-stack{width:100%;height:100%;position:relative;display:grid;place-items:center}.hero-index{position:absolute;bottom:27px;left:9vw;right:9vw;display:flex;justify-content:space-between;font-size:.65rem;letter-spacing:.15em;color:#8b9084}.intro-section{max-width:1180px;margin:0 auto;padding:115px 30px 55px;display:flex;justify-content:space-between;align-items:end;gap:60px}.intro-section h2,.story-content h2,.contact-copy h2{font:800 clamp(2.5rem,4vw,4.4rem)/1.04 var(--display);letter-spacing:-.065em;margin:18px 0 0;max-width:650px}.intro-section>p{max-width:380px;color:#747b70}.cards-section{max-width:1180px;margin:auto;padding:20px 30px 115px}.card-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.info-card{background:#e8e7dd;padding:25px;min-height:300px;display:flex;flex-direction:column;transition:transform .2s}.info-card:hover{transform:translateY(-5px)}.card-top,.card-bottom{display:flex;justify-content:space-between;align-items:center}.card-top{font-size:.7rem;color:#858b7d;letter-spacing:.1em}.card-mark{font-size:1.4rem;color:#899b4c}.info-card h3{font:700 1.55rem var(--display);letter-spacing:-.04em;margin:55px 0 8px}.info-card p{color:#72796e;font-size:.9rem;max-width:300px}.card-bottom{margin-top:auto;padding-top:25px;border-top:1px solid #d1d2c6}.card-bottom strong{font-size:.85rem}.card-action{border:0;background:none;color:#6f8140;font-size:.67rem;font-weight:800;letter-spacing:.08em;cursor:pointer}.story-section{background:#1d2b25;color:#f2f0e9;padding:100px max(8vw,30px);display:grid;grid-template-columns:.7fr 1.4fr .7fr;gap:50px;align-items:center}.story-number{font-size:.68rem;letter-spacing:.14em;color:#a4b18b;align-self:start}.story-content .eyebrow{color:#c2d48c}.story-content h2{font-size:clamp(2.5rem,4vw,4rem)}.story-content>p:not(.eyebrow){color:#b8c0b5;max-width:590px}.feature-list{list-style:none;padding:12px 0 0;margin:0}.feature-list li{padding:11px 0;border-bottom:1px solid #ffffff24;color:#d9dfd5;font-size:.9rem}.feature-list li span{color:var(--accent);margin-right:14px}.story-aside{height:230px;border:1px solid #ffffff36;border-radius:48% 48% 10px 10px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;color:var(--accent);text-align:center}.story-aside>span{font-size:2.5rem}.story-aside b{font:800 1rem var(--display);letter-spacing:.06em}.story-aside small{color:#b8c0b5;font-size:.65rem;letter-spacing:.1em}.contact-section{max-width:1180px;margin:auto;padding:115px 30px;display:grid;grid-template-columns:1fr 1fr;gap:9vw}.contact-copy>p:not(.eyebrow){max-width:450px;color:#747b70}.contact-note{display:flex;gap:15px;align-items:center;margin-top:35px}.contact-note>span{font-size:2rem;color:#819248}.contact-note b,.contact-note small{display:block}.contact-note small{color:#81877b;margin-top:4px}.enquiry-form{background:#e8e7dd;padding:30px;display:flex;flex-direction:column;gap:16px}.enquiry-form label{font-size:.75rem;font-weight:700;color:#5f685d}.enquiry-form input{display:block;width:100%;margin-top:7px;padding:13px 12px;background:#f7f6f0;border:1px solid #d5d6ca;border-radius:3px;outline:none}.enquiry-form input:focus{border-color:#7d9145}.enquiry-form button{align-self:flex-start}.form-message{min-height:20px;font-size:.82rem;color:#52672c}.site-footer{border-top:1px solid var(--line);max-width:1440px;margin:auto;padding:28px 6vw;display:flex;align-items:center;justify-content:space-between;gap:20px;color:#747b70;font-size:.76rem}.site-footer p{margin:0}.site-footer>a:last-child{color:var(--ink)}
/* Independent visual directions for each website category. */
.theme-market{--accent:#f2b36f}.theme-market .hero-art{background:#e6d8c5;border-radius:12px}.theme-market .visual-product{position:absolute;width:42%;height:65%;background:#d4a77d;box-shadow:18px 18px 0 #b77d57;padding:18px;display:flex;flex-direction:column;justify-content:space-between;font-size:.65rem}.theme-market .product-a{transform:rotate(-10deg) translate(-28px,0)}.theme-market .product-b{background:#e8cbb0;transform:rotate(9deg) translate(38px,20px)}.theme-market .visual-stamp{position:absolute;right:8%;top:10%;border:1px solid var(--ink);border-radius:50%;width:95px;height:95px;display:grid;place-items:center;text-align:center;font-size:.7rem;font-weight:800;transform:rotate(12deg)}
.theme-warm{--accent:#e9a16c;--paper:#f4eee5}.theme-warm .hero-art{background:#dfb99d;border-radius:48% 48% 8px 8px}.food-plate{width:250px;height:250px;border-radius:50%;background:radial-gradient(circle,#e8d6ad 0 35%,#f8f1df 36% 48%,#a65f3d 49% 52%,#f2e8d5 53%);display:grid;place-items:center;font-size:4rem;color:#71804a;box-shadow:0 25px 45px #70432c44}.food-label{position:absolute;right:8%;top:20%;font-size:.72rem;letter-spacing:.14em;line-height:1.6}.food-orbit{position:absolute;width:330px;height:330px;border:1px solid #8c573e;border-radius:50%}
.theme-campus{--accent:#8bb8e8;--paper:#eef2f4}.theme-campus .hero-art{background:#c9dce8;border-radius:10px 100px 10px 10px}.campus-card{background:#f5f4ed;padding:45px 35px;width:58%;font-size:.8rem;line-height:1.7;box-shadow:12px 12px 0 #6e95b0}.campus-card b{font:800 2rem var(--display)}.campus-shape{position:absolute;right:13%;top:12%;font-size:5rem;color:#507b9a}.campus-note{position:absolute;bottom:12%;right:10%;font-size:.65rem;letter-spacing:.14em}
.theme-motion{--accent:#e4f36f;--paper:#e8e9e2}.theme-motion .hero-art{background:#222e29;border-radius:50% 50% 8px 8px}.motion-ring{width:270px;height:270px;border:35px solid #d6e96a;border-radius:50%;box-shadow:0 0 0 22px #ffffff14}.motion-word{position:absolute;color:white;font:800 2.8rem/.95 var(--display);text-align:center;transform:rotate(-12deg)}.motion-chip{position:absolute;bottom:12%;font-size:.65rem;letter-spacing:.18em;color:#d6e96a}
.theme-journey{--accent:#79b8be;--paper:#edf1e9}.theme-journey .hero-art{background:#c4d9d1;border-radius:48% 48% 8px 8px}.travel-sun{position:absolute;top:13%;right:20%;width:105px;height:105px;background:#e7a76d;border-radius:50%}.travel-mountain{position:absolute;bottom:0;width:100%;height:65%;background:#628e87;clip-path:polygon(0 100%,25% 18%,43% 66%,66% 0,100% 100%)}.travel-caption{position:absolute;left:10%;top:22%;font:800 1.1rem var(--display);color:#25443e;letter-spacing:.12em}
.theme-homes{--accent:#c7a16f;--paper:#f1eee8}.theme-homes .hero-art{background:#d9d2c4;border-radius:8px}.home-frame{width:62%;height:68%;background:#f4f0e7;position:relative;display:grid;place-items:center;box-shadow:20px 20px 0 #b3a58d}.home-roof{position:absolute;top:-28px;width:75%;height:70px;background:#8e7964;clip-path:polygon(50% 0,100% 100%,0 100%)}.home-body{font:800 2rem var(--display);text-align:center}.home-body span{font-size:.65rem;letter-spacing:.2em}.home-tag{position:absolute;bottom:8%;right:8%;font-size:.65rem;letter-spacing:.16em}
.theme-care{--accent:#81b9b1;--paper:#edf3f0}.theme-care .hero-art{background:#cce2dc;border-radius:50% 50% 10px 10px}.care-circle{width:260px;height:260px;border:2px solid #6eaaa0;border-radius:50%;box-shadow:0 0 0 25px #ffffff55,0 0 0 50px #ffffff30}.care-cross{position:absolute;z-index:2;font:300 9rem var(--display);color:#3e8177}.care-label{position:absolute;bottom:14%;font-size:.68rem;letter-spacing:.2em;text-align:center}
.theme-studio{--accent:#d4a6a2;--paper:#f3ece9}.theme-studio .hero-art{background:#e6d2cc;border-radius:150px 150px 8px 8px}.studio-arch{position:absolute;bottom:0;width:55%;height:78%;border-radius:150px 150px 0 0;background:#b9807d}.studio-letter{position:absolute;font:800 8rem var(--display);color:#f4e7df}.studio-letter span{font-size:3rem}.studio-caption{position:absolute;bottom:8%;right:8%;font-size:.7rem;letter-spacing:.15em}
.theme-editorial{--accent:#e2b65d;--paper:#f0eee8}.theme-editorial .hero-art{background:#dcd9cf;border-radius:0}.editorial-paper{background:#f7f4ec;width:56%;height:72%;padding:30px;font:500 2.4rem/.95 Georgia,serif;box-shadow:12px 12px 0 #b9b5a9;z-index:1}.editorial-paper b{font-size:5rem}.editorial-paper span{font-size:.7rem}.editorial-orb{position:absolute;width:120px;height:120px;border-radius:50%;background:#d5a54d;right:9%;top:12%}
.theme-product{--accent:#8e9ee9;--paper:#eff0f5}.theme-product .hero-art{background:#d9dcef;border-radius:22px}.product-window{width:70%;height:58%;background:#fff;border-radius:12px;padding:18px;box-shadow:0 25px 50px #56639b33}.window-dots{font-size:.6rem;color:#8d9be1}.window-line{height:9px;width:48%;background:#e5e7f1;border-radius:10px;margin-top:13px}.window-line.wide{width:80%;height:14px;background:#bbc4ef}.window-grid{display:flex;gap:10px;margin-top:25px}.window-grid i{height:70px;flex:1;background:#e5e8f8;border-radius:7px}.product-bubble{position:absolute;right:8%;bottom:12%;background:#232c54;color:white;padding:18px;border-radius:12px;font-size:.8rem;transform:rotate(7deg)}
.theme-festival{--accent:#f1a36c;--paper:#f4eee8}.theme-festival .hero-art{background:#29273c;border-radius:8px}.event-disc{width:260px;height:260px;border:2px solid #f4b27d;border-radius:50%;display:grid;place-content:center;text-align:center;color:#f4b27d;font:800 6rem/.8 var(--display);transform:rotate(-12deg)}.event-disc span{font-size:1rem;letter-spacing:.3em;margin-top:18px}.event-ribbon{position:absolute;background:#f4b27d;color:#29273c;padding:12px 25px;transform:rotate(8deg);font-size:.7rem;letter-spacing:.15em}
.theme-folio{--accent:#b8a4ec;--paper:#f0edf5}.theme-folio .hero-art{background:#d9d0ed;border-radius:8px 8px 100px 8px}.folio-shape{font:800 3rem/.95 var(--display);color:#4c3b75;transform:rotate(-8deg)}.folio-shape em{font-style:normal;color:#866ec1}.folio-index{position:absolute;bottom:10%;font-size:.65rem;letter-spacing:.16em}
.theme-arcade{--accent:#b5ed70;--paper:#e9eee5}.theme-arcade .hero-art{background:#1b2030;border:8px solid #39435a;border-radius:22px}.arcade-screen{background:#303b4e;color:#c7f486;padding:42px 35px;font:800 3rem/.95 var(--display);text-align:center;box-shadow:inset 0 0 25px #0008}.arcade-screen b{font-size:5rem}.arcade-screen span{display:block;font:600 .6rem var(--body);letter-spacing:.18em;margin-top:22px}.arcade-pixel{position:absolute;right:12%;top:12%;font-size:3rem;color:#f1a6d2}
.theme-community{--accent:#e6bb66;--paper:#f0f0e7}.theme-community .hero-art{background:#d9dfc7;border-radius:50%}.community-sun{font-size:8rem;color:#71834e}.community-word{position:absolute;font:800 1.5rem/.95 var(--display);text-align:center;color:#384832}.community-orbit{position:absolute;width:75%;height:55%;border:1px solid #89996c;border-radius:50%;transform:rotate(-35deg)}
.theme-concept .hero-art{background:#e3e1d6;border-radius:18px}.concept-orbit{width:280px;height:280px;border:1px solid #89996c;border-radius:50%;box-shadow:0 0 0 25px #ffffff55,0 0 0 50px #ffffff33}.concept-core{position:absolute;background:#d6e58b;width:150px;height:150px;border-radius:50%;display:grid;place-content:center;text-align:center;font:800 1.5rem var(--display);transform:rotate(-9deg)}.concept-core span{font-size:2rem}.concept-label{position:absolute;bottom:10%;font-size:.7rem;letter-spacing:.2em}
@media(max-width:800px){.site-header{height:72px}.menu-toggle{display:block}.nav{display:none;position:absolute;z-index:5;top:72px;left:0;right:0;background:var(--paper);padding:22px 7vw;flex-direction:column;align-items:flex-start;border-bottom:1px solid var(--line)}.nav.open{display:flex}.hero{grid-template-columns:1fr;padding:65px 7vw 85px;gap:35px}.hero-art{height:340px}.hero-index{left:7vw;right:7vw}.intro-section{padding:80px 7vw 35px;display:block}.intro-section>p{margin-top:25px}.cards-section{padding:15px 7vw 80px}.card-grid{grid-template-columns:1fr}.info-card{min-height:260px}.story-section{grid-template-columns:1fr;padding:75px 7vw;gap:25px}.story-aside{display:none}.contact-section{grid-template-columns:1fr;padding:80px 7vw;gap:35px}.site-footer{padding:25px 7vw;flex-wrap:wrap}.site-footer p{order:3;width:100%}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}.info-card{transition:none}}
'''

    css += r'''

/* ==========================================================
   CATEGORY-LED ART DIRECTION
   The hero photography and visual language now change by site
   category instead of only swapping the copy and accent colour.
   Images load from Unsplash when the visitor has internet access.
   ========================================================== */
.photo-caption{display:none}
.hero-art{background-size:cover;background-position:center;isolation:isolate}
.hero-art::before{content:"";position:absolute;inset:0;z-index:0;background:linear-gradient(135deg,rgba(10,12,18,.08),rgba(10,12,18,.28))}
.hero-art::after{position:absolute;z-index:2;left:7%;bottom:7%;color:#fff;font:700 .68rem/1.4 var(--body);letter-spacing:.2em;text-shadow:0 2px 12px #0008}
.hero-art .visual-stack{z-index:1}

/* Fashion: elegant editorial, cream-and-black, refined serif display. */
.theme-fashion{--paper:#f3eee5;--ink:#171512;--muted:#766e64;--accent:#b89a72;--line:#ded5c9;--display:'Playfair Display',Georgia,serif;--body:'Inter',Arial,sans-serif}
.theme-fashion .site-header{border-color:#ded5c9}
.theme-fashion .brand{font-family:'Playfair Display',Georgia,serif;font-size:1.35rem;letter-spacing:.02em}
.theme-fashion .hero{grid-template-columns:.88fr 1.12fr;gap:5vw}
.theme-fashion .hero h1{font-family:'Playfair Display',Georgia,serif;font-weight:500;letter-spacing:-.045em;font-size:clamp(3.5rem,6vw,6.6rem)}
.theme-fashion .hero h1 em{color:#9b7d59}
.theme-fashion .hero-art{height:560px;border-radius:2px;background-image:url('https://images.unsplash.com/photo-1483985988355-763728e1935b?auto=format&fit=crop&w=1500&q=85');background-position:center 35%}
.theme-fashion .hero-art::before{background:linear-gradient(0deg,rgba(16,14,12,.34),transparent 58%)}
.theme-fashion .hero-art::after{content:'ATELIER / COLLECTION 01'}
.theme-fashion .visual-stack{display:none}
.theme-fashion .button-dark{background:#171512;border-color:#171512}
.theme-fashion .info-card{background:#e9e1d6}
.theme-fashion .info-card h3{font-family:'Playfair Display',Georgia,serif;font-size:1.8rem;font-weight:500}

/* Technology: dark surfaces, electric blue, futuristic product language. */
.theme-technology{--paper:#080d18;--ink:#f3f6ff;--muted:#9ba8c0;--accent:#3c8dff;--line:#202c43;--display:'Space Grotesk',Arial,sans-serif;--body:'Inter',Arial,sans-serif;color:var(--ink)}
.theme-technology body,.theme-technology{background:#080d18;color:#f3f6ff}
.theme-technology .site-header{border-color:#202c43}
.theme-technology .brand span,.theme-technology .eyebrow,.theme-technology .eyebrow-mark{color:#55a5ff}
.theme-technology .nav a:not(.nav-pill),.theme-technology .hero-text,.theme-technology .intro-section>p,.theme-technology .info-card p{color:#aab7ce}
.theme-technology .nav-pill{border-color:#4a91ff;color:#dceaff}
.theme-technology .hero h1 em,.theme-technology .story-content h2 em{color:#4c9cff}
.theme-technology .hero-art{height:500px;border:1px solid #29456e;border-radius:24px;background-image:url('https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=1500&q=85');background-position:center;background-color:#101d35;box-shadow:0 25px 90px #005bff25}
.theme-technology .hero-art::before{background:linear-gradient(135deg,rgba(3,10,25,.22),rgba(0,35,100,.45))}
.theme-technology .hero-art::after{content:'INTELLIGENCE / ENGINEERING / SECURITY';color:#d8eaff}
.theme-technology .visual-stack{display:none}
.theme-technology .button-dark{background:#2678f5;border-color:#2678f5;color:white}
.theme-technology .button-light{border-color:#456080;color:#eaf2ff}
.theme-technology .info-card{background:#111b2d;border:1px solid #253752}
.theme-technology .card-bottom{border-color:#2a3c59}
.theme-technology .card-action{color:#68aaff}
.theme-technology .story-section{background:#101a2b}
.theme-technology .story-aside{background:#172943;color:#78b5ff}
.theme-technology .contact-section{background:#101a2b}
.theme-technology .enquiry-form input{background:#0b1424;border-color:#31445f;color:#fff}
.theme-technology .site-footer{border-color:#253752;color:#aab7ce}

/* Restaurant: warm, food-led, menu-forward. */
.theme-warm{--paper:#f5eee4;--ink:#2b1b13;--accent:#bd6b3c;--display:'Playfair Display',Georgia,serif;--body:'DM Sans',Arial,sans-serif}
.theme-warm .hero-art{height:520px;border-radius:50% 50% 8px 8px;background-image:url('https://images.unsplash.com/photo-1414235077428-338989a2e8c0?auto=format&fit=crop&w=1500&q=85');background-position:center}
.theme-warm .hero-art::before{background:linear-gradient(0deg,rgba(35,18,8,.48),transparent 65%)}
.theme-warm .hero-art::after{content:'SEASONAL / LOCAL / MADE WITH CARE'}
.theme-warm .visual-stack{display:none}
.theme-warm .hero h1{font-family:'Playfair Display',Georgia,serif;font-weight:600}
.theme-warm .hero h1 em{color:#a75c32}
.theme-warm .info-card{background:#eee1d1}
.theme-warm .button-dark{background:#7f3d25;border-color:#7f3d25}

/* Real estate: architectural photography, white and gold, open space. */
.theme-homes{--paper:#faf9f5;--ink:#20201d;--accent:#b89a58;--line:#e7e2d7;--display:'Manrope',Arial,sans-serif;--body:'Inter',Arial,sans-serif}
.theme-homes .hero{grid-template-columns:.9fr 1.1fr;gap:7vw}
.theme-homes .hero-art{height:560px;border-radius:3px;background-image:url('https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=1500&q=85');background-position:center}
.theme-homes .hero-art::before{background:linear-gradient(0deg,rgba(16,16,12,.3),transparent 55%)}
.theme-homes .hero-art::after{content:'ARCHITECTURE / SPACE / HOME'}
.theme-homes .visual-stack{display:none}
.theme-homes .hero h1{font-weight:600;letter-spacing:-.055em}
.theme-homes .hero h1 em{color:#a58a4c}
.theme-homes .button-dark{background:#25231d;border-color:#25231d}
.theme-homes .info-card{background:#f0eee7;border:1px solid #e5e0d4}

/* Creative portfolio: bold type, asymmetric, expressive photography. */
.theme-folio{--paper:#f0edf5;--ink:#201b2b;--accent:#a58be8;--display:'Space Grotesk',Arial,sans-serif;--body:'DM Sans',Arial,sans-serif}
.theme-folio .hero{grid-template-columns:1.05fr .95fr;gap:4vw}
.theme-folio .hero h1{font-size:clamp(3.8rem,7vw,7rem);font-weight:700;letter-spacing:-.09em}
.theme-folio .hero-art{height:530px;border-radius:8px 110px 8px 8px;background-image:url('https://images.unsplash.com/photo-1497366754035-f200968a6e72?auto=format&fit=crop&w=1500&q=85');background-position:center}
.theme-folio .hero-art::before{background:linear-gradient(135deg,rgba(45,24,80,.08),rgba(45,24,80,.45))}
.theme-folio .hero-art::after{content:'SELECTED WORK / CREATIVE PRACTICE'}
.theme-folio .visual-stack{display:none}
.theme-folio .hero h1 em{color:#8867d5}
.theme-folio .info-card:nth-child(2){transform:translateY(24px)}
.theme-folio .info-card{background:#e3ddef}

/* Healthcare: clean white, teal accents, calm and accessible. */
.theme-care{--paper:#f8fbfa;--ink:#183331;--accent:#159c91;--line:#dcebe8;--display:'Manrope',Arial,sans-serif;--body:'Inter',Arial,sans-serif}
.theme-care .hero-art{height:520px;border-radius:18px;background-image:url('https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=1500&q=85');background-position:center}
.theme-care .hero-art::before{background:linear-gradient(0deg,rgba(3,48,46,.35),transparent 65%)}
.theme-care .hero-art::after{content:'CLEAR GUIDANCE / COMPASSIONATE CARE'}
.theme-care .visual-stack{display:none}
.theme-care .hero h1 em,.theme-care .eyebrow,.theme-care .eyebrow-mark{color:#128f85}
.theme-care .button-dark{background:#137f78;border-color:#137f78}
.theme-care .info-card{background:#edf5f3;border:1px solid #dcebe8}
.theme-care .card-action{color:#137f78}

@media(max-width:800px){
  .theme-fashion .hero,.theme-homes .hero,.theme-folio .hero{grid-template-columns:1fr}
  .theme-fashion .hero-art,.theme-technology .hero-art,.theme-warm .hero-art,.theme-homes .hero-art,.theme-folio .hero-art,.theme-care .hero-art{height:340px}
  .theme-folio .info-card:nth-child(2){transform:none}
}

'''

    css += r'''

/* Photo-led cards make the category visible throughout the page. */
.theme-fashion .info-card,.theme-technology .info-card,.theme-warm .info-card,.theme-homes .info-card,.theme-folio .info-card,.theme-care .info-card{overflow:hidden}
.theme-fashion .info-card::before,.theme-technology .info-card::before,.theme-warm .info-card::before,.theme-homes .info-card::before,.theme-folio .info-card::before,.theme-care .info-card::before{content:"";display:block;height:138px;margin:-25px -25px 18px;background-size:cover;background-position:center}
.theme-fashion .info-card:nth-child(1)::before{background-image:url('https://images.unsplash.com/photo-1539109136881-3be0616acf4b?auto=format&fit=crop&w=700&q=80')}
.theme-fashion .info-card:nth-child(2)::before{background-image:url('https://images.unsplash.com/photo-1483985988355-763728e1935b?auto=format&fit=crop&w=700&q=80')}
.theme-fashion .info-card:nth-child(3)::before{background-image:url('https://images.unsplash.com/photo-1490481651871-ab68de25d43d?auto=format&fit=crop&w=700&q=80')}
.theme-technology .info-card:nth-child(1)::before{background-image:url('https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=700&q=80')}
.theme-technology .info-card:nth-child(2)::before{background-image:url('https://images.unsplash.com/photo-1519389950473-47ba0277781c?auto=format&fit=crop&w=700&q=80')}
.theme-technology .info-card:nth-child(3)::before{background-image:url('https://images.unsplash.com/photo-1550751827-4bd374c3f58b?auto=format&fit=crop&w=700&q=80')}
.theme-warm .info-card:nth-child(1)::before{background-image:url('https://images.unsplash.com/photo-1547592180-85f173990554?auto=format&fit=crop&w=700&q=80')}
.theme-warm .info-card:nth-child(2)::before{background-image:url('https://images.unsplash.com/photo-1473093295043-cdd812d0e601?auto=format&fit=crop&w=700&q=80')}
.theme-warm .info-card:nth-child(3)::before{background-image:url('https://images.unsplash.com/photo-1578985545062-69928b1d9587?auto=format&fit=crop&w=700&q=80')}
.theme-homes .info-card:nth-child(1)::before{background-image:url('https://images.unsplash.com/photo-1600607687920-4e2a09cf159d?auto=format&fit=crop&w=700&q=80')}
.theme-homes .info-card:nth-child(2)::before{background-image:url('https://images.unsplash.com/photo-1600566753086-00f18fb6b3ea?auto=format&fit=crop&w=700&q=80')}
.theme-homes .info-card:nth-child(3)::before{background-image:url('https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=700&q=80')}
.theme-folio .info-card:nth-child(1)::before{background-image:url('https://images.unsplash.com/photo-1497366754035-f200968a6e72?auto=format&fit=crop&w=700&q=80')}
.theme-folio .info-card:nth-child(2)::before{background-image:url('https://images.unsplash.com/photo-1507238691740-187a5b1d37b8?auto=format&fit=crop&w=700&q=80')}
.theme-folio .info-card:nth-child(3)::before{background-image:url('https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?auto=format&fit=crop&w=700&q=80')}
.theme-care .info-card:nth-child(1)::before{background-image:url('https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=700&q=80')}
.theme-care .info-card:nth-child(2)::before{background-image:url('https://images.unsplash.com/photo-1584982751601-97dcc096659c?auto=format&fit=crop&w=700&q=80')}
.theme-care .info-card:nth-child(3)::before{background-image:url('https://images.unsplash.com/photo-1559757175-0eb30cd8c063?auto=format&fit=crop&w=700&q=80')}
.theme-fashion .info-card h3,.theme-technology .info-card h3,.theme-warm .info-card h3,.theme-homes .info-card h3,.theme-folio .info-card h3,.theme-care .info-card h3{margin:8px 0}

'''


    css += r'''
/* Distinct page architectures: fashion editorial, tech console, restaurant menu,
   property search, healthcare services and asymmetric portfolio. */
.layout-fashion,.layout-tech,.layout-restaurant,.layout-property,.layout-health,.layout-portfolio{overflow:hidden}
.fashion-hero,.tech-hero,.food-hero,.property-hero,.health-hero,.folio-hero{max-width:1440px;margin:auto;padding:90px 8vw;display:grid;grid-template-columns:1fr 1fr;gap:6vw;align-items:center;min-height:650px}
.fashion-copy,.tech-copy,.food-copy,.property-copy,.health-copy,.folio-copy{padding:20px 0}.fashion-copy h1,.tech-copy h1,.food-copy h1,.property-copy h1,.health-copy h1,.folio-copy h1{font-size:clamp(3.4rem,6.5vw,6.7rem);line-height:.98;letter-spacing:-.075em;margin:28px 0}
.fashion-image,.food-photo,.property-image,.health-image,.folio-art{min-height:520px;position:relative;display:flex;align-items:flex-end;padding:30px;color:white;background-size:cover;background-position:center}
.fashion-image{background-image:url('https://images.unsplash.com/photo-1483985988355-763728e1935b?auto=format&fit=crop&w=1500&q=85')}
.food-photo{background-image:url('https://images.unsplash.com/photo-1414235077428-338989a2e8c0?auto=format&fit=crop&w=1500&q=85')}
.property-image{background-image:url('https://images.unsplash.com/photo-1600607687939-ce8a6c25118c?auto=format&fit=crop&w=1500&q=85')}
.health-image{background-image:url('https://images.unsplash.com/photo-1576091160399-112ba8d25d1d?auto=format&fit=crop&w=1500&q=85');justify-content:center;align-items:center;flex-direction:column;gap:25px}
.fashion-image:after,.food-photo:after,.property-image:after,.health-image:after{content:'';position:absolute;inset:0;background:linear-gradient(0deg,#0008,transparent 55%);pointer-events:none}
.fashion-image span,.food-photo span,.property-image span,.health-image>span{z-index:1;letter-spacing:.18em;font-size:.7rem}
.fashion-intro,.menu-intro,.property-listings,.health-services,.folio-work{max-width:1180px;margin:auto;padding:75px 30px 35px}
.fashion-intro h2,.menu-intro h2,.property-listings h2,.health-heading h2,.folio-section-head h2{font-size:clamp(2.8rem,5vw,5rem);letter-spacing:-.07em;line-height:1;margin:14px 0}
.fashion-products{max-width:1180px;margin:auto;padding:10px 30px 100px}.fashion-products .info-card{min-height:380px}
.fashion-story,.restaurant-story,.property-process,.health-steps,.folio-note,.tech-story{padding:90px max(8vw,30px);background:#17231f;color:#f5f4ef;display:grid;grid-template-columns:1fr 1fr;gap:6vw;align-items:center}
.fashion-story h2,.restaurant-story h2,.property-process h2,.health-steps h2,.folio-note h2,.tech-story h2{font-size:clamp(2.5rem,4vw,4.5rem);line-height:1;letter-spacing:-.06em;margin:0}
.fashion-story>p,.restaurant-story>p,.property-process>p,.health-steps>p,.folio-note>p,.tech-story>p{color:#c6cec5;max-width:600px}
.theme-fashion{--paper:#f3eee5;--ink:#171512;--accent:#b89a72;--display:'Playfair Display',Georgia,serif}.theme-fashion .fashion-copy h1{font-family:'Playfair Display',Georgia,serif;font-weight:500}.fashion-season,.folio-availability{display:block;margin-top:40px;font-size:.68rem;letter-spacing:.16em;color:var(--muted)}
.theme-technology{--paper:#080d18;--ink:#f3f6ff;--accent:#3c8dff;--line:#202c43;background:#080d18;color:#f3f6ff}.theme-technology .site-header{border-color:#202c43}.theme-technology .nav a{color:#b8c5dc}.theme-technology .tech-hero{grid-template-columns:1fr 1fr}.theme-technology .tech-copy h1 em{color:#4c9aff}.tech-proof{display:flex;flex-wrap:wrap;gap:18px;margin-top:42px;font-size:.62rem;letter-spacing:.1em;color:#83a9dc}.tech-console{background:#101b2d;border:1px solid #263b5c;border-radius:18px;overflow:hidden;box-shadow:0 30px 90px #0008}.console-bar{padding:17px 20px;border-bottom:1px solid #263b5c;display:flex;gap:7px;align-items:center}.console-bar i{width:8px;height:8px;background:#528ee8;border-radius:50%}.console-bar span{margin-left:auto;font-size:.6rem;letter-spacing:.14em;color:#8ca6cb}.console-main{padding:35px}.console-main small{color:#83a9dc;letter-spacing:.16em}.console-main>b{display:block;font-size:2.8rem;line-height:1.05;margin:20px 0}.console-main em{font-style:normal;color:#4c9aff}.console-chart{height:110px;display:flex;align-items:end;gap:9px;border-bottom:1px solid #345078}.console-chart i{flex:1;background:linear-gradient(#4c9aff,#1a3d6c);height:var(--h,55%);border-radius:4px 4px 0 0}.console-chart i:nth-child(2n){height:80%}.console-chart i:nth-child(3n){height:42%}.console-stats{display:flex;gap:50px;margin-top:22px;font-size:1.4rem}.console-stats small{display:block;font-size:.55rem}.tech-metrics{display:grid;grid-template-columns:repeat(3,1fr);border-block:1px solid #263b5c;max-width:1180px;margin:auto}.tech-metrics div{padding:30px;display:flex;gap:20px;align-items:center;border-right:1px solid #263b5c}.tech-metrics b{color:#4c9aff}.tech-capabilities{max-width:1180px;margin:auto;padding:90px 30px}.tech-capabilities>h2{font-size:3.5rem;letter-spacing:-.06em}.theme-technology .info-card{background:#111e31;border:1px solid #263b5c}.theme-technology .info-card p,.theme-technology .intro-section>p{color:#aab9d0}.theme-technology .tech-story{background:#101b2d}.theme-technology .contact-section{color:#f3f6ff}.theme-technology .enquiry-form{background:#111e31}.theme-technology .enquiry-form input{background:#080d18;color:white;border-color:#263b5c}
.theme-restaurant{--paper:#f5eee4;--ink:#30231b;--accent:#b96d43;--display:'Playfair Display',Georgia,serif}.food-hero{grid-template-columns:.9fr 1.1fr}.food-copy h1{font-family:'Playfair Display',Georgia,serif;font-weight:500}.food-copy h1 em{color:#b96d43}.food-photo{min-height:550px;border-radius:48% 48% 4px 4px}.food-hours{display:block;margin-top:35px;letter-spacing:.15em;font-size:.7rem}.menu-intro{text-align:center}.menu-intro>p:last-child{max-width:550px;margin:15px auto}.menu-board{max-width:900px;margin:30px auto 110px;padding:45px 55px;background:#fffaf2;border:1px solid #e4d5c5}.menu-heading{display:flex;justify-content:space-between;border-bottom:1px solid #d9c8b6;padding-bottom:18px;font-size:.65rem;letter-spacing:.15em;color:#946548}.menu-list article{display:grid;grid-template-columns:45px 1fr auto;gap:20px;padding:25px 0;border-bottom:1px solid #eadfd2;align-items:start}.menu-list article>span{color:#b96d43}.menu-list h3{font:600 1.45rem 'Playfair Display',Georgia,serif;margin:0}.menu-list p{color:#817469;margin:5px 0 0}.menu-list strong{color:#8b5436}.theme-restaurant .restaurant-story{background:#4a2c20}
.property-hero{grid-template-columns:1fr 1fr;padding-bottom:140px;position:relative}.property-image{min-height:490px}.property-search{grid-column:1/-1;display:grid;grid-template-columns:1.2fr 1fr 1fr auto;gap:12px;background:white;padding:20px;box-shadow:0 15px 45px #33251518;margin-top:-45px;z-index:2}.property-search label{font-size:.7rem;color:#6b665e}.property-search input,.property-search select{width:100%;padding:12px;border:1px solid #dedbd4;background:#faf9f6;margin-top:6px}.property-search button{align-self:end}.property-listings{padding-top:80px}.theme-realestate{--paper:#f4f2ed;--ink:#25241f;--accent:#b89a64}.theme-realestate .property-process{background:#28271f}.theme-realestate .info-card{background:#e9e5dc}
.health-hero{grid-template-columns:1fr .9fr}.health-copy h1{font-size:clamp(3.2rem,5.5vw,5.7rem)}.health-image{min-height:500px;border-radius:18px}.health-mark{font-size:10rem;font-weight:200;line-height:1;color:#fff;z-index:1}.health-trust{display:flex;flex-wrap:wrap;gap:20px;margin-top:35px;color:#168f84;font-size:.65rem;letter-spacing:.08em}.health-heading{max-width:700px;margin-bottom:40px}.health-service-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}.health-service-grid article{padding:30px;background:#eaf3f1;border:1px solid #d5e6e2;min-height:250px}.health-service-grid article>span{color:#159c91;font-size:.7rem}.health-service-grid h3{font-size:1.45rem}.health-service-grid p{color:#657b77}.health-service-grid a{color:#128f85;font-weight:700;font-size:.8rem}.theme-healthcare{--paper:#f8fbfa;--ink:#183331;--accent:#159c91}.theme-healthcare .health-steps{background:#17433f}.theme-healthcare .enquiry-form{background:#edf5f3}
.folio-hero{grid-template-columns:1fr .95fr;min-height:700px}.folio-copy h1{font-size:clamp(4rem,7.4vw,7.5rem)}.folio-copy h1 em{color:#829548}.folio-art{min-height:530px;background:#d9d0ed;color:#4c3b75;border-radius:8px 8px 110px 8px;display:flex;align-items:center;justify-content:center;flex-direction:column}.folio-art>b{font-size:clamp(3rem,5vw,5rem);line-height:.9;letter-spacing:-.07em;transform:rotate(-8deg)}.folio-art>b em{font-style:normal;color:#8867d5}.folio-art small{position:absolute;bottom:40px;color:#4c3b75;letter-spacing:.15em;font-size:.65rem}.folio-work{padding-top:100px}.folio-section-head{display:grid;grid-template-columns:1fr 1fr;align-items:end;margin-bottom:45px}.folio-section-head p:last-child{color:#73716f}.folio-grid{display:grid;grid-template-columns:1.15fr .85fr;gap:50px 25px;align-items:start}.folio-project-image{height:360px;background:linear-gradient(135deg,#c7b5e7,#73619c);position:relative}.project-2 .folio-project-image{height:280px;background:linear-gradient(135deg,#e5c5a9,#8e6652)}.project-3{grid-column:1/-1;width:70%;margin-left:auto}.project-3 .folio-project-image{height:330px;background:linear-gradient(135deg,#b6c7b1,#5c7460)}.folio-project-image span{position:absolute;top:18px;left:18px;color:white;font-size:.8rem}.folio-project>div:last-child{padding:15px 0}.folio-project small{letter-spacing:.13em;color:#777}.folio-project h3{font-size:1.7rem;margin:5px 0}.folio-project p{color:#777;margin:0}.folio-note{background:#1d2b25}
@media(max-width:800px){.fashion-hero,.tech-hero,.food-hero,.property-hero,.health-hero,.folio-hero{grid-template-columns:1fr;padding:60px 7vw;gap:30px}.fashion-image,.food-photo,.property-image,.health-image,.folio-art{min-height:340px}.property-search{grid-template-columns:1fr;margin:0}.health-service-grid{grid-template-columns:1fr}.menu-board{margin:20px 18px 70px;padding:25px 20px}.menu-list article{grid-template-columns:25px 1fr auto;gap:10px}.tech-metrics{grid-template-columns:1fr}.tech-metrics div{border-right:0;border-bottom:1px solid #263b5c}.tech-proof{gap:10px}.folio-section-head,.folio-grid{grid-template-columns:1fr}.project-3{grid-column:auto;width:100%}.fashion-story,.restaurant-story,.property-process,.health-steps,.folio-note,.tech-story{grid-template-columns:1fr;padding:65px 7vw}}
'''

    js = f'''document.addEventListener('DOMContentLoaded', () => {{
  const toggle = document.querySelector('.menu-toggle');
  const nav = document.querySelector('.nav');
  if (toggle && nav) toggle.addEventListener('click', () => {{
    const open = nav.classList.toggle('open');
    toggle.setAttribute('aria-expanded', String(open));
  }});
  if (nav) nav.querySelectorAll('a').forEach(link => link.addEventListener('click', () => {{
    nav.classList.remove('open');
    if (toggle) toggle.setAttribute('aria-expanded', 'false');
  }}));
  const year = document.getElementById('year');
  if (year) year.textContent = new Date().getFullYear();
  const form = document.getElementById('enquiry-form');
  if (form) form.addEventListener('submit', event => {{
    event.preventDefault();
    const name = form.elements.name.value.trim();
    const message = form.querySelector('.form-message');
    if (message) message.textContent = `Thanks, ${{name || 'there'}}. This demo form is working locally; connect a backend to receive submissions.`;
    form.reset();
  }});
  document.querySelectorAll('[data-action]').forEach(button => button.addEventListener('click', () => {{
    const card = button.closest('.info-card');
    const item = card ? card.querySelector('h3')?.textContent : 'this item';
    button.textContent = 'SELECTED ✓';
    button.disabled = true;
    const notice = document.createElement('div');
    notice.className = 'selection-notice';
    notice.textContent = `${{item}} selected — this is a local demo action.`;
    notice.style.cssText = 'position:fixed;bottom:22px;right:22px;z-index:20;background:#17231f;color:white;padding:14px 18px;border-radius:8px;box-shadow:0 8px 30px #0003';
    document.body.appendChild(notice);
    setTimeout(() => notice.remove(), 2600);
  }}));
}});
'''
    readme = f'''# {title.title()} — JARVIS Local Website\n\nThis website was generated by JARVIS using Gemini from this request:\n\n> {request}\n\n## Files\n- `index.html` — page structure and content\n- `styles.css` — responsive layout, typography, and visual design\n- `script.js` — menu, form demo, and interactive controls\n\n## Run it\nOpen `index.html` in a browser. No build step or package installation is required.\n\n## Edit it\nOpen this folder in Visual Studio Code. Edit the HTML, CSS, and JavaScript files and refresh the browser to see changes.\n\n## Notes\nThe enquiry form and card actions are front-end demonstrations. To receive real enquiries, connect a server or form service. The page uses a Google Fonts import when internet is available and falls back to system fonts offline.\n'''
    return {"index.html": page, "styles.css": css, "script.js": js, "README.md": readme}


def _find_vscode_executable():
    """Find VS Code on Windows without requiring it to be on PATH."""
    candidates = []
    found = shutil.which("code") or shutil.which("code.cmd")
    if found:
        candidates.append(found)
    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Microsoft VS Code/Code.exe",
        Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft VS Code/Code.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Microsoft VS Code/Code.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Microsoft VS Code Insiders/Code - Insiders.exe",
    ]
    candidates.extend(str(path) for path in roots if str(path) and path.is_file())
    return next((str(path) for path in candidates if path and Path(path).exists()), None)


def _website_ai_generate_files(request, image_assets):
    """Use Google's Gemini cloud API (no Ollama installation required)."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Gemini API key is missing. Create a key in Google AI Studio and set GEMINI_API_KEY. "
            "No Ollama installation is required."
        )
    model = os.environ.get("JARVIS_WEBSITE_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"
    image_lines = [
        f"- Local image path: {item['path']} | subject: {item['title']}"
        for item in image_assets
    ]
    image_brief = "\n".join(image_lines) if image_lines else (
        "No local photos are available. Use elegant CSS/SVG/canvas visuals or reliable remote image URLs; "
        "never leave broken image placeholders."
    )

    allowed_files = {
        "package.json", "index.html", "vite.config.js", "tailwind.config.js",
        "postcss.config.js", "tsconfig.json", "README.md", "src/main.jsx",
        "src/App.jsx", "src/index.css", "src/main.js", "src/App.vue",
        "src/App.svelte", "src/main.tsx", "src/App.tsx", "src/style.css",
        "src/main.ts", "src/app.css"
    }
    instructions = f"""You are JARVIS's expert autonomous web design and frontend engineering agent.
Build a complete, distinctive, polished and genuinely usable website from the user's brief.

USER BRIEF:
{request}

AUTONOMOUS STACK SELECTION:
Choose the best browser-ready language/framework for THIS project. Do not ask the user to choose.
Allowed stack values: vanilla, react, react-ts, vue, svelte, threejs.
- vanilla = semantic HTML + modern CSS + JavaScript; choose this for simple, very fast sites.
- react = React + JSX; choose for interactive applications and component-heavy sites.
- react-ts = React + TypeScript; choose for larger apps or when types improve maintainability.
- vue = Vue 3 + JavaScript; choose when its simpler reactive model fits the project.
- svelte = Svelte; choose for compact, animated interactive experiences.
- threejs = Three.js + JavaScript for 3D scenes, interactive 3D product views, or immersive 3D landing pages.
You may use GSAP, Framer Motion, Motion One, Three.js, SVG, Canvas, WebGL, or CSS keyframes when genuinely useful. Do not add libraries just to show off. The chosen stack must run in a normal desktop/mobile browser.

DESIGN AND ANIMATION QUALITY:
- Create a custom visual identity: considered typography, color palette, layout, spacing, and original art direction.
- Avoid generic template layouts and generic purple/blue gradient hero pages.
- Include multiple meaningful sections, realistic copy, responsive navigation, a clear CTA and a complete footer.
- Make the website feel alive with polished animation: animated entrance/reveal, hover states, micro-interactions, and scroll effects where appropriate. For a game/3D/creative brief, use richer canvas/WebGL/Three.js motion if it improves the result.
- Animate transform/opacity where possible; avoid janky layout animation. Respect prefers-reduced-motion.
- Ensure buttons and links have meaningful working behavior; no dead controls, TODOs, lorem ipsum, or fake claims.
- Make forms validate and show a clear local success state; explain in README if a backend is needed for real submissions.
- Make it accessible: semantic landmarks, keyboard operation, visible focus, labels, contrast and reduced-motion support.
- Test mentally for 1440px desktop and 390px mobile; no horizontal overflow.

SPEED AND CODE QUALITY:
- Prioritise fast startup and responsive interaction. Use the smallest suitable stack.
- Avoid unnecessary dependencies, huge base64 images, autoplay video and blocking external fonts.
- Add image dimensions/aspect ratios; lazy-load below-the-fold images, not the hero image.
- Keep components modular and code readable. Use local supplied image assets when available.
- Add a useful title, description, viewport and theme-color metadata.

AVAILABLE LOCAL IMAGES:
{image_brief}

OUTPUT CONTRACT:
Return ONLY one valid JSON object with exactly this overall shape:
{{"stack":"one allowed stack value","files":{{"relative/path":"complete file contents"}}}}
Include all files needed to run the selected stack, including package.json, index.html, README.md and the correct source entry/component/style files.
Use Vite with npm scripts dev, build and preview for all stacks. Include every dependency actually imported in package.json. Do not return markdown fences or explanations.
"""
    payload = {
        "systemInstruction": {"parts": [{"text": instructions}]},
        "contents": [{"role": "user", "parts": [{"text": "Design and implement the complete website now. Choose the best stack and return all project files as JSON."}]}],
        "generationConfig": {
            "temperature": 0.45,
            "maxOutputTokens": 16000,
            "responseMimeType": "application/json"
        }
    }
    req = urllib.request.Request(
        api_url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:1200]
        raise RuntimeError(f"Gemini website request failed (HTTP {error.code}): {detail}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"Cannot reach Google's Gemini API. Check your internet connection. Details: {error}") from error
    except Exception as error:
        raise RuntimeError(f"Could not get a response from Gemini: {error}") from error

    candidates = result.get("candidates", [])
    content = "".join(
        part.get("text", "")
        for part in (candidates[0].get("content", {}).get("parts", []) if candidates else [])
        if isinstance(part, dict)
    )
    if not content:
        block_reason = result.get("promptFeedback", {}).get("blockReason", "unknown")
        raise RuntimeError(f"Gemini returned no website content (block reason: {block_reason}). Try a clearer or shorter brief.")
    try:
        parsed = json.loads(content)
    except Exception as error:
        raise RuntimeError("Gemini returned invalid project JSON. Try the request again.") from error
    if not isinstance(parsed, dict):
        raise RuntimeError("The website model returned an invalid project structure.")

    stack = str(parsed.get("stack", "react")).strip().lower()
    if stack not in {"vanilla", "react", "react-ts", "vue", "svelte", "threejs"}:
        stack = "react"
    raw_files = parsed.get("files", {})
    if not isinstance(raw_files, dict):
        raise RuntimeError("The website model did not return a usable files object.")

    safe_files = {}
    for raw_name, body in raw_files.items():
        name = str(raw_name).replace("\\", "/").strip().lstrip("/")
        parts = Path(name).parts
        if not name or ".." in parts or not isinstance(body, str):
            continue
        if name not in allowed_files and not name.startswith(("src/", "public/")):
            continue
        safe_files[name] = body

    # Stack-specific Vite scaffolds keep the generated project runnable even if
    # the model omits a small configuration file.
    common_package = {
        "name": "jarvis-generated-site", "private": True, "version": "1.0.0", "type": "module",
        "scripts": {"dev": "vite", "build": "vite build", "preview": "vite preview"},
        "dependencies": {}, "devDependencies": {"vite": "^5.4.11"}
    }
    common_index = ('<!doctype html>\n<html lang="en"><head><meta charset="UTF-8"/><meta name="viewport" content="width=device-width, initial-scale=1.0"/><meta name="theme-color" content="#10131b"/><meta name="description" content="A custom website made with JARVIS."/><title>JARVIS Website</title></head><body><div id="root"></div><script type="module" src="/src/main.js"></script></body></html>')
    defaults = {
        "package.json": json.dumps(common_package, indent=2),
        "index.html": common_index,
        "README.md": "# Website created by JARVIS\n\nInstall dependencies with `npm install`, run `npm run dev`, and build with `npm run build`.\n",
    }
    if stack == "vanilla":
        defaults.update({
            "vite.config.js": 'import { defineConfig } from "vite";\nexport default defineConfig({ build: { target: "es2020" } });\n',
            "src/main.js": 'import "./style.css";\ndocument.querySelector("#root").innerHTML = `<main class="welcome"><h1>Your new website</h1><p>Created by JARVIS.</p></main>`;\n',
            "src/style.css": 'html{font-family:system-ui,sans-serif;color-scheme:dark}body{margin:0;background:#10131b;color:#fff}.welcome{min-height:100vh;display:grid;place-content:center;text-align:center}\n'
        })
    elif stack == "vue":
        common_package["dependencies"].update({"vue": "^3.5.13"})
        common_package["devDependencies"].update({"@vitejs/plugin-vue": "^5.2.1"})
        defaults.update({
            "vite.config.js": 'import { defineConfig } from "vite";\nimport vue from "@vitejs/plugin-vue";\nexport default defineConfig({ plugins: [vue()] });\n',
            "src/main.js": 'import { createApp } from "vue";\nimport App from "./App.vue";\nimport "./style.css";\ncreateApp(App).mount("#root");\n',
            "src/App.vue": '<template><main class="welcome"><h1>Your new website</h1><p>Created by JARVIS.</p></main></template>\n',
            "src/style.css": 'body{margin:0;font-family:system-ui;background:#10131b;color:white}.welcome{min-height:100vh;display:grid;place-content:center;text-align:center}\n'
        })
        defaults["index.html"] = common_index
    elif stack == "svelte":
        common_package["dependencies"].update({"svelte": "^5.16.0"})
        common_package["devDependencies"].update({"@sveltejs/vite-plugin-svelte": "^4.0.4"})
        defaults.update({
            "vite.config.js": 'import { defineConfig } from "vite";\nimport { svelte } from "@sveltejs/vite-plugin-svelte";\nexport default defineConfig({ plugins: [svelte()] });\n',
            "src/main.js": 'import App from "./App.svelte";\nimport "./style.css";\nnew App({ target: document.getElementById("root") });\n',
            "src/App.svelte": '<main class="welcome"><h1>Your new website</h1><p>Created by JARVIS.</p></main>\n',
            "src/style.css": 'body{margin:0;font-family:system-ui;background:#10131b;color:white}.welcome{min-height:100vh;display:grid;place-content:center;text-align:center}\n'
        })
    elif stack == "react-ts":
        common_package["dependencies"].update({"react": "^18.3.1", "react-dom": "^18.3.1"})
        common_package["devDependencies"].update({"@vitejs/plugin-react": "^4.3.4", "typescript": "^5.7.2"})
        defaults.update({
            "vite.config.js": 'import { defineConfig } from "vite";\nimport react from "@vitejs/plugin-react";\nexport default defineConfig({ plugins: [react()] });\n',
            "tsconfig.json": '{"compilerOptions":{"target":"ES2020","lib":["ES2020","DOM","DOM.Iterable"],"module":"ESNext","moduleResolution":"Bundler","jsx":"react-jsx","strict":true,"skipLibCheck":true,"noEmit":true},"include":["src"]}\n',
            "src/main.tsx": 'import React from "react";\nimport { createRoot } from "react-dom/client";\nimport App from "./App";\nimport "./style.css";\ncreateRoot(document.getElementById("root")!).render(<React.StrictMode><App /></React.StrictMode>);\n',
            "src/App.tsx": 'export default function App(){return <main className="welcome"><h1>Your new website</h1><p>Created by JARVIS.</p></main>}\n',
            "src/style.css": 'body{margin:0;font-family:system-ui;background:#10131b;color:white}.welcome{min-height:100vh;display:grid;place-content:center;text-align:center}\n'
        })
    elif stack == "threejs":
        common_package["dependencies"].update({"three": "^0.171.0"})
        defaults.update({
            "vite.config.js": 'import { defineConfig } from "vite";\nexport default defineConfig({ build: { target: "es2020" } });\n',
            "src/main.js": 'import * as THREE from "three";\nimport "./style.css";\nconst scene=new THREE.Scene();scene.background=new THREE.Color("#10131b");const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,.1,100);camera.position.z=4;const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setSize(innerWidth,innerHeight);document.querySelector("#root").appendChild(renderer.domElement);const geometry=new THREE.IcosahedronGeometry(1,1);const material=new THREE.MeshStandardMaterial({color:0x70e1ff,metalness:.55,roughness:.25});const mesh=new THREE.Mesh(geometry,material);scene.add(mesh,new THREE.AmbientLight(0xffffff,1));const light=new THREE.PointLight(0xffffff,30);light.position.set(3,3,4);scene.add(light);function animate(){requestAnimationFrame(animate);mesh.rotation.x+=.004;mesh.rotation.y+=.007;renderer.render(scene,camera)}animate();addEventListener("resize",()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)});\n',
            "src/style.css": 'html,body,#root{margin:0;width:100%;height:100%;overflow:hidden;background:#10131b}canvas{display:block}\n'
        })
    else:  # React JSX
        common_package["dependencies"].update({"react": "^18.3.1", "react-dom": "^18.3.1"})
        common_package["devDependencies"].update({"@vitejs/plugin-react": "^4.3.4"})
        defaults.update({
            "index.html": common_index.replace("/src/main.js", "/src/main.jsx"),
            "vite.config.js": 'import { defineConfig } from "vite";\nimport react from "@vitejs/plugin-react";\nexport default defineConfig({ plugins: [react()] });\n',
            "src/main.jsx": 'import React from "react";\nimport { createRoot } from "react-dom/client";\nimport App from "./App.jsx";\nimport "./style.css";\ncreateRoot(document.getElementById("root")).render(<React.StrictMode><App /></React.StrictMode>);\n',
            "src/App.jsx": 'export default function App(){return <main className="welcome"><h1>Your new website</h1><p>Created by JARVIS.</p></main>}\n',
            "src/style.css": 'body{margin:0;font-family:system-ui;background:#10131b;color:white}.welcome{min-height:100vh;display:grid;place-content:center;text-align:center}\n'
        })

    # Merge the model's package metadata with mandatory runtime dependencies.
    try:
        model_package = json.loads(safe_files.get("package.json", "{}"))
        if not isinstance(model_package, dict):
            model_package = {}
    except Exception:
        model_package = {}
    package = common_package
    for key in ("dependencies", "devDependencies"):
        if isinstance(model_package.get(key), dict):
            package[key].update(model_package[key])
    package.update({k: v for k, v in model_package.items() if k not in {"dependencies", "devDependencies", "scripts"}})
    package["scripts"] = {"dev": "vite", "build": "vite build", "preview": "vite preview"}
    safe_files["package.json"] = json.dumps(package, indent=2)
    for name, body in defaults.items():
        safe_files.setdefault(name, body)

    # Reject incomplete model output rather than silently opening a blank page.
    required = {
        "vanilla": ("index.html", "src/main.js"),
        "react": ("index.html", "src/main.jsx", "src/App.jsx"),
        "react-ts": ("index.html", "src/main.tsx", "src/App.tsx"),
        "vue": ("index.html", "src/main.js", "src/App.vue"),
        "svelte": ("index.html", "src/main.js", "src/App.svelte"),
        "threejs": ("index.html", "src/main.js"),
    }[stack]
    if any(name not in safe_files or len(safe_files[name]) < 30 for name in required):
        raise RuntimeError(f"The AI did not finish the {stack} website files. Try again with a shorter, clearer brief.")
    safe_files["__JARVIS_STACK__"] = stack
    return safe_files

def _download_website_photos(request, project_dir):
    """Download at most two relevant images concurrently; fail quickly and continue without images."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    images_dir = project_dir / "public" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    query = re.sub(
        r"\b(create|make|build|generate|develop|design|website|webpage|web|site|please|jarvis)\b",
        " ", str(request), flags=re.I
    )
    query = re.sub(r"\s+", " ", query).strip()[:100] or "modern design"
    params = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": query,
        "gsrnamespace": 6, "gsrlimit": 4, "prop": "imageinfo",
        "iiprop": "url|extmetadata", "iiurlwidth": 1400, "format": "json"
    })
    api_url = "https://commons.wikimedia.org/w/api.php?" + params
    req = urllib.request.Request(api_url, headers={"User-Agent": "JARVISWebsiteBuilder/2.0"})
    assets, credits = [], []
    try:
        with urllib.request.urlopen(req, timeout=7) as response:
            data = json.loads(response.read().decode("utf-8"))
        candidates = []
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if url and re.search(r"\.(jpg|jpeg|png|webp)(?:\?|$)", url, re.I):
                candidates.append((page, info, url))
            if len(candidates) == 2:
                break

        def fetch_one(index, page, info, url):
            ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            filename = f"photo_{index:02d}{ext}"
            image_req = urllib.request.Request(url, headers={"User-Agent": "JARVISWebsiteBuilder/2.0"})
            with urllib.request.urlopen(image_req, timeout=8) as response:
                raw = response.read(5 * 1024 * 1024 + 1)
            if len(raw) < 8000 or len(raw) > 5 * 1024 * 1024:
                return None
            (images_dir / filename).write_bytes(raw)
            meta = info.get("extmetadata", {})
            title = page.get("title", "Wikimedia Commons image")
            artist = re.sub(r"<[^>]+>", "", str(meta.get("Artist", {}).get("value", "Author not listed")))[:300]
            license_name = meta.get("LicenseShortName", {}).get("value", "Check source page")
            license_url = meta.get("LicenseUrl", {}).get("value", "")
            credit = f"- {filename}: {title}; creator: {artist}; license: {license_name}; {license_url}"
            return {"path": f"/images/{filename}", "title": title}, credit

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(fetch_one, i, *item) for i, item in enumerate(candidates, 1)]
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result:
                        assets.append(result[0])
                        credits.append(result[1])
                except Exception:
                    continue
    except Exception as error:
        print("Photo search warning (continuing without photos):", error)

    if credits:
        (project_dir / "IMAGE_CREDITS.md").write_text(
            "# Image credits\n\nPhotos downloaded from Wikimedia Commons. Review each source and license before commercial use.\n\n"
            + "\n".join(credits) + "\n", encoding="utf-8"
        )
    return assets


def create_website_project(request):
    """Generate an AI-designed website using the best-fit frontend stack and animations."""
    project_dir = None
    try:
        # Website generation uses Google's Gemini API; Ollama is not required.
        base_dir = Path(__file__).resolve().parent / "generated_websites"
        base_dir.mkdir(parents=True, exist_ok=True)
        kind, title, _tagline = _website_profile(request)
        slug = _website_slug(title.lower())
        project_dir = base_dir / slug
        version = 2
        while project_dir.exists():
            project_dir = base_dir / f"{slug}_{version}"
            version += 1
        project_dir.mkdir(parents=True)

        speak("I am choosing the best coding language and framework for your website, then building its design and animations.")
        image_assets = _download_website_photos(request, project_dir)
        files = _website_ai_generate_files(request, image_assets)
        website_stack = files.pop("__JARVIS_STACK__", "react")
        for filename, content in files.items():
            target = project_dir / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        print("\nAI WEBSITE CREATED:", project_dir)
        print("WEBSITE TYPE:", kind)
        print("STACK:", website_stack, "+ Vite (AI-selected for this project)")
        print("PHOTOS DOWNLOADED:", len(image_assets))
        print("FILES:", ", ".join(files.keys()))

        vscode = _find_vscode_executable()
        if vscode:
            try:
                if str(vscode).lower().endswith((".cmd", ".bat")):
                    subprocess.Popen(["cmd", "/c", vscode, "--new-window", str(project_dir)])
                else:
                    subprocess.Popen([vscode, "--new-window", str(project_dir)])
            except Exception as error:
                print("VS Code launch error:", error)
                if os.name == "nt":
                    os.startfile(str(project_dir))
        elif os.name == "nt":
            os.startfile(str(project_dir))

        npm = shutil.which("npm")
        if npm:
            speak("The design is ready. I am installing its React packages and starting the preview.")
            install = (subprocess.CompletedProcess(args=[npm, "install"], returncode=0, stdout="Dependencies already installed", stderr="") if (project_dir / "node_modules").is_dir() else subprocess.run([npm, "install", "--prefer-offline", "--no-audit", "--no-fund", "--progress=false"], cwd=str(project_dir), capture_output=True, text=True, timeout=150))
            if install.returncode == 0:
                subprocess.Popen([npm, "run", "dev", "--", "--host", "127.0.0.1"], cwd=str(project_dir),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
                time.sleep(3)
                webbrowser.open("http://127.0.0.1:5173")
                speak(f"Your custom {kind} website is ready. I opened the {website_stack} project in Visual Studio Code and started the live preview in your browser.")
            else:
                print("npm install error:", (install.stderr or install.stdout)[-2000:])
                speak("The website files are ready, but npm could not install the packages. Open the project terminal and run npm install, then npm run dev.")
        else:
            speak(f"The {website_stack} website files are ready. Install Node.js from nodejs.org, then run npm install and npm run dev inside the project folder to preview it.")
        return True
    except Exception as error:
        print("Website creation error:", error)
        speak("I could not finish the website. Check your Gemini API key, internet connection, and terminal for details.")
        return True


def is_python_creation_request(command):
    """Recognize requests to create or write a Python program."""
    value = str(command).lower().strip()
    has_python = bool(re.search(r"\bpython\b|\bpy\b", value))
    create_words = r"\b(create|make|write|build|generate|develop|code)\b"
    return has_python and bool(re.search(create_words, value))


def make_python_filename(request):
    """Choose a simple descriptive filename from the spoken request."""
    value = str(request).lower()
    known_projects = [
        (r"\b(3d|three dimensional|three-dimensional)\b", "three_d_game.py"),
        (r"\b(racing|race car|car race|car racing)\b", "racing_game.py"),
        (r"\b(shooting|shooter|space shooter|space battle)\b", "shooting_game.py"),
        (r"\bsnake\b", "snake_game.py"),
        (r"\bcalculator\b", "calculator.py"),
        (r"\bchatbot\b|\bchat bot\b", "ai_chatbot.py"),
        (r"\b(tic tac toe|tic-tac-toe)\b", "tic_tac_toe.py"),
        (r"\b(guessing game|guess the number)\b", "number_guessing_game.py"),
        (r"\b(to do|todo|task manager)\b", "task_manager.py"),
        (r"\b(password generator)\b", "password_generator.py"),
    ]
    for pattern, filename in known_projects:
        if re.search(pattern, value):
            return filename
    return "generated_python_program.py"


def _is_game_request(request):
    value = _normalise_ai_text(request)
    return bool(re.search(r"\b(game|snake|racing|race car|shooting|shooter|3d|three dimensional)\b", value))


def _launch_generated_game(path):
    """Launch a generated game without blocking the voice assistant."""
    if re.search(r"(snake_game|racing_game|shooting_game)", path.name, re.I):
        try:
            import pygame  # noqa: F401
        except ImportError:
            speak("Installing the Pygame engine once for enhanced graphics.")
            try:
                install = subprocess.run(
                    [sys.executable, "-m", "pip", "install", "pygame", "--quiet"],
                    capture_output=True, text=True, timeout=180
                )
                if install.returncode != 0:
                    raise RuntimeError((install.stderr or install.stdout)[-1200:])
            except Exception as error:
                print("Pygame installation error:", error)
                speak("The game is saved, but Pygame installation failed. Run py -m pip install pygame and try again.")
                return False
    if re.search(r"three_d_game", path.name, re.I):
        try:
            import ursina  # noqa: F401
        except ImportError:
            speak("Your 3D game is saved. Install its engine with py -m pip install ursina, then run the game file.")
            try:
                if os.name == "nt":
                    os.startfile(str(path))
            except Exception:
                pass
            return False
    try:
        subprocess.Popen([sys.executable, str(path)], cwd=str(path.parent))
        speak("Launching your game now.")
        return True
    except Exception as error:
        print("Game launch error:", error)
        speak("I saved the game, but could not launch it. Check the Python installation.")
        return False


def create_python_program(request):
    """Create a supported local Python project; launch games automatically."""
    speak("I am building your project locally.")
    source = _python_program_source(request)
    try:
        compile(source, "<generated_python>", "exec")
    except SyntaxError as error:
        print("Generated source failed validation:", error)
        speak("The generated program did not pass its syntax check, so I did not save it.")
        return True

    output_dir = Path(__file__).resolve().parent / "generated_python"
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = make_python_filename(request)
    output_file = output_dir / base_name
    version = 2
    while output_file.exists():
        output_file = output_dir / (Path(base_name).stem + f"_{version}" + Path(base_name).suffix)
        version += 1
    output_file.write_text(source.rstrip() + "\n", encoding="utf-8")
    print("\nPYTHON PROJECT SAVED TO:", output_file)

    if _is_game_request(request):
        speak("Your game is ready. I saved " + output_file.name + " in the generated Python folder.")
        _launch_generated_game(output_file)
    else:
        speak("Your Python program is saved in the generated Python folder as " + output_file.name)
        try:
            if os.name == "nt":
                os.startfile(str(output_file))
        except Exception as error:
            print("Could not open generated file automatically:", error)
    return True


# ============================================================
# COMMAND CLEANER
# ============================================================

def clean_command(command):
    command = command.lower().strip()

    # Remove immediately repeated words:
    # "next next" becomes "next"
    # "open open youtube" becomes "open youtube"

    command = re.sub(
        r"\b(\w+)(?:\s+\1\b)+",
        r"\1",
        command
    )

    prefixes = [
        "hey jarvis",
        "jarvis",
        "please",
        "can you",
        "could you",
        "would you",
        "will you"
    ]

    for prefix in prefixes:
        if command.startswith(prefix):
            command = command[len(prefix):].strip()

    return command


# ============================================================
# SMART DECISION ENGINE
# ============================================================

def _build_local_task_plan(request):
    """Create a conservative multi-step plan from explicitly ordered commands.

    This is deterministic rule-based planning, not human-level reasoning.
    It only accepts steps that map to existing JARVIS commands.
    """
    raw = str(request or "").strip()
    # Deliberately require clear sequencing words; do not split arbitrary prose.
    parts = re.split(r"\s+(?:and then|then|after that)\s+", raw, flags=re.IGNORECASE)
    if len(parts) < 2 or len(parts) > 5:
        return None

    plan = []
    for part in parts:
        step = part.strip(" ,.;")
        if not step:
            return None
        lowered = clean_command(step)
        # Preserve direct commands that the existing dispatcher already knows.
        if re.match(r"^(?:open|launch|start)\s+.{1,100}$", lowered):
            canonical = re.sub(r"^(?:launch|start)\s+", "open ", lowered)
        elif lowered.startswith(("search the web for ", "search internet for ", "look up ")):
            query = re.sub(r"^(?:search the web for|search internet for|look up)\s+", "", lowered).strip()
            canonical = "search the web for " + query
        elif lowered.startswith("search google for ") or lowered.startswith("search youtube for "):
            canonical = lowered
        else:
            interpreted = offline_ai_understand(step)
            if not interpreted or not interpreted.startswith("COMMAND:"):
                return None
            canonical = interpreted[len("COMMAND:"):].strip()
        if not canonical or not _ai_command_is_allowed(canonical):
            return None
        plan.append(canonical)
    return plan


def _save_local_task_record(request, steps, status):
    """Keep a small local audit trail of planned tasks."""
    try:
        path = DATA_DIR / "task_history.json"
        records = _load_json(path, [])
        records.append({
            "request": str(request)[:500],
            "steps": list(steps),
            "status": str(status),
            "time": datetime.now().isoformat(timespec="seconds"),
        })
        _save_json(path, records[-100:])
    except Exception as error:
        print("Could not save task history:", error)


def smart_decision(command, _allow_ai=True):

    # Keep the original recognized words as well as a lowercase copy used
    # for command matching. This preserves capitalization in dictated text.
    original_command = str(command).strip()

    # TYPE/WRITE IS ALWAYS A LOCAL ACTION. Handle it before command cleaning
    # and before the online AI, so dictated text is never turned into a reply.
    direct_type_match = re.match(
        r"^(?:(?:hey\s+)?jarvis[ ,]+)?(?:please\s+)?(?:type|write)\s+(.+)$",
        original_command,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if direct_type_match:
        exact_text = direct_type_match.group(1).strip()
        if exact_text:
            type_text(exact_text)
        else:
            speak("Tell me what to type.")
        return True

    text = clean_command(original_command)

    if not text:
        return False

    print("COMMAND:", text)

    # SMART SCREEN GUARDIAN controls and explicit approval workflow.
    if text in {"start screen guardian", "start guardian", "monitor my screen", "start screen monitoring"}:
        start_screen_guardian()
        return True
    if text in {"stop screen guardian", "stop guardian", "stop screen monitoring", "pause screen monitoring"}:
        stop_screen_guardian()
        return True
    if text in {"screen guardian status", "guardian status", "is screen guardian running"}:
        screen_guardian_status()
        return True
    if text in {"guardian deny", "deny guardian", "do not correct", "don't correct"}:
        deny_guardian_action()
        return True
    guardian_approval = re.fullmatch(r"guardian approve (undo|escape)", text)
    if guardian_approval:
        approve_guardian_action(guardian_approval.group(1))
        return True

    # WINDOWS SETTINGS AND QUICK PC CONTROLS (read-only navigation / bounded actions).
    settings_commands = {
        "open settings": "home", "windows settings": "home", "system settings": "home",
        "open wifi settings": "wifi", "wifi settings": "wifi", "wireless settings": "wifi",
        "open network settings": "network", "network settings": "network",
        "open display settings": "display", "display settings": "display", "screen settings": "display",
        "open sound settings": "sound", "sound settings": "sound", "audio settings": "sound",
        "open bluetooth settings": "bluetooth", "bluetooth settings": "bluetooth",
        "open app settings": "apps", "installed apps": "apps", "apps and features": "apps",
        "open windows update": "updates", "windows update": "updates", "update settings": "updates",
        "personalization settings": "personalization", "open personalization": "personalization",
        "storage settings": "storage", "open storage settings": "storage",
        "power settings": "power", "battery settings": "power",
        "privacy settings": "privacy", "open privacy settings": "privacy",
    }
    if text in settings_commands:
        open_windows_settings(settings_commands[text])
        return True

    brightness_match = re.match(r"^(?:set )?brightness to (\d{1,3})(?: percent)?$", text)
    if brightness_match:
        set_brightness(int(brightness_match.group(1)))
        return True
    if text in {"brightness up", "increase brightness", "make screen brighter", "screen brighter"}:
        change_brightness(10)
        return True
    if text in {"brightness down", "decrease brightness", "make screen dimmer", "screen dimmer"}:
        change_brightness(-10)
        return True
    if text in {"battery", "battery status", "battery level", "check battery", "how much battery", "how much battery is left"}:
        report_battery_status()
        return True

    shortcut_aliases = {
        "copy", "copy this", "copy selected text", "paste", "paste here", "cut",
        "select all", "undo", "redo", "save", "save file", "find", "find on page",
        "print", "open task manager shortcut", "snip screen", "take snip", "screen snip",
    }
    if text in shortcut_aliases:
        shortcut_name = {
            "copy this": "copy", "copy selected text": "copy", "paste here": "paste",
            "save file": "save", "find on page": "find", "open task manager shortcut": "task manager",
            "take snip": "snip screen", "screen snip": "snip screen",
        }.get(text, text)
        run_keyboard_shortcut(shortcut_name)
        return True

    # GAME CREATION AND GRAPHICS UPGRADES.
    if re.search(r"\b(improve|upgrade|enhance)\b", text) and re.search(r"\b(game|graphics|visuals)\b", text):
        return improve_latest_game_graphics()

    game_action = re.search(r"\b(create|make|build|generate|develop)\b", text)
    game_topic = re.search(r"\b(game|snake|racing|race car|shooting|shooter|3d|three dimensional)\b", text)
    if game_action and game_topic:
        return create_python_program(text)

    # Handle explicit multi-step requests FIRST. This prevents broad command
    # handlers or AI fallbacks from treating the entire sentence as one target.
    if _allow_ai:
        local_plan = _build_local_task_plan(text)
        if local_plan:
            print("JARVIS PLAN:")
            for index, step in enumerate(local_plan, 1):
                print(f"  {index}. {step}")
            speak("I have a plan with " + str(len(local_plan)) + " steps. Starting the approved actions.")
            completed = []
            for step in local_plan:
                try:
                    outcome = smart_decision(step, _allow_ai=False)
                except Exception as error:
                    print("Plan step failed:", step, error)
                    outcome = False
                if outcome is not True and outcome != "EXIT":
                    _save_local_task_record(text, completed, "stopped: " + step)
                    speak("I completed " + str(len(completed)) + " steps, but could not complete the next step.")
                    return True
                completed.append(step)
                if outcome == "EXIT":
                    break
            _save_local_task_record(text, completed, "completed")
            speak("The planned steps are complete.")
            return True

    # WINDOWS PERFORMANCE / TASK MANAGER COMMANDS (added; existing handlers retained).
    if re.search(r"\b(task manager|performance|cpu usage|ram usage|memory usage|disk usage|system uptime|startup apps|startup programs|optimise|optimize)\b", text):
        if text in {"open task manager", "launch task manager", "start task manager"}:
            open_app("task manager")
            return True
        if any(term in text for term in ("startup apps", "startup programs", "check startup", "show startup")):
            report_startup_apps()
            return True
        if "uptime" in text:
            report_system_uptime()
            return True
        if "cpu" in text and any(term in text for term in ("check", "show", "reduce", "usage", "high")):
            report_cpu_usage()
            return True
        if any(term in text for term in ("ram", "memory")) and any(term in text for term in ("check", "show", "reduce", "usage", "high")):
            report_ram_usage()
            return True
        if "disk" in text and any(term in text for term in ("check", "show", "usage")):
            open_task_manager_performance()
            return True
        if any(term in text for term in ("optimise", "optimize", "fast performance", "performance")):
            safe_windows_optimisation()
            return True
        if "task manager" in text:
            open_task_manager_performance()
            return True

    # WEBSITE GENERATION: recognise website requests separately from Python.
    # Create a complete local HTML/CSS/JS project without an online AI service.
    if is_website_creation_request(text):
        return create_website_project(text)

    # PYTHON CODE GENERATION: handle this locally before the general AI
    # command interpreter, so coding requests are never rejected as commands.
    if is_python_creation_request(text):
        return create_python_program(text)

    # TEACH JARVIS A NEW LOCAL COMMAND PHRASE.
    teach_match = re.match(
        r"^teach jarvis when i say (.+?) (?:then|you should|do) (.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if teach_match:
        learn_command_phrase(teach_match.group(1), teach_match.group(2))
        return True

    # PERSONAL MEMORY: explicitly save only when the user asks.
    if text.startswith(("remember that ", "remember this ", "save to memory ")):
        fact = re.sub(r"^(remember that|remember this|save to memory)\s+", "", text, flags=re.IGNORECASE).strip()
        remember_fact(fact)
        return True
    if text in ("what do you remember", "read my memory", "show my memories", "recall memory"):
        recall_memory()
        return True

    # REMINDERS: simple relative reminders, persisted locally.
    reminder_match = re.match(r"^(?:remind me to|set a reminder to)\s+(.+?)\s+(?:in|after)\s+(\d+)\s+(minute|minutes|hour|hours)$", text)
    if reminder_match:
        amount = int(reminder_match.group(2))
        if reminder_match.group(3).startswith("hour"):
            amount *= 60
        add_reminder(reminder_match.group(1), amount)
        return True
    if text in ("start reminders", "enable reminders"):
        start_reminder_service()
        speak("Reminders are active.")
        return True

    # SCREEN UNDERSTANDING (OCR text is shown in the terminal).
    if text in ("read my screen", "what is on my screen", "understand my screen", "read screen"):
        read_screen_text()
        return True

    # DASHBOARD.
    if text in ("open jarvis dashboard", "show dashboard", "open dashboard"):
        start_dashboard()
        return True

    # COMMON WINDOW CONTROLS.
    if text in ("minimize window", "minimize this window"):
        control_active_window("minimize")
        return True
    if text in ("maximize window", "maximize this window"):
        control_active_window("maximize")
        return True
    if text in ("switch window", "switch app", "next window"):
        control_active_window("switch")
        return True
    if text in ("show desktop", "go to desktop"):
        control_active_window("show desktop")
        return True

    # WEB RESEARCH / SEARCH.
    if text.startswith(("search the web for ", "search internet for ", "look up ")):
        query = re.sub(r"^(search the web for|search internet for|look up)\s+", "", text).strip()
        open_current_web_search(query)
        return True

    # Natural request to draft/code/explain is handled by the online AI below.

    # ========================================================
    # EXIT
    # ========================================================

    if text in [
        "goodbye",
        "exit",
        "exit jarvis",
        "stop assistant",
        "shut down jarvis",
        "quit jarvis"
    ]:
        speak("Goodbye. JARVIS shutting down.")
        return "EXIT"

    # ========================================================
    # ADVANCED VOLUME CONTROL
    # ========================================================

    match = re.search(
        r"(?:set|increase|decrease) volume to (\d{1,3})"
        r"(?:\s*percent)?",
        text
    )

    if match:
        set_volume(int(match.group(1)))
        return True

    match = re.search(
        r"increase volume by (\d{1,3})"
        r"(?:\s*percent)?",
        text
    )

    if match:
        increase_volume(int(match.group(1)))
        return True

    match = re.search(
        r"decrease volume by (\d{1,3})"
        r"(?:\s*percent)?",
        text
    )

    if match:
        decrease_volume(int(match.group(1)))
        return True

    if text in [
        "maximum volume",
        "volume maximum",
        "set volume to maximum",
        "increase volume to maximum"
    ]:
        set_volume(100)
        return True

    if text in [
        "minimum volume",
        "volume minimum",
        "set volume to minimum",
        "decrease volume to minimum"
    ]:
        set_volume(0)
        return True

    if text in ["mute", "mute volume", "silence"]:
        mute_volume()
        return True

    if text in ["unmute", "unmute volume"]:
        unmute_volume()
        return True

    if text in [
        "volume up",
        "increase volume",
        "turn volume up"
    ]:
        increase_volume(10)
        return True

    if text in [
        "volume down",
        "decrease volume",
        "turn volume down"
    ]:
        decrease_volume(10)
        return True

    if text in [
        "what is my volume",
        "current volume",
        "what is the volume",
        "check volume"
    ]:
        speak(f"Current volume is {get_volume()} percent.")
        return True

    # ========================================================
    # REELS AND SHORTS COMMANDS
    # ========================================================

    if text in [
        "next",
        "go next",
        "next reel",
        "next real",
        "next reels",
        "next short",
        "next shorts",
        "next video",
        "scroll next",
        "scroll next reel",
        "scroll to next reel",
        "scroll down"
    ]:
        scroll_reel_down()
        return True

    if text in [
        "previous",
        "go previous",
        "previous reel",
        "previous real",
        "previous reels",
        "previous short",
        "previous shorts",
        "previous video",
        "scroll previous",
        "scroll to previous reel",
        "scroll up"
    ]:
        scroll_reel_up()
        return True

    if text in [
        "scroll down more",
        "scroll further down"
    ]:
        scroll_reel_down_more()
        return True

    if text in [
        "scroll up more",
        "scroll further up"
    ]:
        scroll_reel_up_more()
        return True

    # ========================================================
    # SPECIAL WEBSITE PAGES
    # ========================================================

    if text in [
        "open youtube shorts",
        "youtube shorts",
        "start youtube shorts",
        "open shorts"
    ]:
        open_youtube_shorts()
        return True

    if text in [
        "open instagram reels",
        "instagram reels",
        "start instagram reels",
        "open reels"
    ]:
        open_instagram_reels()
        return True

    # ========================================================
    # BROWSER CONTROL
    # ========================================================

    if text in [
        "close previous tab",
        "close the previous tab",
        "close last tab",
        "close the last tab"
    ]:
        close_previous_tab()
        return True

    if text in [
        "close tab",
        "close this tab",
        "close current tab"
    ]:
        close_browser_tab()
        return True

    if text in [
        "close all tabs",
        "close all browser tabs"
    ]:
        close_all_tabs()
        return True

    if text in [
        "next tab",
        "switch tab",
        "change tab"
    ]:
        switch_tab()
        return True

    if text in [
        "previous tab",
        "go to previous tab"
    ]:
        previous_tab()
        return True

    if text in [
        "reopen tab",
        "restore tab",
        "open closed tab"
    ]:
        reopen_tab()
        return True

    if text in [
        "refresh",
        "refresh page",
        "reload page"
    ]:
        refresh_browser()
        return True

    if text in [
        "new tab",
        "open new tab"
    ]:
        new_browser_tab()
        return True

    if text in [
        "browser home",
        "go to browser home"
    ]:
        browser_home()
        return True

    # ========================================================
    # BLUETOOTH CONTROL
    # ========================================================

    if text in [
        "open bluetooth",
        "bluetooth settings",
        "turn on bluetooth",
        "connect bluetooth",
        "pair bluetooth",
        "bluetooth"
    ]:
        bluetooth_help()
        return True

    if text in [
        "device manager",
        "open device manager"
    ]:
        open_device_manager()
        return True

    # ========================================================
    # VIDEO PLAYBACK CONTROL
    # ========================================================

    if text in [
        "resume video",
        "play video",
        "continue video",
        "unpause video",
        "resume the video",
        "continue the video",
        "play the video"
    ]:
        resume_video()
        return True

    if text in [
        "pause video",
        "pause the video",
        "stop video",
        "stop the video"
    ]:
        pause_video()
        return True

    # ========================================================
    # MEDIA CONTROL
    # ========================================================

    if text in [
        "pause music",
        "pause",
        "stop music",
        "stop song",
        "pause song",
        "play music",
        "resume music"
    ]:
        play_pause_media()
        return True

    if text in [
        "next track",
        "next music",
        "skip song"
    ]:
        next_media()
        return True

    if text in [
        "previous track",
        "previous music"
    ]:
        previous_media()
        return True

    # ========================================================
    # CONVERSATION
    # ========================================================

    if conversation_response(text):
        return True

    if text in [
        "tell me a joke",
        "make me laugh"
    ]:
        tell_joke()
        return True

    if text in [
        "i am bored",
        "i'm bored"
    ]:
        play_random_video()
        return True

    if text in [
        "what can you do",
        "help me"
    ]:
        show_commands()
        return True

    # ========================================================
    # MUSIC MOODS
    # ========================================================

    for mood in MUSIC_LIBRARY:

        if (
            f"play {mood} music" in text
            or f"play {mood} songs" in text
            or f"{mood} songs" == text
        ):
            play_music_mood(mood)
            return True

    if text in [
        "next song",
        "play next",
        "another song"
    ]:
        play_next_song()
        return True

    # ========================================================
    # OPEN/PLAY A NAMED YOUTUBE VIDEO
    # ========================================================

    youtube_video_patterns = [
        r"^(?:open|find|show) (?:the )?youtube video (?:of |about )?(.+)$",
        r"^(?:play|watch) (.+?) on youtube$",
        r"^youtube (?:video )?(.+)$",
        r"^(?:open|search) youtube for (.+)$"
    ]
    for pattern in youtube_video_patterns:
        match = re.match(pattern, text)
        if match:
            open_youtube_video(match.group(1))
            return True

    # ========================================================
    # SPECIFIC SONG
    # ========================================================

    patterns = [
        r"^(?:play|put on|listen to)\s+(.+)$",
        r"^i want to listen to\s+(.+)$",
        r"^play the song\s+(.+)$"
    ]

    for pattern in patterns:
        match = re.match(pattern, text)

        if match:
            song = match.group(1).strip()

            if song not in ["music", "songs"]:
                play_song(song)
                return True

    # ========================================================
    # WEBSITE CONTROL
    # ========================================================

    for name in sorted(WEBSITES, key=len, reverse=True):

        if text in [
            "open " + name,
            "go to " + name,
            "launch " + name,
            "visit " + name,
            "start " + name
        ]:
            open_website(name)
            return True

    # ========================================================
    # APPLICATION CONTROL
    # ========================================================

    for name in sorted(APPS, key=len, reverse=True):

        if text in [
            "open " + name,
            "launch " + name,
            "start " + name
        ]:
            open_app(name)
            return True

    # ========================================================
    # FOLDER CONTROL
    # ========================================================

    for name in FOLDERS:

        if text in [
            "open " + name,
            "show " + name,
            "open my " + name
        ]:
            open_folder(name)
            return True

    # ========================================================
    # SEARCH WINDOWS FOR ANY INSTALLED APP / FILE / FOLDER
    # ========================================================

    local_find = re.match(
        r"^(?:find|search) (.+?) (?:on my pc|on this pc|in my computer)$",
        text
    )
    if local_find:
        target = local_find.group(1).strip()
        if os.name == "nt":
            try:
                os.startfile("search-ms:query=" + urllib.parse.quote(target))
                speak("Searching your computer for " + target)
            except Exception as error:
                print("PC search error:", error)
                speak("I could not start Windows Search.")
        else:
            speak("Local Windows search is available on Windows.")
        return True

    # ========================================================
    # UNIVERSAL OPEN COMMAND (LOCAL FIRST, WEB SEARCH FALLBACK)
    # ========================================================

    website_name_match = re.match(r"^(?:open|go to|visit) website (.+)$", text)
    if website_name_match:
        google_search(website_name_match.group(1).strip() + " official website")
        return True

    open_match = re.match(
        r"^(?:open|launch|start|show|go to|visit)\s+(.+)$",
        text
    )
    if open_match:
        target = open_match.group(1).strip()
        # Do not route browser tab commands or special pages here; those have
        # already been handled above. Unknown targets are searched locally,
        # then online, instead of falling through to a slow AI guess.
        if target in ["a new tab", "new tab"]:
            new_browser_tab()
        else:
            open_anything(target)
        return True

    # ========================================================
    # GOOGLE SEARCH
    # ========================================================

    if text.startswith("search google for "):
        google_search(
            text.replace("search google for ", "", 1)
        )
        return True

    if text.startswith("google "):
        google_search(
            text.replace("google ", "", 1)
        )
        return True

    if text.startswith("search for "):
        google_search(
            text.replace("search for ", "", 1)
        )
        return True

    # ========================================================
    # YOUTUBE SEARCH
    # ========================================================

    if text.startswith("search youtube for "):
        youtube_search(
            text.replace("search youtube for ", "", 1)
        )
        return True

    # ========================================================
    # COMPUTER CLEANING
    # ========================================================

    if text in [
        "clean my computer",
        "clean my pc",
        "clean temporary files",
        "remove temporary files",
        "free up space"
    ]:
        clean_temp_files()
        return True

    # ========================================================
    # COMPUTER STATUS
    # ========================================================

    if text in [
        "computer status",
        "check my computer",
        "how is the computer"
    ]:
        computer_status()
        return True

    # ========================================================
    # SCREENSHOT
    # ========================================================

    if text in [
        "take screenshot",
        "capture screen"
    ]:
        take_screenshot()
        return True

    # ========================================================
    # LOCK COMPUTER
    # ========================================================

    if text in [
        "lock computer",
        "lock my pc"
    ]:
        lock_computer()
        return True

    # ========================================================
    # CLOSE WINDOW
    # ========================================================

    if text in [
        "close this window",
        "close current window"
    ]:
        close_current_window()
        return True

    # ========================================================
    # TYPE TEXT
    # ========================================================

    if text.startswith(("type ", "write ")):
        # Type into the currently focused field only. Do not open an app,
        # switch windows, or require the user to name the website/app.
        # Extract from the original speech so capitals are not lost.
        type_request = original_command
        type_request = re.sub(
            r"^(?:(?:hey\s+)?jarvis[ ,]*)?",
            "",
            type_request,
            flags=re.IGNORECASE,
        )
        type_request = re.sub(
            r"^(?:please\s+|can you\s+|could you\s+|would you\s+)?",
            "",
            type_request,
            flags=re.IGNORECASE,
        )
        type_request = re.sub(r"^(?:type|write)\s+", "", type_request, count=1, flags=re.IGNORECASE)
        type_request = type_request.strip()
        type_text(type_request)
        return True

    # ========================================================
    # KEYBOARD CONTROL
    # ========================================================

    if text.startswith("press "):
        press_key(
            text.replace("press ", "", 1)
        )
        return True

    # ========================================================
    # TIME
    # ========================================================

    if text in [
        "what time",
        "what is the time",
        "time"
    ]:
        tell_time()
        return True

    # ========================================================
    # DATE
    # ========================================================

    if text in [
        "what date",
        "today's date",
        "date"
    ]:
        tell_date()
        return True

    # Existing fixed commands get first priority. Only unknown or naturally
    # phrased English requests are sent to online AI for interpretation.

    if _allow_ai:
        ai_result = offline_ai_understand(command)

        if ai_result:
            if ai_result.startswith("COMMAND:"):
                canonical_command = ai_result[len("COMMAND:"):].strip()
                if canonical_command:
                    remember_ai_turn(command, canonical_command)
                    result = smart_decision(canonical_command, _allow_ai=False)
                    if result is True or result == "EXIT":
                        return result

            elif ai_result.startswith("CHAT:"):
                reply = ai_result[len("CHAT:"):].strip()
                if reply:
                    speak(reply)
                    remember_ai_turn(command, reply)
                    return True

            elif ai_result.startswith("ASK:"):
                question = ai_result[len("ASK:"):].strip()
                if question:
                    speak(question)
                    remember_ai_turn(command, question)
                    return True

    return False


# ============================================================
# COMMAND HELP
# ============================================================

def show_commands():

    commands = """
================ JARVIS COMMANDS ================

SCREEN GUARDIAN:
Start screen guardian; Stop screen guardian; Screen guardian status.
Say guardian approve undo/escape only after JARVIS asks; say guardian deny to refuse.
The Guardian sends periodic screen images to Google Gemini when enabled. Set GEMINI_API_KEY first.

LOCAL AI:
JARVIS uses its built-in Python intent engine; no OpenAI, Ollama, or hosted AI brain is required.
It can interpret supported everyday English phrases and learn custom command phrases.
Python project templates currently include Snake, Calculator, Tic Tac Toe, Number Guessing,
Password Generator, and To-Do Manager. Other requests receive a starter template.
GAME CREATOR:\nMake a Snake game\nCreate a racing game\nMake a shooting game\nCreate a 3D game\nImprove my game with better graphics\n\nWebsite builder: say "Create an animated website for a gaming brand" or describe any site.
JARVIS uses Google's Gemini online coding AI to choose the best stack: HTML/CSS/JavaScript, React,
React + TypeScript, Vue, Svelte, or Three.js for 3D. It builds responsive pages,
animations, interactions, project files and a README inside generated_websites,
opens the project in Visual Studio Code (if installed), and starts a browser preview.

WEBSITES:
Open YouTube
Open Google
Open Instagram
Open Gmail
Open ChatGPT
Open any website or say its web address
Open Recycle Bin / This PC / Settings
Open any installed app by its Start Menu name
Open a file or folder by its path or name

YOUTUBE AND INSTAGRAM:
Open YouTube Shorts
Open Instagram Reels

APPLICATIONS:
Open Notepad
Open Calculator
Open Paint
Open Task Manager

BROWSER:
Close this tab
Close previous tab
Close all tabs
Next tab
Previous tab
Reopen tab
Refresh page
New tab

REELS AND SHORTS:
Next
Next reel
Next real
Previous
Previous reel
Next short
Previous short
Scroll down
Scroll up
Scroll down more
Scroll up more

VIDEO:
Resume video
Play video
Continue video
Unpause video
Pause video

VOLUME:
Set volume to 10
Set volume to 50
Increase volume to 80
Decrease volume to 20
Increase volume by 10
Decrease volume by 10
Volume up
Volume down
Maximum volume
Minimum volume
Mute volume
Unmute volume
What is my volume?

BLUETOOTH / WINDOWS SETTINGS:
Open Bluetooth settings
Open Wi-Fi settings
Open network settings
Open display settings
Open sound settings
Open Windows Update
Open installed apps
Open privacy settings
Open storage settings
Device Manager

BRIGHTNESS / BATTERY:
Brightness up
Brightness down
Set brightness to 60 percent
Battery status

KEYBOARD SHORTCUTS (works in the currently focused app):
Copy / Paste / Cut
Select all
Undo / Redo
Save / Find / Print
Snip screen

MEDIA:
Pause music
Stop music
Next track
Previous track

MUSIC:
Play romantic music
Play sad music
Play English music
Play energetic music
Play a specific song

COMPUTER:
Clean my computer
Check my computer
Take screenshot
Lock computer
Close this window

SEARCH:
Search Google for something
Search YouTube for something
Play or watch [video name] on YouTube
Open YouTube video [video name]

MEMORY:
Remember that my favorite color is blue
What do you remember

REMINDERS:
Remind me to take a break in 30 minutes

SCREEN / DASHBOARD:
Read my screen (requires Tesseract OCR + pytesseract)
Open JARVIS dashboard

WINDOW CONTROL:
Minimize window
Maximize window
Switch window
Show desktop

WEB:
Search the web for <query>

OTHER:
Tell me a joke
What time
What date
Goodbye


"""

    print(commands)
    speak("I have printed all commands on your screen.")



# ============================================================
# LOCAL-FIRST AI BRAIN AND OFFLINE PYTHON CODE GENERATOR
# ============================================================
# This layer uses only Python's standard library. It does not call OpenAI,
# Ollama, or another hosted AI service. Existing JARVIS command handlers are
# deliberately left intact and remain responsible for performing actions.

LOCAL_AI_VERSION = "1.0"
LEARNED_COMMANDS_FILE = DATA_DIR / "learned_commands.json"


def _normalise_ai_text(value):
    value = str(value or "").lower().strip()
    value = re.sub(r"[^a-z0-9%._:/ -]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _load_learned_commands():
    data = _load_json(LEARNED_COMMANDS_FILE, {})
    return data if isinstance(data, dict) else {}


def learn_command_phrase(phrase, canonical_command):
    '''Save a user-approved phrase-to-command mapping locally.'''
    phrase = _normalise_ai_text(phrase)
    canonical_command = str(canonical_command or "").strip()
    if not phrase or not canonical_command:
        return False
    data = _load_learned_commands()
    data[phrase] = canonical_command
    _save_json(LEARNED_COMMANDS_FILE, data)
    speak("I learned that command phrase.")
    return True


def _get_local_llm():
    """Load the local GGUF model once. Returns None if it is not installed."""
    global _LOCAL_LLM
    if Llama is None or not LOCAL_MODEL_PATH.is_file():
        return None
    if _LOCAL_LLM is not None:
        return _LOCAL_LLM
    with _LOCAL_LLM_LOCK:
        if _LOCAL_LLM is not None:
            return _LOCAL_LLM
        try:
            cpu_count = os.cpu_count() or 4
            _LOCAL_LLM = Llama(
                model_path=str(LOCAL_MODEL_PATH),
                n_ctx=LOCAL_MODEL_CONTEXT,
                n_threads=max(2, cpu_count - 1),
                n_gpu_layers=0,
                verbose=False,
            )
            print("JARVIS local AI model loaded.")
        except Exception as error:
            print("Local AI model could not load:", error)
            return None
    return _LOCAL_LLM


def _ai_command_is_allowed(command):
    """Allow the model to route only to existing, bounded JARVIS commands."""
    value = _normalise_ai_text(command)
    blocked = (
        "delete ", "remove ", "format ", "shutdown", "restart computer",
        "uninstall ", "install software", "send message", "send email",
        "buy ", "purchase ", "transfer money", "run powershell",
        "run cmd", "execute code", "change password", "share password",
    )
    if any(word in value for word in blocked):
        return False
    allowed_patterns = (
        r"^open .{1,120}$",
        r"^search (?:google|the web|web|internet|youtube) for .{1,160}$",
        r"^(?:play|watch) .{1,160} on youtube$",
        r"^(?:volume up|volume down|mute volume|unmute volume|set volume to \d{1,3})$",
        r"^(?:pause video|resume video|pause music|stop music|next track|previous track)$",
        r"^(?:next|next reel|previous|previous reel|scroll up|scroll down|refresh page|new tab|close this tab)$",
        r"^(?:take screenshot|computer status|show commands|help|what is the time|today's date|battery status|battery level)$",
        r"^(?:open (?:settings|wifi settings|network settings|display settings|sound settings|bluetooth settings|windows update|storage settings|privacy settings|installed apps))$",
        r"^(?:brightness up|brightness down|set brightness to \d{1,3}|copy|paste|cut|select all|undo|redo|save|find|print|snip screen)$",
        r"^(?:type|write) .{1,500}$",
    )
    return any(re.match(pattern, value) for pattern in allowed_patterns)


def _local_model_understand(command):
    """Use the local model for conversation or safe translation to an existing command."""
    model = _get_local_llm()
    if model is None:
        return None

    system_prompt = """You are the language and reasoning layer for a Windows desktop assistant named JARVIS.
Return exactly one JSON object and no markdown, using one of these formats:
{"type":"chat","text":"short helpful answer"}
{"type":"command","text":"one existing JARVIS command in plain English"}
{"type":"ask","text":"one concise clarification question"}

You may translate a request only into an existing capability: open a website/app/file/folder; search Google, the web, or YouTube; play/watch a YouTube query; volume controls; basic browser tab/navigation controls; pause/resume media; type dictated text into the currently focused field; screenshot; computer status; time/date; show commands; open Windows Settings pages; adjust supported screen brightness; report battery status; or use the safe keyboard shortcuts copy, paste, cut, select all, undo, redo, save, find, print, and screen snip.
Do not claim you have performed an action. Never invent access to websites, private accounts, files, cameras, or devices. Never create, delete, send, purchase, install, transfer, shut down, or execute code/commands. For unsupported requests, respond with type=chat explaining the limitation or type=ask for clarification. Keep answers concise. The user speaks English."""
    try:
        result = model.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": str(command)[:1500]},
            ],
            temperature=0.2,
            max_tokens=220,
        )
        content = result["choices"][0]["message"]["content"].strip()
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group(0))
        kind = str(data.get("type", "")).lower()
        answer = str(data.get("text", "")).strip()
        if not answer:
            return None
        if kind == "command" and _ai_command_is_allowed(answer):
            return "COMMAND: " + answer
        if kind == "ask":
            return "ASK: " + answer
        if kind == "chat":
            return "CHAT: " + answer
    except Exception as error:
        print("Local AI response error:", error)
    return None


def offline_ai_understand(command):
    '''Small, transparent local intent interpreter; no model/API/network.'''
    raw = str(command or "").strip()
    value = _normalise_ai_text(clean_command(raw))
    if not value:
        return None

    # User-defined phrase mappings are checked before built-in paraphrases.
    learned = _load_learned_commands()
    if value in learned:
        return "COMMAND: " + learned[value]

    # Explicit, low-risk paraphrases for existing JARVIS capabilities.
    rules = [
        (r"^(?:open|launch|start|go to) (youtube|google|instagram|facebook|whatsapp|gmail|chatgpt|spotify|netflix|amazon|flipkart|reddit|linkedin|github|canva)$", None),
        (r"^(?:search the web for|search internet for|look up) .{1,160}$", None),
        (r"^(?:launch|start|go to) youtube$", "open youtube"),
        (r"^(?:launch|start|go to) google$", "open google"),
        (r"^(?:bring up|show me|launch) (notepad|calculator|paint|task manager)$", None),
        (r"^(?:turn|switch) (?:the )?volume up$", "volume up"),
        (r"^(?:turn|switch) (?:the )?volume down$", "volume down"),
        (r"^(?:make it louder|a little louder)$", "volume up"),
        (r"^(?:make it quieter|a little quieter)$", "volume down"),
        (r"^(?:stop|pause) the video$", "pause video"),
        (r"^(?:continue|carry on) the video$", "resume video"),
        (r"^(?:what time is it|tell me the time)$", "what is the time"),
        (r"^(?:what day is it|tell me today's date)$", "today's date"),
        (r"^(?:take a picture of my screen|capture my screen)$", "take screenshot"),
        (r"^(?:show|check) my computer status$", "computer status"),
        (r"^(?:check|show) task manager performance$", "check task manager performance"),
        (r"^(?:optimise|optimize) windows? for fast performance$", "optimise windows for fast performance"),
        (r"^(?:optimise|optimize) my pc$", "optimise my pc"),
        (r"^(?:check|show) cpu usage$", "check cpu usage"),
        (r"^(?:check|show) ram usage$", "check ram usage"),
        (r"^(?:check|show) startup apps$", "check startup apps"),
        (r"^(?:check|show) system uptime$", "check system uptime"),
        (r"^(?:open|show) bluetooth settings$", "open bluetooth"),
        (r"^(?:open|show) device manager$", "device manager"),
        (r"^(?:show|open) (?:my )?wifi options$", "open wifi settings"),
        (r"^(?:show|open) (?:my )?display options$", "open display settings"),
        (r"^(?:show|open) audio options$", "open sound settings"),
        (r"^(?:make the screen brighter|brighten the screen)$", "brightness up"),
        (r"^(?:dim the screen|make the screen darker)$", "brightness down"),
        (r"^(?:how much charge do i have|tell me my battery level)$", "battery status"),
        (r"^(?:copy the selected item|copy selected text)$", "copy"),
        (r"^(?:paste the copied item|paste clipboard)$", "paste"),
        (r"^(?:save this|save the current file)$", "save"),
        (r"^(?:what can you do|show your commands|list commands)$", "help"),
    ]
    for pattern, canonical in rules:
        match = re.match(pattern, value)
        if match:
            if canonical is None:
                if match.lastindex:
                    captured = match.group(1)
                    if captured and captured.lower() in {"youtube", "google", "instagram", "facebook", "whatsapp", "gmail", "chatgpt", "spotify", "netflix", "amazon", "flipkart", "reddit", "linkedin", "github", "canva"}:
                        canonical = "open " + captured
                    else:
                        canonical = value
                else:
                    canonical = value
            return "COMMAND: " + canonical

    # Simple local conversation. Keep this intentionally honest and bounded.
    if value in {"hello", "hi", "hey", "good morning", "good afternoon", "good evening"}:
        return "CHAT: Hello! I am ready to help."
    if "how are you" in value:
        return "CHAT: I am running normally and ready to help."
    if value in {"who are you", "what are you", "what is your name"}:
        return "CHAT: I am JARVIS, your Python desktop assistant."
    if "thank" in value:
        return "CHAT: You are welcome."
    if value in {"are you intelligent", "are you smart"}:
        return "CHAT: I can understand supported commands, remember approved phrases, and improve as we add capabilities. My offline reasoning is rule-based, not human-level."
    if value in {"can you think", "can you reason", "do you have human level intelligence", "are you as intelligent as chatgpt"}:
        return "CHAT: I can make rule-based decisions and plan sequences of supported tasks. I am not human-level intelligence and I do not have ChatGPT-level knowledge offline."
    if value in {"what can you plan", "show planning abilities", "how do you reason"}:
        return "CHAT: I can plan clear sequences such as opening an app and then searching the web. I check that every step matches an existing safe command before starting."

    # Use the local language model only after the transparent built-in rules.
    # If no GGUF model is installed, JARVIS remains fully usable with its existing commands.
    model_result = _local_model_understand(raw)
    if model_result:
        return model_result

    return None



def _premium_game_source(request):
    'Build polished Pygame arcade games with a 60 FPS loop, layered backgrounds, glow, particles and HUD.'
    value = _normalise_ai_text(request)
    mode = "snake" if re.search(r"\bsnake\b", value) else (
        "racing" if re.search(r"\b(racing|race car|car race|car racing)\b", value) else (
            "shooter" if re.search(r"\b(shooting|shooter|space shooter|space battle)\b", value) else ""
        )
    )
    if not mode:
        return None
    # The mode is a fixed, validated token, never user-provided Python.
    return r'''import math, random, pygame
pygame.init()
W, H = 1000, 700
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("JARVIS ARCADE | ''' + mode.upper() + r'''")
clock = pygame.time.Clock()
font = pygame.font.SysFont("segoeui", 23, bold=True)
small = pygame.font.SysFont("segoeui", 15)
big = pygame.font.SysFont("segoeui", 58, bold=True)
MODE = "''' + mode + r'''"
particles = []
stars = [[random.randrange(W), random.randrange(H), random.choice((1,1,2,3)), random.uniform(.5,2)] for _ in range(130)]

def burst(x, y, color):
    for _ in range(24):
        a = random.random()*math.tau; v = random.uniform(1,5)
        particles.append([x,y,math.cos(a)*v,math.sin(a)*v,random.randint(18,36),color])

def reset():
    global snake, direction, pending, food, player, enemies, bullets, score, alive, last_step, frame, paused, health
    snake=[(12,14),(11,14),(10,14)]; direction=(1,0); pending=(1,0)
    food=(random.randrange(40),random.randrange(28))
    player=[W//2,H-100]; enemies=[]; bullets=[]
    score=0; alive=True; last_step=pygame.time.get_ticks(); frame=0; paused=False; health=3
    particles.clear()

def label(text, f, color, center):
    image=f.render(text,True,color); screen.blit(image,image.get_rect(center=center))

def draw_particles():
    for p in particles[:]:
        p[0]+=p[2]; p[1]+=p[3]; p[4]-=1
        if p[4]<=0: particles.remove(p); continue
        pygame.draw.circle(screen,p[5],(int(p[0]),int(p[1])),max(1,p[4]//9))

def draw():
    screen.fill((5,10,25))
    if MODE=="snake":
        for y in range(0,H,25): pygame.draw.line(screen,(14,28,48),(0,y),(W,y))
        for x in range(0,W,25): pygame.draw.line(screen,(14,28,48),(x,0),(x,H))
        pygame.draw.rect(screen,(34,75,100),(0,0,1000,700),3,border_radius=10)
        fx,fy=food; cx,cy=fx*25+12,fy*25+12
        pygame.draw.circle(screen,(95,20,70),(cx,cy),21)
        pygame.draw.circle(screen,(255,75,145),(cx,cy),10)
        for i,(x,y) in enumerate(reversed(snake)):
            r=pygame.Rect(x*25+3,y*25+3,19,19)
            pygame.draw.rect(screen,(34,190,165) if i else (105,255,220),r,border_radius=7)
    elif MODE=="racing":
        for i in range(22):
            bh=60+(i*41)%145; x=i*48
            pygame.draw.rect(screen,(12,32,48),(x,245-bh,34,bh))
        pygame.draw.polygon(screen,(27,39,57),[(W//2-220,0),(W//2+220,0),(W//2+440,H),(W//2-440,H)])
        pygame.draw.polygon(screen,(100,180,205),[(W//2-220,0),(W//2+220,0),(W//2+440,H),(W//2-440,H)],4)
        for y in range(-90,H+90,100):
            yy=(y+frame*9)%(H+90)-45
            for side in (-1,1):
                xx=W//2+side*int(75+yy/H*150)
                pygame.draw.line(screen,(135,205,220),(xx,yy),(xx,yy+42),max(2,int(3+yy/H*4)))
        for ex,ey in enemies:
            pygame.draw.rect(screen,(12,18,30),(ex-32,ey-43,64,88),border_radius=13)
            pygame.draw.rect(screen,(255,100,115),(ex-25,ey-40,50,78),border_radius=11)
            pygame.draw.rect(screen,(160,225,255),(ex-17,ey-26,34,23),border_radius=6)
        pygame.draw.rect(screen,(12,18,30),(player[0]-35,player[1]-48,70,96),border_radius=15)
        pygame.draw.rect(screen,(40,215,240),(player[0]-29,player[1]-45,58,88),border_radius=13)
        pygame.draw.rect(screen,(175,235,255),(player[0]-19,player[1]-31,38,25),border_radius=7)
    else:
        for x,y,size,speed in stars:
            pygame.draw.circle(screen,(100+size*35,140+size*30,210),(int(x),int(y)),size)
        for ex,ey,hp in enemies:
            pygame.draw.polygon(screen,(255,75,130),[(ex,ey+22),(ex-25,ey-16),(ex,ey-5),(ex+25,ey-16)])
            pygame.draw.circle(screen,(255,220,240),(int(ex),int(ey)),5)
        for bx,by in bullets:
            pygame.draw.line(screen,(90,245,255),(bx,by+10),(bx,by-12),5)
        x,y=player
        pygame.draw.circle(screen,(10,90,140),(int(x),int(y)),42)
        pygame.draw.polygon(screen,(35,215,245),[(x,y-38),(x-30,y+28),(x,y+14),(x+30,y+28)])
        pygame.draw.polygon(screen,(220,250,255),[(x,y-27),(x-8,y+8),(x,y+3),(x+8,y+8)])
    draw_particles()
    pygame.draw.rect(screen,(12,24,43),(18,15,270,62),border_radius=15)
    label(f"SCORE  {score:05d}",font,(110,240,255),(153,46))
    if MODE=="shooter": label("HULL  "+"◆ "*health,small,(255,120,160),(85,68))
    help_text={"snake":"ARROWS / WASD • P PAUSE • SPACE RESTART",
               "racing":"A/D OR ARROWS TO DRIVE • SPACE RETRY",
               "shooter":"MOUSE / ARROWS TO MOVE • SPACE TO FIRE"}[MODE]
    label(help_text,small,(160,185,210),(W//2,H-22))
    if not alive:
        shade=pygame.Surface((W,H),pygame.SRCALPHA); shade.fill((0,0,12,190)); screen.blit(shade,(0,0))
        label("GAME OVER",big,(255,90,145),(W//2,H//2-30))
        label(f"FINAL SCORE {score}  •  PRESS SPACE",font,(240,245,255),(W//2,H//2+35))
    elif paused:
        label("PAUSED",big,(100,240,230),(W//2,H//2))

reset()
running=True
while running:
    dt=min(clock.tick(60)/16.666,2.0)
    now=pygame.time.get_ticks()
    for event in pygame.event.get():
        if event.type==pygame.QUIT: running=False
        elif event.type==pygame.KEYDOWN:
            if event.key==pygame.K_ESCAPE: running=False
            elif event.key==pygame.K_SPACE and not alive: reset()
            elif event.key==pygame.K_p and MODE=="snake" and alive: paused=not paused
            elif MODE=="snake":
                moves={pygame.K_UP:(0,-1),pygame.K_w:(0,-1),pygame.K_DOWN:(0,1),pygame.K_s:(0,1),
                       pygame.K_LEFT:(-1,0),pygame.K_a:(-1,0),pygame.K_RIGHT:(1,0),pygame.K_d:(1,0)}
                move=moves.get(event.key)
                if move and move!=(-direction[0],-direction[1]): pending=move
    if alive and not paused:
        frame+=1
        keys=pygame.key.get_pressed()
        if MODE=="snake" and now-last_step>=max(60,112-score//5):
            direction=pending; x,y=snake[0]; head=(x+direction[0],y+direction[1])
            eating=head==food; body=snake if eating else snake[:-1]
            if head[0]<0 or head[0]>=40 or head[1]<0 or head[1]>=28 or head in body: alive=False
            else:
                snake.insert(0,head)
                if eating:
                    score+=10; burst(head[0]*25+12,head[1]*25+12,(70,255,210))
                    empty=[(x,y) for x in range(40) for y in range(28) if (x,y) not in snake]
                    if empty: food=random.choice(empty)
                else: snake.pop()
            last_step=now
        elif MODE=="racing":
            if keys[pygame.K_LEFT] or keys[pygame.K_a]: player[0]-=8*dt
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]: player[0]+=8*dt
            player[0]=max(W//2-185,min(W//2+185,player[0]))
            if frame%max(14,38-score//80)==0: enemies.append([W//2+random.choice((-130,0,130))+random.randint(-20,20),-100])
            for enemy in enemies[:]:
                enemy[1]+=(7+score/400)*dt*2.3
                if abs(enemy[0]-player[0])<48 and H-170<enemy[1]<H-55:
                    alive=False; burst(player[0],player[1],(255,130,90))
                elif enemy[1]>H+70: enemies.remove(enemy); score+=10
        else:
            if keys[pygame.K_LEFT] or keys[pygame.K_a]: player[0]-=8*dt
            if keys[pygame.K_RIGHT] or keys[pygame.K_d]: player[0]+=8*dt
            if keys[pygame.K_UP] or keys[pygame.K_w]: player[1]-=7*dt
            if keys[pygame.K_DOWN] or keys[pygame.K_s]: player[1]+=7*dt
            mx,my=pygame.mouse.get_pos()
            if pygame.mouse.get_focused() and pygame.mouse.get_pressed()[0]:
                player[0]+=(mx-player[0])*.12; player[1]+=(my-player[1])*.12
            player[0]=max(35,min(W-35,player[0])); player[1]=max(55,min(H-45,player[1]))
            if (keys[pygame.K_SPACE] or pygame.mouse.get_pressed()[0]) and frame%9==0:
                bullets.append([player[0],player[1]-35])
            if frame%34==0: enemies.append([random.randint(35,W-35),-30,1])
            for bullet in bullets: bullet[1]-=13*dt
            bullets=[b for b in bullets if b[1]>-30]
            for enemy in enemies[:]:
                enemy[1]+=(3.5+min(5,score/180))*dt
                hit=next((b for b in bullets if abs(b[0]-enemy[0])<28 and abs(b[1]-enemy[1])<28),None)
                if hit:
                    bullets.remove(hit); enemies.remove(enemy); score+=10; burst(enemy[0],enemy[1],(255,90,160))
                elif abs(enemy[0]-player[0])<36 and abs(enemy[1]-player[1])<36:
                    enemies.remove(enemy); health-=1; burst(player[0],player[1],(70,220,255))
                    if health<=0: alive=False
                elif enemy[1]>H+30:
                    enemies.remove(enemy); health-=1
                    if health<=0: alive=False
    for star in stars: star[1]=(star[1]+star[3]*dt*2.2)%(H+1)
    draw(); pygame.display.flip()
pygame.quit()
'''
def _python_program_source(request):
    '''Return complete offline starter programs for known project types.'''
    value = _normalise_ai_text(request)
    premium_source = _premium_game_source(request)
    if premium_source:
        return premium_source
    if re.search(r"\b(3d|three dimensional|three-dimensional)\b", value):
        return '# 3D game created by JARVIS using the Ursina engine.\n# Install once: py -m pip install ursina\nfrom ursina import *\nfrom random import uniform\n\napp = Ursina()\nwindow.title = "JARVIS 3D - Neon Runner"\nwindow.borderless = False\nwindow.fullscreen = False\nwindow.color = color.rgb(5, 8, 22)\nSky(color=color.rgb(8, 15, 40))\n\nground = Entity(model="plane", scale=(80, 1, 180), position=(0, -1, 35),\n                color=color.rgb(20, 35, 62), collider="box")\nplayer = Entity(model="cube", color=color.azure, scale=(1.2, 1.6, 1.2),\n                position=(0, 0, 0), collider="box")\ncamera.position = (0, 9, -18)\ncamera.rotation_x = 22\nscore = 0\nscore_text = Text(text="SCORE 0", position=(-.85, .45), scale=1.5, color=color.azure)\nhelp_text = Text(text="A/D or arrows to move • Avoid red blocks • ESC to quit",\n                 position=(-.85, -.46), scale=.8, color=color.white)\nobstacles = []\nspawn_timer = 0\n\nfor x in (-4, -2, 0, 2, 4):\n    Entity(model="cube", color=color.rgb(25, 50, 80), scale=(.04, .04, 180),\n           position=(x, -.48, 35))\n\ndef new_obstacle():\n    x = uniform(-4, 4)\n    obstacle = Entity(model="cube", color=color.rgb(255, 75, 110),\n                      scale=(uniform(.8, 1.5), uniform(1, 2.2), 1.2),\n                      position=(x, 0, 55), collider="box")\n    obstacles.append(obstacle)\n\ndef update():\n    global score, spawn_timer\n    if held_keys["a"] or held_keys["left arrow"]:\n        player.x -= time.dt * 6\n    if held_keys["d"] or held_keys["right arrow"]:\n        player.x += time.dt * 6\n    player.x = clamp(player.x, -5, 5)\n    spawn_timer += time.dt\n    if spawn_timer > .8:\n        spawn_timer = 0\n        new_obstacle()\n    for obstacle in obstacles[:]:\n        obstacle.z -= time.dt * (12 + score * .02)\n        if obstacle.intersects(player).hit:\n            Text("GAME OVER", origin=(0, 0), scale=3, background=True)\n            application.pause()\n        if obstacle.z < -15:\n            obstacles.remove(obstacle)\n            destroy(obstacle)\n            score += 1\n            score_text.text = f"SCORE {score}"\n\napp.run()\n'
    if re.search(r"\b(racing|race car|car race|car racing)\b", value):
        return 'import tkinter as tk\nimport random\n\nWIDTH, HEIGHT = 520, 720\n\nclass RacingGame:\n    def __init__(self, root):\n        self.root = root\n        root.title("JARVIS Arcade - Neon Highway")\n        root.resizable(False, False)\n        self.c = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="#101827", highlightthickness=0)\n        self.c.pack()\n        root.bind("<Left>", lambda e: self.move(-1))\n        root.bind("<Right>", lambda e: self.move(1))\n        root.bind("a", lambda e: self.move(-1))\n        root.bind("d", lambda e: self.move(1))\n        root.bind("<space>", lambda e: self.restart() if not self.running else None)\n        self.restart()\n\n    def restart(self):\n        self.player_lane = 1\n        self.obstacles = []\n        self.score = 0\n        self.frame = 0\n        self.running = True\n        self.draw()\n        self.tick()\n\n    def move(self, delta):\n        if self.running:\n            self.player_lane = max(0, min(2, self.player_lane + delta))\n\n    def draw_car(self, x, y, color, label=False):\n        self.c.create_rectangle(x-21, y-35, x+21, y+35, fill=color, outline="#e2e8f0", width=2)\n        self.c.create_rectangle(x-14, y-23, x+14, y-5, fill="#bae6fd", outline="")\n        self.c.create_oval(x-17, y+19, x-8, y+29, fill="#fef08a", outline="")\n        self.c.create_oval(x+8, y+19, x+17, y+29, fill="#fef08a", outline="")\n\n    def draw(self):\n        c = self.c\n        c.delete("all")\n        c.create_rectangle(0, 0, WIDTH, HEIGHT, fill="#14532d", outline="")\n        c.create_rectangle(70, 0, 450, HEIGHT, fill="#263449", outline="")\n        c.create_line(70, 0, 70, HEIGHT, fill="#e2e8f0", width=5)\n        c.create_line(450, 0, 450, HEIGHT, fill="#e2e8f0", width=5)\n        for y in range(-80 + (self.frame*12)%80, HEIGHT, 80):\n            c.create_line(196, y, 196, y+42, fill="#f8fafc", width=4)\n            c.create_line(323, y, 323, y+42, fill="#f8fafc", width=4)\n        c.create_text(18, 18, anchor="nw", text=f"SCORE  {self.score}", fill="#67e8f9",\n                      font=("Segoe UI", 16, "bold"))\n        lane_x = [133, 260, 387]\n        for lane, y in self.obstacles:\n            self.draw_car(lane_x[lane], y, "#f97316")\n        self.draw_car(lane_x[self.player_lane], 610, "#22d3ee")\n        c.create_text(WIDTH//2, 690, text="← → or A / D to steer   •   SPACE to restart",\n                      fill="#cbd5e1", font=("Segoe UI", 10, "bold"))\n\n    def tick(self):\n        if not self.running:\n            return\n        self.frame += 1\n        if self.frame % 28 == 0:\n            self.obstacles.append((random.randrange(3), -45))\n        speed = min(17, 7 + self.score//80)\n        self.obstacles = [(lane, y+speed) for lane, y in self.obstacles if y < HEIGHT+50]\n        for lane, y in self.obstacles:\n            if lane == self.player_lane and 555 < y+35 and y-35 < 645:\n                self.running = False\n                self.draw()\n                self.c.create_text(WIDTH//2, HEIGHT//2, text="CRASH!  •  SPACE TO RETRY",\n                                   fill="#fb7185", font=("Segoe UI", 20, "bold"))\n                return\n        self.score += 1\n        self.draw()\n        self.root.after(30, self.tick)\n\nif __name__ == "__main__":\n    root = tk.Tk()\n    RacingGame(root)\n    root.mainloop()\n'
    if re.search(r"\b(shooting|shooter|space shooter|space battle)\b", value):
        return 'import tkinter as tk\nimport random\n\nW, H = 800, 600\n\nclass SpaceShooter:\n    def __init__(self, root):\n        self.root = root\n        root.title("JARVIS Arcade - Star Defender")\n        root.resizable(False, False)\n        self.c = tk.Canvas(root, width=W, height=H, bg="#050816", highlightthickness=0)\n        self.c.pack()\n        self.root.bind("<Motion>", self.aim)\n        self.root.bind("<Left>", lambda e: self.move(-24))\n        self.root.bind("<Right>", lambda e: self.move(24))\n        self.root.bind("<space>", lambda e: self.fire())\n        self.root.bind("r", lambda e: self.restart() if not self.alive else None)\n        self.restart()\n\n    def restart(self):\n        self.player_x = W//2\n        self.bullets, self.enemies, self.stars = [], [], []\n        self.score, self.frame, self.alive = 0, 0, True\n        for _ in range(75):\n            self.stars.append((random.randrange(W), random.randrange(H), random.choice((1,1,2))))\n        self.draw()\n        self.tick()\n\n    def aim(self, e):\n        if self.alive:\n            self.player_x = max(25, min(W-25, e.x))\n\n    def move(self, dx):\n        if self.alive:\n            self.player_x = max(25, min(W-25, self.player_x+dx))\n\n    def fire(self):\n        if self.alive:\n            self.bullets.append((self.player_x, H-75))\n\n    def draw(self):\n        c = self.c\n        c.delete("all")\n        for x, y, size in self.stars:\n            c.create_oval(x, y, x+size, y+size, fill="#94a3b8", outline="")\n        c.create_text(18, 18, anchor="nw", text=f"STAR DEFENDER   SCORE {self.score}",\n                      fill="#67e8f9", font=("Segoe UI", 16, "bold"))\n        for x, y in self.bullets:\n            c.create_rectangle(x-3, y-12, x+3, y+12, fill="#fde047", outline="")\n        for x, y in self.enemies:\n            c.create_polygon(x, y-18, x-18, y+14, x, y+7, x+18, y+14,\n                             fill="#fb7185", outline="#fecdd3", width=2)\n        x = self.player_x\n        c.create_polygon(x, H-90, x-24, H-45, x, H-56, x+24, H-45,\n                         fill="#22d3ee", outline="#cffafe", width=2)\n        c.create_text(W//2, H-15, text="MOVE MOUSE / ← → TO STEER  •  SPACE TO FIRE",\n                      fill="#94a3b8", font=("Segoe UI", 10, "bold"))\n\n    def tick(self):\n        if not self.alive:\n            return\n        self.frame += 1\n        if self.frame % 32 == 0:\n            self.enemies.append((random.randrange(30, W-30), -20))\n        self.bullets = [(x, y-13) for x, y in self.bullets if y > -20]\n        self.enemies = [(x, y+4+min(5, self.score//100)) for x, y in self.enemies if y < H+25]\n        remaining = []\n        for ex, ey in self.enemies:\n            hit = any(abs(bx-ex) < 22 and abs(by-ey) < 24 for bx, by in self.bullets)\n            if hit:\n                self.score += 10\n                self.bullets = [(bx, by) for bx, by in self.bullets if not (abs(bx-ex)<22 and abs(by-ey)<24)]\n            elif abs(ex-self.player_x) < 25 and ey > H-105:\n                self.alive = False\n            else:\n                remaining.append((ex, ey))\n        self.enemies = remaining\n        self.stars = [(x, (y+2)%H, size) for x, y, size in self.stars]\n        self.draw()\n        if not self.alive:\n            self.c.create_text(W//2, H//2, text="SHIP DESTROYED  •  PRESS R TO RESTART",\n                               fill="#fb7185", font=("Segoe UI", 19, "bold"))\n            return\n        self.root.after(30, self.tick)\n\nif __name__ == "__main__":\n    root = tk.Tk()\n    SpaceShooter(root)\n    root.mainloop()\n'
    if re.search(r"\bsnake\b", value):
        return 'import tkinter as tk\nimport random\n\nW, H, CELL, SPEED = 800, 600, 20, 105\nCOLS, ROWS = W // CELL, H // CELL\n\nclass SnakeGame:\n    def __init__(self, root):\n        self.root = root\n        root.title("JARVIS Arcade - Neon Snake")\n        root.resizable(False, False)\n        self.canvas = tk.Canvas(root, width=W, height=H, bg="#07111f", highlightthickness=0)\n        self.canvas.pack()\n        root.bind("<KeyPress>", self.key)\n        self.restart()\n\n    def restart(self):\n        self.snake = [(10, 15), (9, 15), (8, 15)]\n        self.direction = (1, 0)\n        self.pending = (1, 0)\n        self.food = self.new_food()\n        self.score = 0\n        self.alive = True\n        self.draw()\n        self.tick()\n\n    def new_food(self):\n        while True:\n            p = (random.randrange(COLS), random.randrange(ROWS))\n            if p not in getattr(self, "snake", []):\n                return p\n\n    def key(self, e):\n        k = e.keysym.lower()\n        moves = {"up": (0,-1), "w": (0,-1), "down": (0,1), "s": (0,1),\n                 "left": (-1,0), "a": (-1,0), "right": (1,0), "d": (1,0)}\n        if k in ("space", "r") and not self.alive:\n            self.restart()\n            return\n        move = moves.get(k)\n        if move and move != (-self.direction[0], -self.direction[1]):\n            self.pending = move\n\n    def tick(self):\n        if not self.alive:\n            return\n        self.direction = self.pending\n        x, y = self.snake[0]\n        head = (x + self.direction[0], y + self.direction[1])\n        eating = head == self.food\n        body = self.snake if eating else self.snake[:-1]\n        if head[0] < 0 or head[0] >= COLS or head[1] < 0 or head[1] >= ROWS or head in body:\n            self.alive = False\n            self.draw()\n            self.canvas.create_text(W//2, H//2, text="GAME OVER  •  Press SPACE to restart",\n                                    fill="#fb7185", font=("Segoe UI", 22, "bold"))\n            return\n        self.snake.insert(0, head)\n        if eating:\n            self.score += 10\n            self.food = self.new_food()\n        else:\n            self.snake.pop()\n        self.draw()\n        self.root.after(max(55, SPEED - self.score//8), self.tick)\n\n    def draw(self):\n        c = self.canvas\n        c.delete("all")\n        for x in range(0, W, CELL):\n            c.create_line(x, 0, x, H, fill="#102238")\n        for y in range(0, H, CELL):\n            c.create_line(0, y, W, y, fill="#102238")\n        c.create_text(20, 18, anchor="nw", text=f"SCORE  {self.score}",\n                      fill="#67e8f9", font=("Segoe UI", 16, "bold"))\n        fx, fy = self.food\n        x1, y1 = fx*CELL, fy*CELL\n        c.create_oval(x1+3, y1+3, x1+CELL-3, y1+CELL-3, fill="#fb7185", outline="#fecdd3", width=2)\n        for i, (x, y) in enumerate(self.snake):\n            pad = 2\n            color = "#a7f3d0" if i == 0 else ("#34d399" if i % 2 else "#10b981")\n            c.create_rectangle(x*CELL+pad, y*CELL+pad, (x+1)*CELL-pad, (y+1)*CELL-pad,\n                               fill=color, outline="#064e3b", width=1)\n        c.create_text(W//2, H-18, text="ARROW KEYS / WASD  •  SPACE TO RESTART",\n                      fill="#94a3b8", font=("Segoe UI", 10, "bold"))\n\nif __name__ == "__main__":\n    root = tk.Tk()\n    SnakeGame(root)\n    root.mainloop()\n'
        return '''import tkinter as tk\nimport random\n\nCELL = 20\nCOLS, ROWS = 30, 20\nSPEED_MS = 110\n\nclass SnakeGame:\n    def __init__(self, root):\n        self.root = root\n        root.title("Snake Game")\n        self.canvas = tk.Canvas(root, width=COLS*CELL, height=ROWS*CELL, bg="#111827")\n        self.canvas.pack()\n        self.info = tk.Label(root, text="Arrow keys / WASD to move - Space to restart")\n        self.info.pack()\n        root.bind("<Key>", self.on_key)\n        self.restart()\n\n    def restart(self):\n        self.snake = [(8, 10), (7, 10), (6, 10)]\n        self.direction = (1, 0)\n        self.pending = self.direction\n        self.food = self.new_food()\n        self.score = 0\n        self.running = True\n        self.draw()\n        self.tick()\n\n    def new_food(self):\n        while True:\n            point = (random.randrange(COLS), random.randrange(ROWS))\n            if point not in getattr(self, "snake", []):\n                return point\n\n    def on_key(self, event):\n        key = event.keysym.lower()\n        directions = {"up": (0,-1), "w": (0,-1), "down": (0,1), "s": (0,1),\n                      "left": (-1,0), "a": (-1,0), "right": (1,0), "d": (1,0)}\n        if key == "space" and not self.running:\n            self.restart(); return\n        new_direction = directions.get(key)\n        if new_direction and new_direction != (-self.direction[0], -self.direction[1]):\n            self.pending = new_direction\n\n    def tick(self):\n        if not self.running: return\n        self.direction = self.pending\n        x, y = self.snake[0]\n        head = (x+self.direction[0], y+self.direction[1])\n        eating = head == self.food\n        body = self.snake if eating else self.snake[:-1]\n        if head[0] < 0 or head[0] >= COLS or head[1] < 0 or head[1] >= ROWS or head in body:\n            self.running = False\n            self.info.config(text=f"Game over - Score: {self.score}. Press Space to restart")\n            return\n        self.snake.insert(0, head)\n        if eating:\n            self.score += 1\n            self.food = self.new_food()\n        else:\n            self.snake.pop()\n        self.info.config(text=f"Score: {self.score}   |   Arrow keys / WASD to move")\n        self.draw()\n        self.root.after(SPEED_MS, self.tick)\n\n    def draw(self):\n        self.canvas.delete("all")\n        fx, fy = self.food\n        self.canvas.create_oval(fx*CELL+2, fy*CELL+2, (fx+1)*CELL-2, (fy+1)*CELL-2, fill="#ef4444", outline="")\n        for index, (x, y) in enumerate(self.snake):\n            color = "#34d399" if index == 0 else "#10b981"\n            self.canvas.create_rectangle(x*CELL+1, y*CELL+1, (x+1)*CELL-1, (y+1)*CELL-1, fill=color, outline="")\n\nif __name__ == "__main__":\n    app = tk.Tk()\n    SnakeGame(app)\n    app.mainloop()\n'''
    if "calculator" in value:
        return '''import tkinter as tk\nfrom tkinter import messagebox\n\nroot = tk.Tk()\nroot.title("Python Calculator")\nroot.resizable(False, False)\nexpression = tk.StringVar()\nentry = tk.Entry(root, textvariable=expression, font=("Segoe UI", 20), justify="right", width=18)\nentry.grid(row=0, column=0, columnspan=4, padx=8, pady=8)\n\ndef press(value):\n    expression.set(expression.get() + value)\n\ndef calculate():\n    try:\n        # Only arithmetic characters are allowed; no eval of arbitrary Python.\n        text = expression.get()\n        if not text or any(ch not in "0123456789+-*/(). %" for ch in text):\n            raise ValueError("Only basic arithmetic is supported")\n        result = eval(text, {"__builtins__": {}}, {})\n        expression.set(str(result))\n    except Exception as error:\n        messagebox.showerror("Calculation error", str(error))\n\ndef clear(): expression.set("")\nbuttons = [["7","8","9","/"],["4","5","6","*"],["1","2","3","-"],["0",".","=","+"],["C","(",")","%"]]\nfor r, row in enumerate(buttons, start=1):\n    for c, label in enumerate(row):\n        action = calculate if label == "=" else clear if label == "C" else lambda v=label: press(v)\n        tk.Button(root, text=label, width=5, height=2, font=("Segoe UI", 14), command=action).grid(row=r, column=c, padx=3, pady=3)\nroot.bind("<Return>", lambda event: calculate())\nroot.mainloop()\n'''
    if re.search(r"tic tac toe|tic-tac-toe", value):
        return '''import tkinter as tk\nfrom tkinter import messagebox\n\nclass TicTacToe:\n    def __init__(self, root):\n        self.root = root; root.title("Tic Tac Toe")\n        self.turn = "X"; self.cells = [""] * 9; self.buttons = []\n        for i in range(9):\n            button = tk.Button(root, text="", font=("Segoe UI", 24), width=5, height=2, command=lambda n=i: self.play(n))\n            button.grid(row=i//3, column=i%3); self.buttons.append(button)\n        tk.Button(root, text="New game", command=self.reset).grid(row=3, column=0, columnspan=3, sticky="ew")\n    def play(self, i):\n        if self.cells[i]: return\n        self.cells[i] = self.turn; self.buttons[i].config(text=self.turn, state="disabled")\n        wins = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]\n        if any(all(self.cells[j] == self.turn for j in line) for line in wins):\n            messagebox.showinfo("Tic Tac Toe", self.turn + " wins!"); self.disable(); return\n        if all(self.cells): messagebox.showinfo("Tic Tac Toe", "It's a draw!"); return\n        self.turn = "O" if self.turn == "X" else "X"\n    def disable(self):\n        for button in self.buttons: button.config(state="disabled")\n    def reset(self):\n        self.turn = "X"; self.cells = [""]*9\n        for button in self.buttons: button.config(text="", state="normal")\nif __name__ == "__main__":\n    root = tk.Tk(); TicTacToe(root); root.mainloop()\n'''
    if re.search(r"guess|number game", value):
        return '''import random\n\ndef play():\n    secret = random.randint(1, 100)\n    attempts = 0\n    print("\\nNUMBER GUESSING GAME - Guess a number from 1 to 100")\n    while True:\n        raw = input("Your guess (or q to quit): ").strip()\n        if raw.lower() == "q": print(f"The number was {secret}."); return\n        try: guess = int(raw)\n        except ValueError: print("Enter a whole number."); continue\n        if not 1 <= guess <= 100: print("Choose a number from 1 to 100."); continue\n        attempts += 1\n        if guess < secret: print("Too low - try again.")\n        elif guess > secret: print("Too high - try again.")\n        else: print(f"Correct! You won in {attempts} guesses."); return\n\nif __name__ == "__main__": play()\n'''
    if re.search(r"password generator|generate password", value):
        return '''import secrets\nimport string\n\ndef generate_password(length=16):\n    if length < 4: raise ValueError("Length must be at least 4")\n    groups = [string.ascii_lowercase, string.ascii_uppercase, string.digits, "!@#$%^&*()-_=+"]\n    password = [secrets.choice(group) for group in groups]\n    alphabet = "".join(groups)\n    password.extend(secrets.choice(alphabet) for _ in range(length - len(password)))\n    secrets.SystemRandom().shuffle(password)\n    return "".join(password)\n\nif __name__ == "__main__":\n    try: length = int(input("Password length (minimum 4): "))\n    except ValueError: raise SystemExit("Please enter a number")\n    print("Generated password:", generate_password(length))\n'''
    if re.search(r"to do|todo|task manager", value):
        return '''import json\nfrom pathlib import Path\n\nFILE = Path(__file__).with_name("tasks.json")\ndef load():\n    try: return json.loads(FILE.read_text(encoding="utf-8"))\n    except (FileNotFoundError, json.JSONDecodeError): return []\ndef save(tasks): FILE.write_text(json.dumps(tasks, indent=2), encoding="utf-8")\ndef main():\n    tasks = load()\n    while True:\n        print("\\n1. List tasks  2. Add task  3. Complete task  4. Delete task  5. Quit")\n        choice = input("Choose: ").strip()\n        if choice == "1":\n            for i, task in enumerate(tasks, 1): print(f"{i}. [{'x' if task['done'] else ' '}] {task['text']}")\n        elif choice == "2":\n            text = input("Task: ").strip()\n            if text: tasks.append({"text": text, "done": False}); save(tasks)\n        elif choice in {"3", "4"}:\n            try: index = int(input("Task number: ")) - 1\n            except ValueError: print("Enter a number."); continue\n            if 0 <= index < len(tasks):\n                if choice == "3": tasks[index]["done"] = True\n                else: tasks.pop(index)\n                save(tasks)\n            else: print("Task not found.")\n        elif choice == "5": break\n        else: print("Unknown choice.")\nif __name__ == "__main__": main()\n'''
    # A clear, runnable starting point instead of falsely claiming arbitrary AI code generation.
    return '''\ndef main():\n    print("Python project starter")\n    print("Project request: " + REQUEST_DESCRIPTION)\n    print("Add your program logic inside main().")\n\nREQUEST_DESCRIPTION = "''' + str(request).replace('\\', '\\\\').replace(chr(34)*3, "'''")[:500] + '''"\n\nif __name__ == "__main__":\n    main()\n'''


def _is_game_request(request):
    value = _normalise_ai_text(request)
    return bool(re.search(r"\b(game|snake|racing|race car|shooting|shooter|3d|three dimensional)\b", value))


def _launch_generated_game(path):
    """Launch a generated game without blocking the voice assistant."""
    if re.search(r"three_d_game", path.name, re.I):
        try:
            import ursina  # noqa: F401
        except ImportError:
            speak("Your 3D game is saved. Install its engine with py -m pip install ursina, then run the game file.")
            try:
                if os.name == "nt":
                    os.startfile(str(path))
            except Exception:
                pass
            return False
    try:
        subprocess.Popen([sys.executable, str(path)], cwd=str(path.parent))
        speak("Launching your game now.")
        return True
    except Exception as error:
        print("Game launch error:", error)
        speak("I saved the game, but could not launch it. Check the Python installation.")
        return False


def create_python_program(request):
    """Create a supported local Python project; launch games automatically."""
    speak("I am building your project locally.")
    source = _python_program_source(request)
    try:
        compile(source, "<generated_python>", "exec")
    except SyntaxError as error:
        print("Generated source failed validation:", error)
        speak("The generated program did not pass its syntax check, so I did not save it.")
        return True

    output_dir = Path(__file__).resolve().parent / "generated_python"
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = make_python_filename(request)
    output_file = output_dir / base_name
    version = 2
    while output_file.exists():
        output_file = output_dir / (Path(base_name).stem + f"_{version}" + Path(base_name).suffix)
        version += 1
    output_file.write_text(source.rstrip() + "\n", encoding="utf-8")
    print("\nPYTHON PROJECT SAVED TO:", output_file)

    if _is_game_request(request):
        speak("Your game is ready. I saved " + output_file.name + " in the generated Python folder.")
        _launch_generated_game(output_file)
    else:
        speak("Your Python program is saved in the generated Python folder as " + output_file.name)
        try:
            if os.name == "nt":
                os.startfile(str(output_file))
        except Exception as error:
            print("Could not open generated file automatically:", error)
    return True


def improve_latest_game_graphics():
    """Replace the latest supported generated game with its enhanced edition."""
    folder = Path(__file__).resolve().parent / "generated_python"
    if not folder.exists():
        speak("I could not find a generated game yet. Ask me to make a Snake, racing, shooting, or 3D game first.")
        return True
    candidates = [p for p in folder.glob("*.py")
                  if re.search(r"(snake_game|racing_game|shooting_game|three_d_game)", p.stem, re.I)]
    if not candidates:
        speak("I could not find a supported game to improve. Create a game first.")
        return True
    target = max(candidates, key=lambda p: p.stat().st_mtime)
    stem = target.stem.lower()
    if "snake_game" in stem:
        source = _python_program_source("make a snake game with enhanced graphics")
    elif "racing_game" in stem:
        source = _python_program_source("make a racing game with enhanced graphics")
    elif "shooting_game" in stem:
        source = _python_program_source("make a shooting game with enhanced graphics")
    else:
        source = _python_program_source("make a 3D game with enhanced graphics")
    try:
        compile(source, str(target), "exec")
        backup = target.with_name(target.stem + "_backup.py")
        if not backup.exists():
            shutil.copy2(target, backup)
        target.write_text(source.rstrip() + "\n", encoding="utf-8")
        speak("I upgraded the graphics and saved a backup of your previous game. Launching the improved version.")
        _launch_generated_game(target)
    except Exception as error:
        print("Game graphics upgrade error:", error)
        speak("I could not upgrade that game. Your original file is unchanged.")
    return True


# ============================================================
# JARVIS CONSOLE MODE (NO GRAPHICAL INTERFACE)
# ============================================================

def main():
    """Run JARVIS directly in the terminal without opening a dashboard."""
    global _JARVIS_UI_QUEUE
    _JARVIS_UI_QUEUE = None

    print("=" * 60)
    print("             J.A.R.V.I.S. PERSONAL ASSISTANT")
    print("                 CONSOLE / VOICE MODE")
    print("=" * 60)
    print("Dashboard: disabled")
    print("Language: English (India)")
    print("Voice capture: phrase-end detection (normal microphone sensitivity)")
    print("AI brain: local rule-based intent engine; optional GGUF model if installed")
    print("Screen Guardian: optional; say start screen guardian after setting GEMINI_API_KEY")
    print("Press Ctrl+C or say 'Jarvis exit' to stop.\n")

    try:
        speak("JARVIS is online. All systems are ready. How can I help you?")
        start_reminder_service()
        while True:
            try:
                command = listen()
                if not command:
                    continue

                result = smart_decision(command)
                if result == "EXIT":
                    break
                if result is False:
                    speak("I am not sure what you mean. Please try another command.")

            except KeyboardInterrupt:
                print("\nShutdown requested.")
                speak("JARVIS shutting down. Goodbye.")
                break
            except Exception as error:
                print("Unexpected error:", error)
                speak("Something went wrong. I am still here.")

    except Exception as error:
        print("JARVIS startup error:", error)
        speak("I could not start correctly. Please check the console.")

    print("JARVIS stopped.")


if __name__ == "__main__":
    main()
