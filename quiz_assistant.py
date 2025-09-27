"""
Quiz Assistant (Ollama Version)

- On startup, prompts you to click-and-drag a screen region to monitor.
- OCRs the region via Tesseract (pytesseract) and sends new text to Ollama (gemma:2b).
- Shows the answer in a simple, always-on-top Tkinter overlay (green text on black).
- Loads API key and model from .env (GEMINI_API_KEY, GOOGLE_API_KEY, GEMINI_MODEL) and optional TESSERACT_PATH.

Hotkeys:
- Esc: Exit the app
"""

import os
import time
import tkinter as tk
from typing import Optional, Tuple
from difflib import SequenceMatcher
from datetime import datetime, timedelta
import logging
from logging.handlers import RotatingFileHandler

from dotenv import load_dotenv
import mss
import numpy as np
import cv2
from PIL import Image, ImageTk, ImageFilter, ImageDraw
import pytesseract
import ollama
import threading
import google.generativeai as genai
from queue import Queue, Empty

# ============================
# Configuration
# ============================
TESSERACT_PATH = os.getenv('TESSERACT_PATH') or r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'

POLL_INTERVAL = 2               # seconds between OCR polls
MIN_NEW_CHARS = 10              # minimum characters to consider text meaningful
MIN_REQUEST_INTERVAL = 30       # seconds between API calls for similar content
STABILITY_POLLS = 2             # require this many consecutive identical OCR reads
SIMILARITY_SKIP = 0.92          # skip if new text is >92% similar to last asked

OVERLAY_BG = 'black'
OVERLAY_FG = '#00FF00'
OVERLAY_FONT = ("Arial", 16, "bold")

# Size configuration
# Priority: explicit pixel env vars -> cm fallback -> defaults (larger for long answers)
DISPLAY_WIDTH_PX = os.getenv('DISPLAY_WIDTH_PX')
DISPLAY_HEIGHT_PX = os.getenv('DISPLAY_HEIGHT_PX')
DISPLAY_WIDTH_CM = float(os.getenv('DISPLAY_WIDTH_CM', '6'))
DISPLAY_HEIGHT_CM = float(os.getenv('DISPLAY_HEIGHT_CM', '6'))
DEFAULT_WIDTH_PX = 900
DEFAULT_HEIGHT_PX = 450

OLLAMA_MODELS = os.getenv('OLLAMA_MODELS', 'gemma:2b,mistral').split(',')
OLLAMA_MODELS = [m.strip() for m in OLLAMA_MODELS if m.strip()]
OLLAMA_PROMPT = (
    "You are an expert quiz solver. Analyze the following text carefully. "
    "If it is a multiple-choice question that asks to 'select all that apply' or implies multiple correct answers, "
    "list ALL of the correct options (letters and short reasons). "
    "If it is a standard single-choice question, provide only the single best answer (letter + brief reason). "
    "If it is an open-ended question, give a concise, direct answer.\n\nQuestion:\n{question}"
)
GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-1.5-flash')

# ============================
# Glassmorphism Configuration
# ============================
# User requested 90% transparency (i.e. very faint). We interpret GLASS_TRANSPARENCY as percentage (0..1) of background you see through.
# Tk uses opacity, so opacity = 1 - transparency.
GLASS_ENABLED = os.getenv('GLASS', '1') == '1'
GLASS_TRANSPARENCY = float(os.getenv('GLASS_TRANSPARENCY', '0.9'))  # 0.9 => 90% see-through
GLASS_OPACITY = max(0.05, min(1.0, 1.0 - GLASS_TRANSPARENCY))      # clamp (avoid fully invisible)
GLASS_FG = os.getenv('GLASS_FG', '#E4FFE4')
GLASS_STATUS_FG = os.getenv('GLASS_STATUS_FG', '#B6F5B6')
GLASS_HINT_FG = os.getenv('GLASS_HINT_FG', '#7AD67A')
GLASS_FONT = os.getenv('GLASS_FONT', 'Arial')
GLASS_BORDER = os.getenv('GLASS_BORDER', '#22FFFFFF')
GLASS_SHADOW = os.getenv('GLASS_SHADOW', '#11000000')

# ============================
# Blur / Shadow Configuration
# ============================
BLUR_ENABLED = os.getenv('BLUR_ENABLED', '1') == '1'
BLUR_RADIUS = int(os.getenv('BLUR_RADIUS', '12'))  # Gaussian blur radius (approx)
BLUR_DOWNSCALE = int(os.getenv('BLUR_DOWNSCALE', '3'))  # Downscale factor for speed (>=1)
BLUR_INTERVAL = float(os.getenv('BLUR_INTERVAL', '2.0'))  # seconds between refresh
PANEL_COLOR = os.getenv('BLUR_PANEL_COLOR', '#101515A0')  # RGBA hex (with alpha)
PANEL_BORDER = os.getenv('BLUR_PANEL_BORDER', '#33FFFFFF')
PANEL_BORDER_WIDTH = int(os.getenv('BLUR_PANEL_BORDER_WIDTH', '1'))
SHADOW_EXPAND = int(os.getenv('BLUR_SHADOW_EXPAND', '14'))
SHADOW_BLUR = int(os.getenv('BLUR_SHADOW_BLUR', '18'))
ROUND_RADIUS = int(os.getenv('BLUR_ROUND_RADIUS', '18'))
FADE_STEPS = int(os.getenv('FADE_STEPS', '8'))
FADE_DURATION = float(os.getenv('FADE_DURATION', '0.25'))  # seconds total for fade

# ============================
# Logging (rotating for OCR text)
# ============================
LOG_DIR = os.getenv('LOG_DIR', '.')
os.makedirs(LOG_DIR, exist_ok=True)

# Separate rotating logs
OCR_LOG_PATH = os.path.join(LOG_DIR, 'ocr.log')
ANS_LOG_PATH = os.path.join(LOG_DIR, 'answer.log')

def _build_logger(name: str, path: str) -> logging.Logger:
    lg = logging.getLogger(name)
    if not lg.handlers:
        lg.setLevel(logging.INFO)
        handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding='utf-8')
        formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
        handler.setFormatter(formatter)
        lg.addHandler(handler)
    return lg

ocr_logger = _build_logger('quiz_assistant.ocr', OCR_LOG_PATH)
ans_logger = _build_logger('quiz_assistant.answer', ANS_LOG_PATH)
main_logger = _build_logger('quiz_assistant.main', os.path.join(LOG_DIR, 'main.log'))
main_logger.info('--- Application start ---')


# ============================
# Setup (Tesseract + Providers)
# ============================
try:
    load_dotenv()
    tess_path = os.getenv('TESSERACT_PATH') or TESSERACT_PATH
    if tess_path and os.path.exists(tess_path):
        pytesseract.pytesseract.tesseract_cmd = tess_path

    # Configure Gemini only if an API key is present (optional fallback)
    API_KEY = os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')
    if API_KEY:
        try:
            genai.configure(api_key=API_KEY)  # type: ignore[attr-defined]
        except Exception:
            pass

    # Validate Tesseract is reachable
    _ = pytesseract.get_tesseract_version()
except Exception as e:
    print(f'Configuration Error: {e}')
    print('Please ensure Tesseract is installed and your .env file is set up correctly.')
    raise


running = True
LAST_QUERY_AT = 0.0
LAST_QUERY_KEY = ""
NEXT_ALLOWED_TIME = 0.0  # backoff until timestamp


# ============================
# UI: Simple green overlay
# ============================
class QuizOverlay:
    """Simple green-on-black draggable overlay for answers (classic style)."""

    def __init__(self, region: Tuple[int, int, int, int]):
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes('-topmost', True)
        self._glass_active = GLASS_ENABLED
        bg_color = OVERLAY_BG
        if self._glass_active:
            # Still set a bg for text contrast; true blur is not native in Tk
            bg_color = '#000000'
        self.root.config(bg=bg_color)
        # Convert desired cm to pixels based on actual screen DPI (fallback 96)
        try:
            dpi = self.root.winfo_fpixels('1i')  # pixels per inch
            if dpi <= 0:
                dpi = 96
        except Exception:
            dpi = 96
        if DISPLAY_WIDTH_PX and DISPLAY_HEIGHT_PX:
            try:
                width_px = int(DISPLAY_WIDTH_PX)
                height_px = int(DISPLAY_HEIGHT_PX)
            except ValueError:
                width_px = DEFAULT_WIDTH_PX
                height_px = DEFAULT_HEIGHT_PX
        else:
            # Derive from cm; if not set use defaults
            width_px = int(max(50, DISPLAY_WIDTH_CM / 2.54 * dpi)) if DISPLAY_WIDTH_CM else DEFAULT_WIDTH_PX
            height_px = int(max(50, DISPLAY_HEIGHT_CM / 2.54 * dpi)) if DISPLAY_HEIGHT_CM else DEFAULT_HEIGHT_PX
            # Ensure at least the default larger panel if computed is smaller
            width_px = max(width_px, DEFAULT_WIDTH_PX)
            height_px = max(height_px, DEFAULT_HEIGHT_PX)
        self.root.geometry(f"{width_px}x{height_px}+{region[0]}+{region[3] + 10}")
        if self._glass_active:
            try:
                self.root.wm_attributes('-alpha', GLASS_OPACITY)
            except Exception:
                pass

        self._offset_x = 0
        self._offset_y = 0

        # Status (small, top)
        status_fg = '#33CC33'
        main_fg = OVERLAY_FG
        hint_fg = '#66FF66'
        if self._glass_active:
            status_fg = GLASS_STATUS_FG
            main_fg = GLASS_FG
            hint_fg = GLASS_HINT_FG
        self._bg_label: tk.Label | None = None
        self._last_blur_time = 0.0
        self._blur_active = self._glass_active and BLUR_ENABLED
        self._current_image = None

        self.status_label = tk.Label(
            self.root,
            text='Watching...',
            font=(GLASS_FONT if self._glass_active else "Arial", 10, "normal"),
            bg=bg_color,
            fg=status_fg,
            anchor='w',
            padx=10,
            pady=2,
        )
        self.status_label.pack(fill='x', side='top')
        self._status_text = 'Watching...'
        self._status_set_at = time.time()

        # Main content
        wrap_len = max(40, int(width_px - 30))
        self.label = tk.Label(
            self.root,
            text='Assistant Ready...',
            font=((GLASS_FONT, 16, 'bold') if self._glass_active else OVERLAY_FONT),
            bg=bg_color,
            fg=main_fg,
            wraplength=wrap_len,
            justify='left',
            anchor='nw',
            padx=10,
            pady=8,
        )
        self.label.pack(expand=True, fill='both', side='top')

        # Hint (bottom)
        self.hint_label = tk.Label(
            self.root,
            text='Press P Pause / G Glass / Esc Exit',
            font=(GLASS_FONT if self._glass_active else "Arial", 9, "normal"),
            bg=bg_color,
            fg=hint_fg,
            anchor='w',
            padx=10,
            pady=2,
        )
        self.hint_label.pack(fill='x', side='bottom')

        self.root.bind('<Button-1>', self._on_click)
        self.root.bind('<B1-Motion>', self._on_drag)
        self.root.bind('<Escape>', lambda e: self.close())

        if self._blur_active:
            # Create background label behind all widgets
            self._bg_label = tk.Label(self.root, bd=0, highlightthickness=0)
            self._bg_label.place(x=0, y=0, relwidth=1, relheight=1)
            # Lower it
            self._bg_label.lower()
            self.root.after(60, self.refresh_blur_background)

    def _on_click(self, event):
        self._offset_x = event.x
        self._offset_y = event.y

    def _on_drag(self, event):
        x = self.root.winfo_pointerx() - self._offset_x
        y = self.root.winfo_pointery() - self._offset_y
        self.root.geometry(f'+{x}+{y}')

    def update_text(self, text: str):
        self.label.config(text=text)
        self.root.update()

    def set_status(self, text: str):
        if text != getattr(self, '_status_text', None):
            self._status_text = text
            self._status_set_at = time.time()
            self.status_label.config(text=text)
            self.root.update()

    def get_status(self) -> str:
        return getattr(self, '_status_text', '')

    def get_status_set_at(self) -> float:
        return getattr(self, '_status_set_at', 0.0)

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass

    def copy_to_clipboard(self, text: str):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.set_status('Copied to clipboard')
        except Exception:
            self.set_status('Copy failed')

    def toggle_glass(self):
        self._glass_active = not self._glass_active
        target_alpha = GLASS_OPACITY if self._glass_active else 1.0
        try:
            # Animated fade
            try:
                current_alpha = float(self.root.attributes('-alpha'))
            except Exception:
                current_alpha = target_alpha
            steps = max(1, FADE_STEPS)
            delta = (target_alpha - current_alpha) / steps
            interval = max(1, int((FADE_DURATION / steps) * 1000))
            def step(i=0, a=current_alpha):
                try:
                    self.root.wm_attributes('-alpha', max(0.05, min(1.0, a + delta)))
                except Exception:
                    return
                if i < steps:
                    self.root.after(interval, step, i+1, a+delta)
            step()
        except Exception:
            pass
        # Blur activation state
        self._blur_active = self._glass_active and BLUR_ENABLED
        if self._blur_active and self._bg_label is None:
            self._bg_label = tk.Label(self.root, bd=0, highlightthickness=0)
            self._bg_label.place(x=0, y=0, relwidth=1, relheight=1)
            self._bg_label.lower()
            self.refresh_blur_background()
        if not self._blur_active and self._bg_label is not None:
            try:
                self._bg_label.destroy()
            except Exception:
                pass
            self._bg_label = None
        # Restyle foreground widgets
        status_fg = GLASS_STATUS_FG if self._glass_active else '#33CC33'
        main_fg = GLASS_FG if self._glass_active else OVERLAY_FG
        hint_fg = GLASS_HINT_FG if self._glass_active else '#66FF66'
        font_main = (GLASS_FONT, 16, 'bold') if self._glass_active else OVERLAY_FONT
        font_stat = (GLASS_FONT, 10, 'normal') if self._glass_active else ("Arial", 10, 'normal')
        font_hint = (GLASS_FONT, 9, 'normal') if self._glass_active else ("Arial", 9, 'normal')
        self.status_label.configure(fg=status_fg, font=font_stat)
        self.label.configure(fg=main_fg, font=font_main)
        self.hint_label.configure(fg=hint_fg, font=font_hint)
        self.set_status('Glass ON' if self._glass_active else 'Glass OFF')
        if self._blur_active:
            self.refresh_blur_background()

    def _parse_rgba(self, hex_str: str) -> tuple[int,int,int,int]:
        h = hex_str.strip().lstrip('#')
        if len(h) == 6:
            h += 'FF'
        if len(h) != 8:
            return (16,16,16,180)
        return tuple(int(h[i:i+2],16) for i in range(0,8,2))  # type: ignore

    def refresh_blur_background(self):
        if not self._blur_active or self._bg_label is None:
            return
        now = time.time()
        if (now - self._last_blur_time) < BLUR_INTERVAL:
            # schedule next automatically
            self.root.after(int(BLUR_INTERVAL*1000), self.refresh_blur_background)
            return
        self._last_blur_time = now
        try:
            # Get window geometry
            self.root.update_idletasks()
            x = self.root.winfo_rootx()
            y = self.root.winfo_rooty()
            w = self.root.winfo_width()
            h = self.root.winfo_height()
            if w < 10 or h < 10:
                self.root.after(int(BLUR_INTERVAL*1000), self.refresh_blur_background)
                return
            with mss.mss() as sct:
                monitor = {'left': x, 'top': y, 'width': w, 'height': h}
                shot = sct.grab(monitor)
                img = Image.frombytes('RGB', shot.size, shot.bgra, 'raw', 'BGRX')
            # Downscale for speed
            if BLUR_DOWNSCALE > 1:
                try:
                    resample = Image.Resampling.LANCZOS  # Pillow >=9
                except AttributeError:
                    try:
                        resample = Image.Resampling.BICUBIC  # Older fallback
                    except Exception:
                        resample = 1  # default filter
                small = img.resize((max(1,w//BLUR_DOWNSCALE), max(1,h//BLUR_DOWNSCALE)), resample)
                small = small.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS/BLUR_DOWNSCALE))
                blur_img = small.resize((w,h), resample)
            else:
                blur_img = img.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
            blur_img = blur_img.convert('RGBA')
            panel_rgba = self._parse_rgba(PANEL_COLOR)
            border_rgba = self._parse_rgba(PANEL_BORDER)
            # Shadow layer
            shadow = Image.new('RGBA', (w + SHADOW_EXPAND*2, h + SHADOW_EXPAND*2), (0,0,0,0))
            shadow_draw = ImageDraw.Draw(shadow)
            # Rounded rect shadow
            rr = ROUND_RADIUS
            rect = [SHADOW_EXPAND, SHADOW_EXPAND, SHADOW_EXPAND + w, SHADOW_EXPAND + h]
            shadow_draw.rounded_rectangle(rect, rr, fill=(0,0,0,120))
            shadow = shadow.filter(ImageFilter.GaussianBlur(radius=SHADOW_BLUR))
            # Composite shadow behind
            composite = Image.new('RGBA', (w, h), (0,0,0,0))
            composite.paste(shadow, (-SHADOW_EXPAND, -SHADOW_EXPAND), shadow)
            # Paste blurred background with slight dim
            dim_overlay = Image.new('RGBA', (w,h), (0,0,0,100))
            blur_img = Image.alpha_composite(blur_img, dim_overlay)
            composite = Image.alpha_composite(blur_img, composite)
            # Panel
            panel_layer = Image.new('RGBA', (w,h), (0,0,0,0))
            panel_draw = ImageDraw.Draw(panel_layer)
            panel_draw.rounded_rectangle([4,4,w-4,h-4], ROUND_RADIUS, fill=panel_rgba, outline=border_rgba, width=PANEL_BORDER_WIDTH)
            composite = Image.alpha_composite(composite, panel_layer)
            self._current_image = ImageTk.PhotoImage(composite)
            self._bg_label.configure(image=self._current_image)
        except Exception as e:
            # Fail silently; schedule next attempt
            pass
        self.root.after(int(BLUR_INTERVAL*1000), self.refresh_blur_background)


def select_region_on_screen() -> Optional[Tuple[int, int, int, int]]:
    """Fullscreen drag-to-select a region. Returns (left, top, right, bottom) or None."""
    root = tk.Tk()
    root.attributes('-topmost', True)
    root.overrideredirect(True)
    root.attributes('-alpha', 0.25)
    # Use a valid background color to avoid TclError
    root.configure(bg='gray')
    root.geometry(f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}+0+0")

    canvas = tk.Canvas(root, bg='gray', highlightthickness=0)
    canvas.pack(fill='both', expand=True)

    rect_id = None
    start_x = start_y = 0
    selection: Optional[Tuple[int, int, int, int]] = None

    def on_down(event):
        nonlocal start_x, start_y, rect_id
        start_x, start_y = event.x, event.y
        if rect_id is not None:
            canvas.delete(rect_id)
        rect_id = canvas.create_rectangle(start_x, start_y, start_x, start_y, outline='red', width=2)

    def on_move(event):
        nonlocal rect_id
        if rect_id is not None:
            canvas.coords(rect_id, start_x, start_y, event.x, event.y)

    def on_up(event):
        nonlocal selection
        x0, y0 = start_x, start_y
        x1, y1 = event.x, event.y
        left, right = sorted([x0, x1])
        top, bottom = sorted([y0, y1])
        selection = (left, top, right, bottom)
        root.destroy()

    def on_escape(event):
        nonlocal selection
        selection = None
        root.destroy()

    canvas.bind('<Button-1>', on_down)
    canvas.bind('<B1-Motion>', on_move)
    canvas.bind('<ButtonRelease-1>', on_up)
    canvas.bind_all('<Escape>', on_escape)
    root.mainloop()
    return selection


# ============================
# OCR + Providers
# ============================

def preprocess_image(img: Image.Image) -> Image.Image:
    arr = np.array(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(thresh)


def ocr_image(img: Image.Image) -> str:
    return pytesseract.image_to_string(img).strip()


def ask_ollama(question: str) -> tuple[str, str]:
    """Try Ollama models in order; return (answer, provider_label). Raises on failure."""
    prompt = OLLAMA_PROMPT.format(question=question)
    last_error = None
    for model in OLLAMA_MODELS:
        try:
            response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
            ans = response['message']['content'].strip()
            if ans:
                return ans, f"Ollama ({model})"
        except Exception as e:
            last_error = e
            continue
    if last_error:
        raise last_error
    raise RuntimeError('No Ollama models available')


def ask_gemini(question: str) -> tuple[str, int | None]:
    """Ask Gemini; return (answer_text, retry_after_seconds_if_rate_limited)."""
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)  # type: ignore[attr-defined]
        prompt = (
            'You are an expert assistant. Read the text and answer succinctly. '
            'If the text is a question with options, prefer returning the option letter plus a short reason.\n\n'
            f'Text:\n{question}'
        )
        resp = model.generate_content(prompt)
        ans = (getattr(resp, 'text', '') or '').strip() or 'No answer'
        return ans, None
    except Exception as e:
        # Parse retry delay and daily quota
        import re as _re
        err_txt = str(e)
        secs = None
        m = _re.search(r'retry_delay\s*\{\s*seconds:\s*(\d+)', err_txt)
        if m:
            try:
                secs = int(m.group(1))
            except Exception:
                secs = None
        if 'GenerateRequestsPerDayPerProjectPerModel' in err_txt or 'quota_value' in err_txt:
            now = datetime.now()
            tomorrow = now.date() + timedelta(days=1)
            midnight = datetime.combine(tomorrow, datetime.min.time())
            secs_until_midnight = int((midnight - now).total_seconds())
            secs = max(secs or 0, max(3600, secs_until_midnight))
        if secs is None:
            secs = 60
        return 'API Error (Gemini)', secs


def ask_with_fallback(text: str) -> tuple[str, str]:
    """Try Ollama first; if it fails, fallback to Gemini if configured."""
    # Try Ollama
    try:
        ans, provider = ask_ollama(text)
        return ans, provider
    except Exception as ollama_error:
        # Fallback to Gemini if API key is set
        if not (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')):
            return f"Ollama error: {ollama_error}", 'Ollama'
        global NEXT_ALLOWED_TIME, LAST_QUERY_AT, LAST_QUERY_KEY
        now = time.time()
        key = text.strip()[:500]
        if now < NEXT_ALLOWED_TIME:
            wait_s = max(1, int(NEXT_ALLOWED_TIME - now))
            return f"Rate limited. Waiting {wait_s}s...", 'Gemini'
        if key == LAST_QUERY_KEY and (now - LAST_QUERY_AT) < MIN_REQUEST_INTERVAL:
            return "Skipping duplicate (recent) Gemini call...", 'Gemini'
        ans, retry_secs = ask_gemini(text)
        if retry_secs is not None and retry_secs > 0:
            # Gemini is rate-limited or daily quota exceeded; try Ollama again immediately
            try:
                ans2, provider2 = ask_ollama(text)
                return ans2, provider2
            except Exception:
                # No luck; honor Gemini's backoff and inform user
                NEXT_ALLOWED_TIME = time.time() + retry_secs
                if retry_secs >= 3600:
                    return 'Daily quota exceeded. Try later or change GEMINI_MODEL/API key.', 'Gemini'
                return f'Rate limited. Waiting {retry_secs}s...', 'Gemini'
        LAST_QUERY_KEY = key
        LAST_QUERY_AT = now
        return ans, 'Gemini'


# ============================
# Answer post-processing helpers
# ============================
_BOLD_MAP = {
    'A': '𝐀', 'B': '𝐁', 'C': '𝐂', 'D': '𝐃', 'E': '𝐄', 'F': '𝐅', 'G': '𝐆', 'H': '𝐇',
    'I': '𝐈', 'J': '𝐉', 'K': '𝐊', 'L': '𝐋', 'M': '𝐌', 'N': '𝐍', 'O': '𝐎', 'P': '𝐏',
    'Q': '𝐐', 'R': '𝐑', 'S': '𝐒', 'T': '𝐓', 'U': '𝐔', 'V': '𝐕', 'W': '𝐖', 'X': '𝐗',
    'Y': '𝐘', 'Z': '𝐙'
}

# Configurable formatting / detection sensitivity
BOLD_STYLE = os.getenv('BOLD_STYLE', 'unicode').lower()  # unicode|brackets|asterisk|none
BOLD_SELECTED_ONLY = os.getenv('BOLD_SELECTED_ONLY', '0') == '1'
MULTI_MIN_LETTERS = int(os.getenv('MULTI_MIN_LETTERS', '2'))
MULTI_REQUIRE_KEYWORD = os.getenv('MULTI_REQUIRE_KEYWORD', '0') == '1'
_MULTI_KEYWORDS = ['select all', 'apply', 'multiple', 'more than one']

import re as _re_inner

_OPTION_LINE = _re_inner.compile(r'^\s*([A-Z])\s*([).:-])')
_LETTER_CAPTURE = _re_inner.compile(r'\b([A-Z])\b(?=[).:\-])|\b([A-Z])(?=\s*[,;/]|\s+and\b)')

def is_multi_answer(answer: str) -> bool:
    letters = set()
    for m in _LETTER_CAPTURE.finditer(answer):
        letter = next(g for g in m.groups() if g)
        if len(letter) == 1 and letter.isalpha():
            letters.add(letter)
    if len(letters) < MULTI_MIN_LETTERS:
        return False
    if MULTI_REQUIRE_KEYWORD:
        lowered = answer.lower()
        if not any(k in lowered for k in _MULTI_KEYWORDS):
            return False
    return True

def _style_letter(letter: str) -> str:
    if BOLD_STYLE == 'unicode':
        return _BOLD_MAP.get(letter, letter)
    if BOLD_STYLE == 'brackets':
        return f'[{letter}]'
    if BOLD_STYLE == 'asterisk':
        return f'*{letter}*'
    return letter

def bold_option_letters(answer: str) -> str:
    lines = answer.splitlines()
    out_lines = []
    chosen_letters = set()
    if BOLD_SELECTED_ONLY:
        # Collect letters mentioned after words like correct, answer etc.
        chosen_letters = {m.group(1) for m in _LETTER_CAPTURE.finditer(answer) if m.group(1)}
    for line in lines:
        m = _OPTION_LINE.match(line)
        if m:
            letter = m.group(1)
            if not BOLD_SELECTED_ONLY or letter in chosen_letters:
                styled = _style_letter(letter)
                line = line.replace(letter + m.group(2), f"{styled}{m.group(2)}", 1)
        out_lines.append(line)
    return '\n'.join(out_lines)


# ============================
# Main Loop
# ============================

def main_loop(region: Tuple[int, int, int, int]):
    overlay = QuizOverlay(region)
    last_text = ''
    results_q: Queue[tuple[str, str]] = Queue()
    last_answer_text = ''
    bbox = {
        'left': region[0],
        'top': region[1],
        'width': max(1, region[2] - region[0]),
        'height': max(1, region[3] - region[1]),
    }
    running = True
    paused = False
    def on_key(event):
        nonlocal running
        nonlocal paused
        nonlocal last_answer_text
        if event.keysym == 'Escape':
            running = False
            overlay.close()
        elif event.keysym.lower() == 'p':
            paused = not paused
            overlay.set_status('Paused (press P to resume)' if paused else 'Watching...')
        elif event.keysym.lower() == 'c' or event.keysym == 'F10':
            if last_answer_text:
                overlay.copy_to_clipboard(last_answer_text)
        elif event.keysym.lower() == 'g':
            overlay.toggle_glass()
    overlay.root.bind_all('<Escape>', on_key)
    overlay.root.bind_all('<Key>', on_key)
    with mss.mss() as sct:
        while running:
            try:
                if paused:
                    time.sleep(0.2)
                    continue
                shot = sct.grab(bbox)
                img = Image.frombytes('RGB', shot.size, shot.bgra, 'raw', 'BGRX')
                proc = preprocess_image(img)
                text = ocr_image(proc)
                if len(text) > MIN_NEW_CHARS and text != last_text:
                    last_text = text
                    overlay.set_status('Solving...')
                    overlay.update_text('Solving...')
                    ocr_logger.info('OCR len=%d\n%s', len(text), text)
                    def query_and_update():
                        answer, provider = ask_with_fallback(text)
                        # Push result to queue; UI updates happen on main thread
                        results_q.put((answer, provider))
                    threading.Thread(target=query_and_update, daemon=True).start()
                else:
                    # Debounce 'Watching...' so the status doesn't flicker rapidly
                    # Only set if it's been > 0.6s since last status change and not already Watching
                    if overlay.get_status() != 'Watching...':
                        if (time.time() - overlay.get_status_set_at()) > 0.6:
                            overlay.set_status('Watching...')
                # Process any results from worker thread(s)
                try:
                    while True:
                        answer, provider = results_q.get_nowait()
                        multi = is_multi_answer(answer)
                        formatted = bold_option_letters(answer)
                        if multi and not formatted.startswith('[Multi]'):
                            formatted = '[Multi]\n' + formatted
                        last_answer_text = formatted
                        overlay.set_status(f"Answered by {provider}")
                        overlay.update_text(f"[{provider}]\n{formatted}")
                        ans_logger.info('provider=%s multi=%s len=%d\nRAW:\n%s\n---\nFORMATTED:\n%s', provider, multi, len(answer), answer, formatted)
                except Empty:
                    pass
                time.sleep(POLL_INTERVAL)
            except Exception as e:
                overlay.update_text(f'Error: {e}')
                time.sleep(POLL_INTERVAL)
    overlay.close()


if __name__ == '__main__':
    print('Starting Assistant... Click and drag to select the quiz area.')
    region = select_region_on_screen()
    if not region:
        print('No region was selected. Exiting.')
        raise SystemExit(0)

    print(f'Region selected: {region}. Starting main process.')
    main_loop(region)
