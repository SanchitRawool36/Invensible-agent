# Quiz Assistant

A single-file Python tool that watches a screen region for quiz questions, OCRs them with Tesseract via `pytesseract`, asks Google Gemini (gemini-1.5-flash) for an answer, and displays the answer in a transparent Tkinter overlay.

## Requirements
- Windows 10/11 (tested)
- Python 3.9+
- Tesseract OCR installed (Windows default: `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`)
- A Google Gemini API key

## Setup
1. Install Tesseract OCR:
   - Windows: https://github.com/UB-Mannheim/tesseract/wiki
2. Clone or download this folder.
3. Create and activate a virtual environment (optional but recommended).
4. Install Python dependencies:

```
pip install -r requirements.txt
```

5. Create `.env` from the example and add your key:

```
copy .env.example .env
# Edit .env to set GEMINI_API_KEY or GOOGLE_API_KEY
# Optionally set TESSERACT_PATH if not on PATH
```

6. Configure the screen region and options at the top of `quiz_assistant.py`.

## Running
```
python quiz_assistant.py
```

- Press `Esc` while the overlay is focused to exit.
- The console prints detected OCR text and Gemini answers for debugging.

## Notes
- Adjust `REGION` coordinates and `POLL_INTERVAL` to suit your screen and app.
- If OCR quality is poor, consider increasing contrast, enlarging capture area, or tweaking fonts/backgrounds in your quiz app.
- If you see an error that Tesseract is not installed or found, install it from the Windows link above and/or set `TESSERACT_PATH` in your `.env` to its full path.
