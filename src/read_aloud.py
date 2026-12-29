"""Reads the advisory report out loud in the farmer's language using Google Text-to-Speech (gTTS).

gTTS needs the internet and has no Odia voice. When either of those gets in the way, the
farmer just gets the written report.
"""
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor

from gtts import gTTS, gTTSError

PIECE_CHARS = 400
WORKERS = 6
RETRIES = 2

# Report language -> gTTS language code. Odia is missing on purpose: gTTS has no voice for it.
VOICE_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Punjabi": "pa",
}


def has_voice(language):
    return language in VOICE_CODES


def speakable_text(markdown):
    # Take out the Markdown and links so the voice reads words, not asterisks and web addresses
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"`+|\*+|_{2,}|^#+\s*|^\s*[-•]\s+|^>\s*|\|", "", text, flags=re.M)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.M)

    # Give headings and list items a full stop if they lack one, so the voice pauses between them
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(line if line[-1] in ".!?:।॥" else line + "." for line in lines)


def _pieces(text, size=PIECE_CHARS):
    # Bundle whole lines into chunks of about `size` characters so we can request them in parallel
    pieces, current = [], ""
    for line in text.splitlines():
        if current and len(current) + len(line) > size:
            pieces.append(current)
            current = ""
        current = f"{current}\n{line}" if current else line
    return pieces + [current] if current else pieces


def _synthesize_piece(piece, code):
    # gTTS makes a request for roughly every 100 characters, so if one gets throttled we retry
    # it rather than lose the whole report
    for attempt in range(RETRIES + 1):
        try:
            buffer = io.BytesIO()
            # The co.in domain gives English an Indian accent. Other languages don't care which domain we use.
            gTTS(text=piece, lang=code, tld="co.in", timeout=15).write_to_fp(buffer)
            return buffer.getvalue()
        except gTTSError:
            if attempt == RETRIES:
                raise
            time.sleep(1 + attempt)


def synthesize(text, language):
    """Returns the report as MP3 bytes, or None if the language has no voice."""
    code = VOICE_CODES.get(language)
    if code is None or not text.strip():
        return None

    # A full report takes around 60 requests. One after another that's about 20 s; in parallel
    # it's a few seconds. MP3 files can simply be glued end to end, so the chunks play back as
    # one recording.
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return b"".join(pool.map(lambda piece: _synthesize_piece(piece, code), _pieces(text)))
