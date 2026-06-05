"""
Gemini LLM parser for extracting portfolio positions from text and screenshots.
"""

import io
import json
import re
import os
from typing import Optional

from PIL import Image


EXTRACT_PROMPT = """Extract all stock/ETF positions from this content. For each position, identify the ticker symbol and market value in USD.

Return ONLY a valid JSON object with this exact format, no other text:
{"TICKER": value, "TICKER2": value, ...}

Rules:
- Ticker symbols only (e.g. AAPL, GOOGL, BRK.B). Exclude CASH, TOTAL, OPTION, and non-ticker rows.
- Market value must be a number (no $ or commas). Use the main position value.
- If a ticker has a dot (like BRK.B), keep it as BRK.B.
"""


def _get_client():
    """Lazy import and configure Gemini client."""
    try:
        from google import genai
        from google.genai import types
        return genai, types
    except ImportError:
        raise ImportError(
            "Install google-genai: pip install google-genai"
        )


def _call_gemini_text(api_key: str, text: str) -> Optional[dict[str, float]]:
    """Call Gemini to extract positions from pasted text."""
    genai, types = _get_client()
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"{EXTRACT_PROMPT}\n\nContent:\n{text}",
    )
    return _parse_json_response(response.text)


def _call_gemini_image(api_key: str, image: Image.Image) -> Optional[dict[str, float]]:
    """Call Gemini to extract positions from a portfolio screenshot image."""
    genai, types = _get_client()
    client = genai.Client(api_key=api_key)
    # Convert PIL to bytes
    buf = io.BytesIO()
    if image.mode in ("RGBA", "P"):
        image = image.convert("RGB")
    image.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    image_bytes = buf.read()
    image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[image_part, EXTRACT_PROMPT],
    )
    return _parse_json_response(response.text)


def _parse_json_response(text: str) -> Optional[dict[str, float]]:
    """Parse LLM response into ticker -> value dict. Handles markdown code blocks."""
    text = text.strip()
    # Remove markdown code block if present
    if "```" in text:
        match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if match:
            text = match.group(1).strip()
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            return None
        result = {}
        for k, v in data.items():
            ticker = str(k).strip().upper()
            if ticker and ticker not in ("CASH", "TOTAL", "OPTION"):
                try:
                    val = float(v) if isinstance(v, (int, float)) else float(str(v).replace(",", "").replace("$", ""))
                    if val > 0:
                        result[ticker] = val
                except (ValueError, TypeError):
                    pass
        return result if result else None
    except json.JSONDecodeError:
        return None


def parse_positions_from_text(text: str, api_key: Optional[str] = None) -> Optional[dict[str, float]]:
    """
    Use Gemini to extract ticker -> market value from pasted text.
    Falls back to regex if API key is missing or call fails.
    """
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if api_key and text.strip():
        try:
            result = _call_gemini_text(api_key, text)
            if result:
                return result
        except Exception:
            pass
    return _regex_fallback(text)


def extract_from_image(image: Image.Image, api_key: Optional[str] = None) -> Optional[dict[str, float]]:
    """
    Use Gemini vision to extract ticker -> market value from a portfolio screenshot.
    Returns None if API key is missing or call fails.
    """
    api_key = api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        return _call_gemini_image(api_key, image)
    except Exception:
        return None


def _regex_fallback(text: str) -> dict[str, float]:
    """Regex fallback when Gemini is unavailable."""
    holdings = {}
    lines = text.strip().split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        match = re.search(
            r"([A-Z]{1,5}[\.\-]?[A-Z]{0,2})\s+[\$]?([\d,]+\.?\d*)",
            line,
            re.IGNORECASE,
        )
        if match:
            ticker = match.group(1).upper().replace(" ", "")
            try:
                val = float(match.group(2).replace(",", ""))
                if val > 0 and ticker not in ("CASH", "TOTAL", "OPTION"):
                    holdings[ticker] = val
            except ValueError:
                pass
        match2 = re.search(
            r"[\$]?([\d,]+\.?\d*)\s+([A-Z]{1,5}[\.\-]?[A-Z]{0,2})\b",
            line,
            re.IGNORECASE,
        )
        if match2 and not match:
            ticker = match2.group(2).upper().replace(" ", "")
            try:
                val = float(match2.group(1).replace(",", ""))
                if val > 0 and ticker not in ("CASH", "TOTAL", "OPTION") and ticker not in holdings:
                    holdings[ticker] = val
            except ValueError:
                pass
    return holdings
