"""
review/receipt_parser.py - Fixed version
"""

from __future__ import annotations
import base64
import io
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pdfplumber
from PIL import Image
import openai
from dotenv import load_dotenv

load_dotenv()


@dataclass
class ReceiptData:
    raw_text: str          = ""
    vendor:   str          = ""
    date:     str          = ""
    amount:   float | None = None
    currency: str          = "USD"
    category: str          = ""
    attendees: list[str]   = field(default_factory=list)
    notes:    str          = ""
    parse_method: str      = ""
    parse_error:  str      = ""


def _encode_image_b64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def _gpt4o_parse_text(text: str) -> dict[str, Any]:
    """Use GPT-4o to extract structured fields from receipt text."""
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    prompt = f"""Extract fields from this receipt text and return ONLY valid JSON:
{{
  "vendor": "<business name>",
  "date": "<date YYYY-MM-DD>",
  "amount": <total as number>,
  "currency": "<USD|EUR|etc>",
  "category": "<Meal|Lodging|Flight|Ground Transport|Conference|Other>",
  "attendees": [],
  "notes": "<alcohol items, number of people, seat class, anything notable>"
}}
If a field is missing use null. Return ONLY the JSON.

Receipt text:
{text[:1500]}"""

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400,
        temperature=0,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content.strip()
    return json.loads(raw)


def _gpt4o_vision_parse(image_bytes: bytes, media_type: str = "image/jpeg") -> dict[str, Any]:
    """Use GPT-4o vision for image receipts."""
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    b64 = _encode_image_b64(image_bytes)
    prompt = """Extract fields from this receipt image and return ONLY valid JSON:
{
  "vendor": "<business name>",
  "date": "<date YYYY-MM-DD>",
  "amount": <total as number>,
  "currency": "<USD|EUR|etc>",
  "category": "<Meal|Lodging|Flight|Ground Transport|Conference|Other>",
  "attendees": [],
  "notes": "<alcohol items, number of people, seat class, anything notable>"
}
If a field is missing use null. Return ONLY the JSON."""

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:{media_type};base64,{b64}", "detail": "high"}},
                {"type": "text", "text": prompt},
            ],
        }],
        max_tokens=400,
        temperature=0,
    )
    raw = resp.choices[0].message.content.strip()
    raw = re.sub(r"^```json?\s*|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)


def parse_receipt(file_bytes: bytes, filename: str) -> ReceiptData:
    ext = Path(filename).suffix.lower()
    rd  = ReceiptData()

    try:
        if ext == ".pdf":
            # Extract text with pdfplumber
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                pages_text = [p.extract_text() or "" for p in pdf.pages]
            raw_text = "\n".join(pages_text).strip()
            rd.raw_text = raw_text

            if len(raw_text) > 50:
                # Good text — send to GPT-4o for structured extraction
                rd.parse_method = "gpt4o_text"
                parsed = _gpt4o_parse_text(raw_text)
            else:
                # Scanned PDF — use vision
                rd.parse_method = "vision_pdf"
                try:
                    from pdf2image import convert_from_bytes
                    images = convert_from_bytes(file_bytes, first_page=1, last_page=1)
                    buf = io.BytesIO()
                    images[0].save(buf, format="JPEG")
                    parsed = _gpt4o_vision_parse(buf.getvalue(), "image/jpeg")
                except Exception:
                    parsed = _gpt4o_vision_parse(file_bytes, "application/pdf")

            rd.vendor    = parsed.get("vendor") or ""
            rd.date      = str(parsed.get("date") or "")
            rd.amount    = parsed.get("amount")
            rd.currency  = parsed.get("currency") or "USD"
            rd.category  = parsed.get("category") or "Other"
            rd.attendees = parsed.get("attendees") or []
            rd.notes     = parsed.get("notes") or ""

        elif ext in (".jpg", ".jpeg", ".png", ".webp"):
            rd.parse_method = "vision_image"
            media = "image/png" if ext == ".png" else "image/jpeg"
            parsed = _gpt4o_vision_parse(file_bytes, media)
            rd.vendor    = parsed.get("vendor") or ""
            rd.date      = str(parsed.get("date") or "")
            rd.amount    = parsed.get("amount")
            rd.currency  = parsed.get("currency") or "USD"
            rd.category  = parsed.get("category") or "Other"
            rd.attendees = parsed.get("attendees") or []
            rd.notes     = parsed.get("notes") or ""
            rd.raw_text  = json.dumps(parsed)

        elif ext in (".txt", ".csv"):
            rd.parse_method = "gpt4o_text"
            rd.raw_text = file_bytes.decode("utf-8", errors="replace")
            parsed = _gpt4o_parse_text(rd.raw_text)
            rd.vendor    = parsed.get("vendor") or ""
            rd.date      = str(parsed.get("date") or "")
            rd.amount    = parsed.get("amount")
            rd.currency  = parsed.get("currency") or "USD"
            rd.category  = parsed.get("category") or "Other"
            rd.attendees = parsed.get("attendees") or []
            rd.notes     = parsed.get("notes") or ""

        else:
            rd.parse_error = f"Unsupported file type: {ext}"

    except Exception as exc:
        rd.parse_error = str(exc)

    return rd
