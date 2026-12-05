"""presentation_maker.py - add-on page for StudyMate AI.

Turns the student's own PDFs (or any topic) into a designed .pptx slide deck with a speaker script
and pictures. It does NOT change any existing StudyMate code: app.py only calls
render_presentation_page(...) from one extra sidebar page (see add_presentation.py).

Extra packages (only needed for this page; the rest of StudyMate keeps working without them):
    pip install langgraph python-pptx pillow requests
.env (all optional except the Groq key you already use):
    PIXABAY_API_KEY=...  or  UNSPLASH_ACCESS_KEY=...   # pictures (keyless Wikimedia is the fallback)
    GROQ_MODEL=openai/gpt-oss-20b                       # same default as StudyMate
    PPT_MAX_CONTEXT_CHARS=9000                          # how much PDF text is sent to the AI
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict

import streamlit as st
from pydantic import BaseModel, Field

try:  # heavy / optional packages: a missing one must never break the rest of StudyMate
    import requests
    from langchain_groq import ChatGroq
    from langgraph.graph import END, START, StateGraph
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Inches, Pt
    from PIL import Image
    PPT_READY, PPT_IMPORT_ERROR = True, ""
except ImportError as _e:  # pragma: no cover
    PPT_READY, PPT_IMPORT_ERROR = False, str(_e)

PRESENTATION_PAGE_NAME = "Presentation Maker"

# ======================================================================
# SCHEMAS
# ======================================================================
PaletteName = Literal["teal_gold", "navy_coral", "forest_sand", "charcoal_amber", "plum_rose"]


class OutlineItem(BaseModel):
    title: str = Field(description="Working title of this slide")
    purpose: str = Field(description="One sentence: what this slide must communicate")


class Outline(BaseModel):
    items: list[OutlineItem]


class Bullet(BaseModel):
    head: str = Field(description="Bold lead-in, 2-4 words")
    text: str = Field(description="1-2 informative sentences, max 22 words")


class Card(BaseModel):
    heading: str = Field(description="Card heading, max 4 words")
    points: list[str] = Field(description="3 short points (4 for comparison columns), max 12 words each")


class Slide(BaseModel):
    layout: Literal["title", "content", "cards", "comparison", "statement", "process", "closing"]
    kicker: str = Field(default="", description="Small uppercase label, max 4 words")
    title: str = ""
    subtitle: str = ""
    banner: str = Field(default="", description="One key-insight sentence (all layouts except title/statement)")
    bullets: list[Bullet] = Field(default_factory=list)
    cards: list[Card] = Field(default_factory=list)
    image_query: str = Field(default="", description="2-4 English words describing a concrete, photographable scene")
    notes: str = Field(default="", description="Spoken script for this slide, 80-120 words, natural speech")


class Deck(BaseModel):
    palette: PaletteName = Field(description="Colour palette that best fits the topic's mood")
    slides: list[Slide]


# ======================================================================
# IMAGE SOURCES
# ======================================================================
UA = {"User-Agent": "ppt-maker/1.0 (educational presentation tool)"}


def _download(url: str, dest: Path, headers: dict | None = None) -> None:
    r = requests.get(url, timeout=30, headers=headers or UA)
    r.raise_for_status()
    dest.write_bytes(r.content)


def _pixabay(q, used, folder):
    key = os.getenv("PIXABAY_API_KEY")
    if not key:
        return None
    r = requests.get(
        "https://pixabay.com/api/",
        params={"key": key, "q": q[:100], "image_type": "photo", "orientation": "horizontal",
                "per_page": 15, "safesearch": "true", "min_width": 1200, "order": "popular"},
        timeout=15,
    )
    r.raise_for_status()
    for h in r.json().get("hits", []):
        uid = f"pixabay:{h['id']}"
        if uid in used:
            continue
        dest = folder / f"pixabay_{h['id']}.jpg"
        _download(h["largeImageURL"], dest)  # free API gives up to 1280px
        used.add(uid)
        return {"path": str(dest), "credit": h.get("user", "Pixabay"), "source": "Pixabay", "url": h.get("pageURL", "")}
    return None


def _unsplash(q, used, folder):
    key = os.getenv("UNSPLASH_ACCESS_KEY")
    if not key:
        return None
    headers = {"Authorization": f"Client-ID {key}", "Accept-Version": "v1"}
    r = requests.get(
        "https://api.unsplash.com/search/photos", headers=headers, timeout=15,
        params={"query": q, "orientation": "landscape", "per_page": 10, "content_filter": "high"},
    )
    r.raise_for_status()
    for p in r.json().get("results", []):
        uid = f"unsplash:{p['id']}"
        if uid in used:
            continue
        dest = folder / f"unsplash_{p['id']}.jpg"
        _download(p["urls"]["raw"] + "&w=1920&q=80&fm=jpg", dest)
        try:  # Unsplash guidelines ask apps to ping the download endpoint
            requests.get(p["links"]["download_location"], headers=headers, timeout=10)
        except Exception:
            pass
        used.add(uid)
        return {"path": str(dest), "credit": p["user"]["name"], "source": "Unsplash", "url": p["links"]["html"]}
    return None


def _pexels(q, used, folder):
    key = os.getenv("PEXELS_API_KEY")  # only works if you already have an old key
    if not key:
        return None
    r = requests.get(
        "https://api.pexels.com/v1/search", headers={"Authorization": key}, timeout=15,
        params={"query": q, "orientation": "landscape", "per_page": 8, "size": "large"},
    )
    r.raise_for_status()
    for p in r.json().get("photos", []):
        uid = f"pexels:{p['id']}"
        if uid in used:
            continue
        dest = folder / f"pexels_{p['id']}.jpg"
        try:
            _download(p["src"]["original"] + "?auto=compress&cs=tinysrgb&w=1920", dest)
        except Exception:
            _download(p["src"]["large2x"], dest)
        used.add(uid)
        return {"path": str(dest), "credit": p["photographer"], "source": "Pexels", "url": p["url"]}
    return None


def _wikimedia(q, used, folder):
    """No API key needed. Quality varies, so it is the last fallback."""
    r = requests.get(
        "https://commons.wikimedia.org/w/api.php", headers=UA, timeout=20,
        params={"action": "query", "format": "json", "generator": "search",
                "gsrsearch": f"filetype:bitmap {q}", "gsrnamespace": 6, "gsrlimit": 15,
                "prop": "imageinfo", "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 1920},
    )
    r.raise_for_status()
    pages = ((r.json().get("query") or {}).get("pages") or {}).values()
    for p in sorted(pages, key=lambda x: x.get("index", 0)):
        ii = (p.get("imageinfo") or [None])[0]
        if not ii or ii.get("mime") != "image/jpeg" or ii.get("width", 0) < 1600 or ii.get("height", 0) < 900:
            continue
        uid = f"wiki:{p['pageid']}"
        if uid in used:
            continue
        dest = folder / f"wiki_{p['pageid']}.jpg"
        _download(ii.get("thumburl") or ii["url"], dest)
        artist = ii.get("extmetadata", {}).get("Artist", {}).get("value", "")
        artist = re.sub(r"<[^>]+>", "", artist).strip()[:40] or "Wikimedia Commons"
        used.add(uid)
        return {"path": str(dest), "credit": artist, "source": "Wikimedia Commons", "url": ii.get("descriptionurl", "")}
    return None


PROVIDERS = {"pixabay": _pixabay, "unsplash": _unsplash, "pexels": _pexels, "wikimedia": _wikimedia}


def active_providers() -> list[str]:
    order = [x.strip().lower() for x in os.getenv("IMAGE_PROVIDERS", "pixabay,unsplash,pexels,wikimedia").split(",")]
    need = {"pixabay": "PIXABAY_API_KEY", "unsplash": "UNSPLASH_ACCESS_KEY", "pexels": "PEXELS_API_KEY"}
    return [p for p in order if p in PROVIDERS and (p not in need or os.getenv(need[p]))]


def fetch_image(query: str, used: set, folder: Path) -> dict | None:
    folder.mkdir(parents=True, exist_ok=True)
    words = query.split()
    queries = [query] + ([" ".join(words[:2])] if len(words) > 2 else [])
    for q in queries:  # full query first, then a shorter one
        for name in active_providers():
            try:
                res = PROVIDERS[name](q, used, folder)
            except Exception:  # bad key / rate limit / network -> try next provider
                continue
            if res:
                return res
    return None


# ======================================================================
# PPTX BUILDER
# ======================================================================
W, H = 13.333, 7.5
HEAD_FONT, BODY_FONT = "Georgia", "Calibri"

PALETTES = {
    #                 dark       accent    light bg   ink       muted     on-dark text
    "teal_gold":      dict(primary="12485A", accent="D9A21B", bg="F4F8F9", ink="1B2B34", muted="6B7B84", soft="DCE8EC"),
    "navy_coral":     dict(primary="1B2A49", accent="F0645A", bg="F6F7FB", ink="1A2233", muted="6E7685", soft="DDE2EE"),
    "forest_sand":    dict(primary="1F4D3A", accent="D8B26E", bg="F7F5EF", ink="1E2A24", muted="70786F", soft="E1EAD9"),
    "charcoal_amber": dict(primary="25282D", accent="F2A33A", bg="F5F5F3", ink="202225", muted="74777C", soft="E4E4E1"),
    "plum_rose":      dict(primary="4A2545", accent="E88FA8", bg="FAF6F8", ink="2A1B28", muted="80707D", soft="EBDDE8"),
}

_TMP = Path(tempfile.mkdtemp(prefix="ppt_img_"))
_counter = 0


# ---------- small helpers ----------
def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def R(t, size, color, bold=False, italic=False, font=BODY_FONT, spc=None):
    return dict(t=t, size=size, color=color, bold=bold, italic=italic, font=font, spc=spc)


def P(*runs, after=0, line=None, align="left"):
    return dict(runs=list(runs), after=after, line=line, align=align)


def fit(text: str, size: float, max_chars: int, floor: float = 0.72) -> float:
    """Shrink font size for long text so titles never overflow their box."""
    if len(text) <= max_chars:
        return size
    return max(size * floor, size * max_chars / len(text))


def scale(total: int, base: float, limit: int, floor: float = 0.82) -> float:
    """Shrink body font when a block holds more text than fits (height ~ chars * size^2)."""
    if total <= limit:
        return base
    return max(base * floor, base * (limit / total) ** 0.5)


def rect(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def add_text(slide, x, y, w, h, paras, anchor="top"):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[p["align"]]
        para.space_after = Pt(p["after"])
        if p["line"]:
            para.line_spacing = p["line"]
        for r in p["runs"]:
            run = para.add_run()
            run.text = r["t"]
            f = run.font
            f.size, f.bold, f.italic, f.name = Pt(r["size"]), r["bold"], r["italic"], r["font"]
            f.color.rgb = rgb(r["color"])
            if r["spc"]:
                run._r.get_or_add_rPr().set("spc", str(r["spc"]))
    return tb


def new_slide(prs, bg):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(bg)
    return slide


# ---------- images ----------
def prepare_image(path, w_in, h_in, overlay=None, tint="000000", fallback=None):
    """Cover-crop to the exact box. overlay=(alpha_left, alpha_right) 0-255 darkens it for text."""
    global _counter
    if path:
        img = Image.open(path).convert("RGB")
    else:  # no photo found -> soft solid fallback so the layout never breaks
        img = Image.new("RGB", (1600, 1000), rgb_tuple(fallback or tint))

    tw, th = int(w_in * 150), int(h_in * 150)
    scale = max(tw / img.width, th / img.height)
    img = img.resize((int(img.width * scale) + 1, int(img.height * scale) + 1), Image.LANCZOS)
    left, top = (img.width - tw) // 2, (img.height - th) // 2
    img = img.crop((left, top, left + tw, top + th))

    if overlay:
        a_left, a_right = overlay
        grad = Image.linear_gradient("L").rotate(90).resize((tw, th))  # 0 at left -> 255 at right
        mask = grad.point(lambda v: int(a_left + (a_right - a_left) * v / 255))
        img = Image.composite(Image.new("RGB", (tw, th), rgb_tuple(tint)), img, mask)

    _counter += 1
    out = _TMP / f"img_{_counter}.jpg"
    img.save(out, quality=88)
    return str(out)


def rgb_tuple(h):
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def place_image(slide, img, x, y, w, h, pal, alt, overlay=None):
    path = prepare_image(img["path"] if img else None, w, h, overlay, tint=pal["primary"], fallback=pal["primary"])
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    pic._element.nvPicPr.cNvPr.set("descr", alt)  # alt text for accessibility


def credit(img):
    return f"Photo: {img['credit']} / {img.get('source', 'Pexels')}"


def oval(slide, x, y, d, fill):
    o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    o.fill.solid()
    o.fill.fore_color.rgb = rgb(fill)
    o.line.fill.background()
    o.shadow.inherit = False


def footer(slide, pal, deck_title, n, x, w, img=None, dark=False):
    color = pal["soft"] if dark else pal["muted"]
    add_text(slide, x, 7.0, w * 0.6, 0.25, [P(R(deck_title[:60], 9, color))])
    right = f"{credit(img)}   |   {n}" if img else str(n)
    add_text(slide, x + w * 0.4, 7.0, w * 0.6, 0.25, [P(R(right, 9, color), align="right")])


# ---------- layouts ----------
def slide_title(prs, s: Slide, img, pal, n, deck_title):
    sl = new_slide(prs, pal["primary"])
    place_image(sl, img, 0, 0, W, H, pal, s.image_query, overlay=(245, 120))
    rect(sl, 0, 0, 0.3, H, pal["accent"])
    add_text(sl, 1.0, 2.15, 9, 0.35, [P(R(s.kicker.upper(), 12, pal["accent"], bold=True, spc=250))])
    add_text(sl, 1.0, 2.6, 8.8, 2.3,
             [P(R(s.title, fit(s.title, 44, 55), "FFFFFF", bold=True, font=HEAD_FONT), line=1.05)])
    add_text(sl, 1.0, 5.0, 7.8, 1.2, [P(R(s.subtitle, 18, pal["soft"]), line=1.15)])
    if img:
        add_text(sl, 8.3, 7.0, 4.7, 0.25, [P(R(credit(img), 9, pal["soft"]), align="right")])


def slide_content(prs, s: Slide, img, pal, n, deck_title, flip):
    sl = new_slide(prs, pal["bg"])
    img_w = 5.0
    img_x = 0 if flip else W - img_w
    tx = img_w + 0.8 if flip else 0.8
    tw = W - img_w - 1.6
    place_image(sl, img, img_x, 0, img_w, H, pal, s.image_query)
    rect(sl, img_w if flip else img_x - 0.09, 0, 0.09, H, pal["accent"])

    add_text(sl, tx, 0.6, tw, 0.3, [P(R(s.kicker.upper(), 10, pal["primary"], bold=True, spc=200))])
    add_text(sl, tx, 0.95, tw, 1.1,
             [P(R(s.title, fit(s.title, 28, 48), pal["primary"], bold=True, font=HEAD_FONT), line=1.0)])

    bullets = s.bullets[:4]
    top = 2.2
    row = 0.95 if len(bullets) >= 4 else 1.2
    for i, b in enumerate(bullets):
        y = top + i * row
        size = 13.5 if len(b.text) <= 140 else 12.5
        rect(sl, tx, y + 0.04, 0.07, row - 0.28, pal["accent"])
        add_text(sl, tx + 0.28, y, tw - 0.28, row - 0.08, [
            P(R(b.head, 15, pal["primary"], bold=True), after=2),
            P(R(b.text, size, pal["ink"]), line=1.03),
        ])
    if s.banner:  # key-insight strip
        rect(sl, tx, 6.1, tw, 0.68, pal["primary"])
        add_text(sl, tx + 0.25, 6.1, tw - 0.5, 0.68, [P(
            R("KEY INSIGHT   ", 9, pal["accent"], bold=True, spc=150),
            R(s.banner, fit(s.banner, 12.5, 95, 0.8), "FFFFFF", bold=True), line=1.0)], anchor="middle")
    footer(sl, pal, deck_title, n, tx, tw, img)


def header_band(sl, s: Slide, img, pal):
    """Photo band with kicker + title, optional key-message strip. Returns y where body starts."""
    band_h = 1.9
    place_image(sl, img, 0, 0, W, band_h, pal, s.image_query, overlay=(225, 175))
    add_text(sl, 0.8, 0.45, 11.7, 0.3, [P(R(s.kicker.upper(), 10, pal["accent"], bold=True, spc=200))])
    add_text(sl, 0.8, 0.82, 11.7, 1.0,
             [P(R(s.title, fit(s.title, 28, 56), "FFFFFF", bold=True, font=HEAD_FONT), line=1.0)])
    if not s.banner:
        return band_h + 0.25
    rect(sl, 0, band_h, W, 0.8, pal["primary"])
    add_text(sl, 0.8, band_h, 11.7, 0.8,
             [P(R(s.banner, fit(s.banner, 16, 110, 0.8), "FFFFFF", bold=True), align="center")], anchor="middle")
    return band_h + 0.8 + 0.25


def slide_cards(prs, s: Slide, img, pal, n, deck_title):
    sl = new_slide(prs, pal["bg"])
    top = header_band(sl, s, img, pal)
    cards = s.cards[:3]
    gap, total = 0.35, W - 1.6
    cw = (total - gap * (len(cards) - 1)) / max(len(cards), 1)
    ch = 6.85 - top
    size = scale(max((sum(len(p) for p in c.points[:3]) for c in cards), default=0), 14, 300)
    for i, c in enumerate(cards):
        x = 0.8 + i * (cw + gap)
        rect(sl, x, top, cw, ch, "FFFFFF", line="D5DEE2")
        rect(sl, x, top, cw, 0.08, pal["accent"])
        paras = [P(R(c.heading, 17.5, pal["primary"], bold=True, font=HEAD_FONT), after=9, line=1.0)]
        for pt in c.points[:3]:
            paras.append(P(R("\u25A0  ", 8, pal["accent"]), R(pt, size, pal["ink"]), after=8, line=1.03))
        add_text(sl, x + 0.28, top + 0.3, cw - 0.56, ch - 0.4, paras)
    footer(sl, pal, deck_title, n, 0.8, 11.7, img)


def slide_comparison(prs, s: Slide, img, pal, n, deck_title):
    sl = new_slide(prs, pal["bg"])
    top = header_band(sl, s, img, pal)
    cards = s.cards[:2]
    gap = 0.9
    cw = (W - 1.6 - gap) / 2
    ch = 6.85 - top
    size = scale(max((sum(len(p) for p in c.points[:4]) for c in cards), default=0), 15, 400)
    for i, c in enumerate(cards):
        x = 0.8 + i * (cw + gap)
        rect(sl, x, top, cw, ch, "FFFFFF", line="D5DEE2")
        rect(sl, x, top, cw, 0.62, pal["muted"] if i == 0 else pal["primary"])
        add_text(sl, x + 0.3, top, cw - 0.6, 0.62,
                 [P(R(c.heading, 17, "FFFFFF", bold=True, font=HEAD_FONT))], anchor="middle")
        paras = [P(R("\u25A0  ", 8, pal["accent"]), R(pt, size, pal["ink"]), after=9, line=1.03) for pt in c.points[:4]]
        add_text(sl, x + 0.3, top + 0.85, cw - 0.6, ch - 0.95, paras)
    d = 0.62
    cx = 0.8 + cw + (gap - d) / 2
    oval(sl, cx, top + ch / 2 - d / 2, d, pal["accent"])
    add_text(sl, cx, top + ch / 2 - d / 2, d, d, [P(R("VS", 12, pal["primary"], bold=True), align="center")], anchor="middle")
    footer(sl, pal, deck_title, n, 0.8, 11.7, img)


def slide_process(prs, s: Slide, img, pal, n, deck_title):
    sl = new_slide(prs, pal["bg"])
    top = header_band(sl, s, img, pal)
    steps = s.bullets[:4]
    k = max(len(steps), 1)
    gap = 0.3
    cw = (W - 1.6 - gap * (k - 1)) / k
    ch = 6.85 - top
    size = scale(max((len(b.text) for b in steps), default=0), 14.5, 150)
    for i, b in enumerate(steps):
        x = 0.8 + i * (cw + gap)
        rect(sl, x, top, cw, ch, "FFFFFF", line="D5DEE2")
        rect(sl, x, top, cw, 0.08, pal["accent"])
        add_text(sl, x + 0.28, top + 0.3, cw - 0.56, ch - 0.4, [
            P(R(f"{i + 1:02d}", 34, pal["accent"], bold=True, font=HEAD_FONT), after=6),
            P(R(b.head, 17, pal["primary"], bold=True), after=6, line=1.0),
            P(R(b.text, size, pal["ink"]), line=1.05),
        ])
    footer(sl, pal, deck_title, n, 0.8, 11.7, img)


def slide_statement(prs, s: Slide, img, pal, n, deck_title):
    sl = new_slide(prs, pal["primary"])
    place_image(sl, img, 0, 0, W, H, pal, s.image_query, overlay=(225, 160))
    rect(sl, 1.0, 2.0, 1.1, 0.08, pal["accent"])
    add_text(sl, 1.0, 1.55, 9, 0.3, [P(R(s.kicker.upper(), 11, pal["accent"], bold=True, spc=250))])
    add_text(sl, 1.0, 2.35, 9.2, 3.0,
             [P(R(s.title, fit(s.title, 40, 70), "FFFFFF", bold=True, italic=True, font=HEAD_FONT), line=1.08)])
    if s.subtitle:
        add_text(sl, 1.0, 5.5, 8.5, 0.9, [P(R(s.subtitle, 16, pal["soft"]), line=1.15)])
    add_text(sl, 1.0, 7.0, 4, 0.25, [P(R(deck_title, 9, pal["soft"]))])
    right = f"{credit(img)}   |   {n}" if img else str(n)
    add_text(sl, 8.3, 7.0, 4.7, 0.25, [P(R(right, 9, pal["soft"]), align="right")])


def slide_closing(prs, s: Slide, img, pal, n, deck_title):
    sl = new_slide(prs, pal["primary"])
    img_w = 4.8
    place_image(sl, img, 0, 0, img_w, H, pal, s.image_query)
    rect(sl, img_w, 0, 0.09, H, pal["accent"])
    tx, tw = img_w + 0.8, W - img_w - 1.5

    add_text(sl, tx, 0.7, tw, 0.3, [P(R((s.kicker or "Key takeaways").upper(), 10, pal["accent"], bold=True, spc=200))])
    add_text(sl, tx, 1.05, tw, 1.1,
             [P(R(s.title, fit(s.title, 30, 44), "FFFFFF", bold=True, font=HEAD_FONT), line=1.0)])
    bullets = s.bullets[:3]
    top, row = 2.3, 1.1
    for i, b in enumerate(bullets):
        y = top + i * row
        rect(sl, tx, y + 0.04, 0.07, row - 0.3, pal["accent"])
        add_text(sl, tx + 0.28, y, tw - 0.28, row - 0.1, [
            P(R(b.head, 16, pal["accent"], bold=True), after=3),
            P(R(b.text, 14 if len(b.text) <= 140 else 13, pal["soft"]), line=1.05),
        ])
    rect(sl, tx, 5.7, tw, 1.1, pal["accent"])
    add_text(sl, tx + 0.3, 5.7, tw - 0.6, 1.1,
             [P(R(s.banner, fit(s.banner, 15, 120), pal["primary"], bold=True), align="center", line=1.05)],
             anchor="middle")
    footer(sl, pal, deck_title, n, tx, tw, img, dark=True)


# ---------- public API ----------
def build_deck(deck: Deck, images: dict, out_path: str) -> str:
    pal = PALETTES[deck.palette]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    deck_title = deck.slides[0].title
    prs.core_properties.title = deck_title

    content_idx = 0
    for i, s in enumerate(deck.slides):
        img, n = images.get(i), i + 1
        if s.layout == "title":
            slide_title(prs, s, img, pal, n, deck_title)
        elif s.layout == "cards":
            slide_cards(prs, s, img, pal, n, deck_title)
        elif s.layout == "comparison":
            slide_comparison(prs, s, img, pal, n, deck_title)
        elif s.layout == "process":
            slide_process(prs, s, img, pal, n, deck_title)
        elif s.layout == "statement":
            slide_statement(prs, s, img, pal, n, deck_title)
        elif s.layout == "closing":
            slide_closing(prs, s, img, pal, n, deck_title)
        else:
            slide_content(prs, s, img, pal, n, deck_title, flip=(content_idx % 2 == 1))
            content_idx += 1
        prs.slides[-1].notes_slide.notes_text_frame.text = s.notes  # speaker script

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    return out_path


def build_script_text(deck: Deck) -> str:
    parts = [f"PRESENTATION SCRIPT: {deck.slides[0].title}\n"]
    for i, s in enumerate(deck.slides, 1):
        parts.append(f"--- Slide {i}: {s.title} ---\n{s.notes.strip()}\n")
    return "\n".join(parts)


# ======================================================================
# LANGGRAPH WORKFLOW
# ======================================================================
MAX_ATTEMPTS = 3
_OUT = {"dir": Path("output")}  # set by the page to <data_dir>/presentations


class State(TypedDict, total=False):
    # inputs
    topic: str
    n_slides: int
    audience: str
    tone: str
    language: str
    # working data
    layouts: list[str]
    outline: Outline
    deck: Deck
    images: dict
    missing_images: list[int]
    context: str  # text taken from the student's PDFs (optional)
    feedback: str
    attempts: int
    # outputs
    pptx_path: str
    script_path: str


# ---------- LLM helper ----------

LAYOUTS = ("title", "content", "cards", "comparison", "statement", "process", "closing")
PALETTE_NAMES = ("teal_gold", "navy_coral", "forest_sand", "charcoal_amber", "plum_rose")
JSON_SHAPES = {
    "Outline": '{"items": [{"title": "...", "purpose": "..."}]}',
    "Deck": ('{"palette": "teal_gold", "slides": [{"layout": "content", "kicker": "...", "title": "...", '
             '"subtitle": "", "banner": "...", "bullets": [{"head": "...", "text": "..."}], '
             '"cards": [{"heading": "...", "points": ["...", "..."]}], "image_query": "...", "notes": "..."}]}'),
}


def _provider() -> str:
    return os.getenv("LLM_PROVIDER", "groq").lower()


def _model_candidates() -> list:
    """Primary model first; if it keeps failing, try a stronger fallback model."""
    if _provider() == "gemini":
        return [None]
    primary = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    fallback = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
    return [primary] + ([fallback] if fallback and fallback != primary else [])


def _llm(temperature: float, model=None, json_mode: bool = False):
    if _provider() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        extra = {"response_mime_type": "application/json"} if json_mode else {}
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            temperature=temperature, max_retries=2, **extra)
    return ChatGroq(model=model, temperature=temperature, max_retries=2,
                    max_tokens=int(os.getenv("MAX_TOKENS", "6000")))


def _json_runnable(temperature: float, model):
    llm = _llm(temperature, model, json_mode=True)
    if _provider() == "gemini":
        return llm
    opts = {"response_format": {"type": "json_object"}}  # Groq JSON mode
    if model and "gpt-oss" in model:  # reasoning model: keep thinking short so it can still answer
        opts["reasoning_effort"] = os.getenv("REASONING_EFFORT", "low")
    return llm.bind(**opts)


def _text_of(msg) -> str:
    c = msg.content
    if isinstance(c, list):
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return (c or "").strip()


def _normalize(schema, data):
    """Forgive small formatting slips from the model instead of failing."""
    if schema is Outline and isinstance(data, list):
        data = {"items": data}
    if schema is Deck:
        if isinstance(data, list):
            data = {"slides": data}
        if isinstance(data, dict) and "slides" not in data:
            for v in data.values():  # e.g. {"presentation": {"slides": [...]}}
                if isinstance(v, dict) and "slides" in v:
                    data = v
                    break
        if isinstance(data, dict):
            if data.get("palette") not in PALETTE_NAMES:
                data["palette"] = "teal_gold"
            for sl in data.get("slides") or []:
                if not isinstance(sl, dict):
                    continue
                if sl.get("layout") not in LAYOUTS:
                    sl["layout"] = "content"  # real layout is fixed later by the review node
                for k in ("kicker", "title", "subtitle", "banner", "image_query", "notes"):
                    if sl.get(k) is None:
                        sl[k] = ""
                sl["bullets"] = [{"head": "", "text": x} if isinstance(x, str) else x for x in (sl.get("bullets") or [])]
                sl["cards"] = sl.get("cards") or []
                for c in sl["cards"]:
                    if isinstance(c, dict):
                        c["points"] = [str(p) for p in (c.get("points") or [])]
    return data


def _parse(schema, msg):
    text = _text_of(msg)
    if not text:
        reason = (getattr(msg, "response_metadata", None) or {}).get("finish_reason", "?")
        raise ValueError(f"empty reply (finish_reason={reason})")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\{\[]", text)
        end = max(text.rfind("}"), text.rfind("]"))
        if not m or end < m.start():
            raise ValueError("reply contains no JSON")
        data = json.loads(text[m.start(): end + 1])
    return schema.model_validate(_normalize(schema, data))


def structured(schema, system: str, user: str, temperature: float = 0.5):
    """JSON mode -> validate -> retry with the error -> fallback model -> tool-calling. Never silent."""
    hint = ("Reply with ONLY one valid JSON object (no markdown, no commentary) in exactly this shape:\n"
            + JSON_SHAPES[schema.__name__])
    messages = [("system", system + "\n\n" + hint), ("human", user)]
    errors = []
    for model in _model_candidates():
        feedback = None
        for attempt in range(2):
            msgs = messages + ([("human", f"Your previous reply was rejected: {feedback}. "
                                          "Return ONLY the corrected JSON.")] if feedback else [])
            try:
                return _parse(schema, _json_runnable(temperature, model).invoke(msgs))
            except Exception as e:
                feedback = re.sub(r"\s+", " ", str(e))[:250]
                errors.append(f"[{model or 'gemini'} try {attempt + 1}] {feedback}")
                if "429" in feedback or "rate limit" in feedback.lower():
                    break  # same model is throttled -> go to the next model
    try:  # last resort: native tool-calling
        return _llm(temperature, _model_candidates()[0]).with_structured_output(schema).invoke(
            [("system", system), ("human", user)])
    except Exception as e:
        detail = re.sub(r"\s+", " ", str(e))[:250]
        errors.append("[tool-calling] " + detail)
    raise RuntimeError("AI theke thik JSON paoa jayni. Details:\n" + "\n".join(errors))


def layout_plan(n: int) -> list[str]:
    """Deterministic slide structure: variety without relying on the LLM."""
    n = max(5, min(n, 14))
    middle = ["content", "cards", "comparison", "content", "statement", "process",
              "content", "cards", "comparison", "content", "statement", "process"]
    return ["title"] + middle[: n - 2] + ["closing"]


# ---------- nodes ----------
def outline_node(state: State) -> dict:
    layouts = layout_plan(state.get("n_slides", 8))
    plan = "\n".join(f"Slide {i}: layout = {l}" for i, l in enumerate(layouts, 1))
    system = (
        "You are a senior presentation strategist. Build a clear story arc: hook, context, "
        "evidence, contrast, practical advice, memorable close. Titles must be short and punchy."
    )
    user = (
        f"Topic: {state['topic']}\nAudience: {state.get('audience', 'general')}\n"
        f"Tone: {state.get('tone', 'professional')}\nLanguage for all text: {state.get('language', 'English')}\n\n"
        f"Create an outline with EXACTLY {len(layouts)} items, one per slide, in this order:\n{plan}\n"
        "'statement' slides carry one powerful sentence or statistic. 'title' is the opening, "
        "'closing' is the conclusion with takeaways."
    )
    if state.get("context"):
        user += ("\n\nSOURCE MATERIAL from the student's own books. Build the story ONLY from this material "
                 "and never mention page numbers, chapters or file names:\n" + state["context"][:4000])
    for _ in range(2):
        outline = structured(Outline, system, user, temperature=0.6)
        if len(outline.items) >= len(layouts):
            outline.items = outline.items[: len(layouts)]
            return {"outline": outline, "layouts": layouts, "attempts": 0, "feedback": ""}
    raise RuntimeError("Outline slide count thik hoyni, abar try koro.")


WRITE_RULES = """Make the deck rich and informative, like a real consultant-quality presentation. Use concrete facts,
examples, causes and consequences instead of vague phrases. Do NOT invent statistics, numbers, quotes or sources;
if unsure, describe trends qualitatively. Fill every slide following its layout rules exactly:
- title:      kicker (category, max 4 words), title (engaging, max 12 words), subtitle (max 20 words). No bullets/cards.
- content:    kicker, title (max 8 words), EXACTLY 4 bullets {head 2-4 words, text 1-2 informative sentences, max 22 words},
              banner = key insight sentence (max 20 words).
- cards:      kicker, title (max 8 words), banner (key message, max 20 words),
              exactly 3 cards {heading max 4 words, exactly 3 points, max 12 words each}.
- comparison: kicker, title (max 8 words), banner (max 20 words), exactly 2 cards that contrast each other
              (e.g. Then vs Now, Myth vs Reality, Pros vs Cons): {heading max 4 words, exactly 4 points, max 12 words each}.
- process:    kicker, title (max 8 words), banner (max 20 words), exactly 4 bullets = sequential steps/stages
              {head 2-4 words, text max 22 words}.
- statement:  kicker, title = ONE powerful statement/question (max 14 words), subtitle = supporting line (max 20 words).
- closing:    kicker "Key takeaways", title (max 8 words), exactly 3 bullets {head, text max 22 words}, banner = final verdict (max 25 words).
For EVERY slide:
- image_query: 2-4 ENGLISH words for a concrete, photographable scene (e.g. "students graduation ceremony",
  "doctor reviewing scan"), never abstract words like "success" or "growth".
- notes: the spoken SCRIPT, 80-120 words, natural first-person speech a presenter can read aloud,
  adding explanation, an example or a story beyond the slide text, ending with a smooth transition (except the last slide).
Pick the palette that matches the topic mood (teal_gold, navy_coral, forest_sand, charcoal_amber, plum_rose)."""


def write_node(state: State) -> dict:
    outline = "\n".join(
        f"Slide {i} [{lay}]: {it.title} -- {it.purpose}"
        for i, (lay, it) in enumerate(zip(state["layouts"], state["outline"].items), 1)
    )
    system = "You are an expert presentation writer and speech coach.\n" + WRITE_RULES
    user = (
        f"Topic: {state['topic']}\nAudience: {state.get('audience', 'general')}\n"
        f"Tone: {state.get('tone', 'professional')}\n"
        f"Write all slide text and scripts in: {state.get('language', 'English')} "
        "(image_query always English).\n\n"
        f"Outline ({len(state['layouts'])} slides, keep this order and these layouts):\n{outline}"
    )
    if state.get("context"):
        user += ("\n\nSOURCE MATERIAL from the student's own books. Use ONLY facts found here; do not add outside "
                 "facts, and never mention page numbers, chapters or file names:\n" + state["context"])
    if state.get("feedback"):
        user += f"\n\nFix these problems from the previous attempt:\n{state['feedback']}"
    deck = structured(Deck, system, user, temperature=0.5)
    return {"deck": deck}


def review_node(state: State) -> dict:
    """Cheap rule-based QA (no extra LLM call). Problems are fed back into `write`."""
    deck, layouts = state["deck"], state["layouts"]
    problems = []
    if len(deck.slides) != len(layouts):
        problems.append(f"Need exactly {len(layouts)} slides, got {len(deck.slides)}.")
    else:
        for i, (s, lay) in enumerate(zip(deck.slides, layouts), 1):
            s.layout = lay  # structure is fixed by code
            if lay == "content" and len(s.bullets) != 4:
                problems.append(f"Slide {i}: needs exactly 4 bullets.")
            if lay == "process" and not 3 <= len(s.bullets) <= 4:
                problems.append(f"Slide {i}: needs 3-4 step bullets.")
            if lay == "closing" and len(s.bullets) != 3:
                problems.append(f"Slide {i}: needs exactly 3 bullets.")
            if lay == "cards" and (len(s.cards) != 3 or any(len(c.points) < 3 for c in s.cards)):
                problems.append(f"Slide {i}: needs 3 cards with 3 points each.")
            if lay == "comparison" and (len(s.cards) != 2 or any(len(c.points) < 3 for c in s.cards)):
                problems.append(f"Slide {i}: needs 2 contrasting cards with 4 points each.")
            if lay not in ("title", "statement") and not s.banner.strip():
                problems.append(f"Slide {i}: banner is empty.")
            if len(s.notes.split()) < 60:
                problems.append(f"Slide {i}: script too short (need 80-120 words).")
            if not s.image_query.strip():
                problems.append(f"Slide {i}: image_query is empty.")
            if not s.title.strip():
                problems.append(f"Slide {i}: title is empty.")
    return {"feedback": "\n".join(problems), "attempts": state.get("attempts", 0) + 1}


def route_after_review(state: State) -> str:
    if state["feedback"] and state["attempts"] < MAX_ATTEMPTS:
        return "write"
    return "images"


def images_node(state: State) -> dict:
    folder = _OUT["dir"] / "images"
    used, images = set(), {}
    for i, sl in enumerate(state["deck"].slides):
        images[i] = fetch_image(sl.image_query or sl.title or "office", used, folder)  # never raises; None = not found
    missing = [i + 1 for i, v in images.items() if v is None]
    return {"images": images, "missing_images": missing}


def build_node(state: State) -> dict:
    slug = re.sub(r"[^a-z0-9]+", "_", state["topic"].lower()).strip("_")[:40] or "presentation"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pptx = build_deck(state["deck"], state["images"], str(_OUT["dir"] / f"{slug}_{stamp}.pptx"))
    script = _OUT["dir"] / f"{slug}_{stamp}_script.txt"
    script.write_text(build_script_text(state["deck"]), encoding="utf-8")
    return {"pptx_path": pptx, "script_path": str(script)}


# ---------- graph ----------
def build_graph():
    g = StateGraph(State)
    g.add_node("outline", outline_node)
    g.add_node("write", write_node)
    g.add_node("review", review_node)
    g.add_node("images", images_node)
    g.add_node("build", build_node)

    g.add_edge(START, "outline")
    g.add_edge("outline", "write")
    g.add_edge("write", "review")
    g.add_conditional_edges("review", route_after_review, {"write": "write", "images": "images"})
    g.add_edge("images", "build")
    g.add_edge("build", END)
    return g.compile()




# ======================================================================
# DATABASE (own table, created on first use - StudyMate's init_db() is untouched)
# ======================================================================
def _db_init(get_db) -> None:
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS presentations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT,
            slides INTEGER,
            pptx_path TEXT,
            script_path TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def _db_add(get_db, topic: str, slides: int, pptx_path: str, script_path: str) -> None:
    conn = get_db()
    conn.execute(
        "INSERT INTO presentations(topic, slides, pptx_path, script_path, created_at) VALUES (?, ?, ?, ?, ?)",
        (topic, slides, pptx_path, script_path, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


def _db_list(get_db) -> list:
    conn = get_db()
    rows = conn.execute(
        "SELECT id, topic, slides, pptx_path, script_path, created_at FROM presentations ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return rows


def _db_delete(get_db, pres_id: int) -> None:
    conn = get_db()
    row = conn.execute("SELECT pptx_path, script_path FROM presentations WHERE id=?", (pres_id,)).fetchone()
    if row:
        for p in row:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
        conn.execute("DELETE FROM presentations WHERE id=?", (pres_id,))
        conn.commit()
    conn.close()


# ======================================================================
# STREAMLIT PAGE
# ======================================================================
PPT_LABELS = {
    "outline": "Building the story outline...",
    "write": "Writing slides and speaker script...",
    "review": "Checking quality...",
    "images": "Finding pictures...",
    "build": "Creating the .pptx file...",
}
PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"


@st.cache_resource
def _get_graph():
    return build_graph()


def _show_result(res: dict, key_prefix: str) -> None:
    if res.get("missing_images"):
        st.warning(f"No picture was found for slide(s) {res['missing_images']}. "
                   "The slides still work; add a PIXABAY_API_KEY in .env for better pictures.")
    c1, c2 = st.columns(2)
    with open(res["pptx_path"], "rb") as f:
        c1.download_button("Download .pptx", f.read(), file_name=os.path.basename(res["pptx_path"]),
                           mime=PPTX_MIME, use_container_width=True, key=f"{key_prefix}_pptx")
    with open(res["script_path"], "rb") as f:
        c2.download_button("Download script (.txt)", f.read(), file_name=os.path.basename(res["script_path"]),
                           use_container_width=True, key=f"{key_prefix}_script")
    st.markdown("##### Speaker script")
    for i, s in enumerate(res["deck"].slides, 1):
        with st.expander(f"Slide {i}: {s.title}"):
            st.write(s.notes)


def render_presentation_page(select_documents, retrieve_context, get_db, data_dir) -> None:
    """Entry point called from StudyMate's page router."""
    st.markdown('<div class="main-title">Presentation Maker</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Turn your study materials or any topic into a designed slide deck '
        'with pictures and a speaker script.</div>', unsafe_allow_html=True)

    if not PPT_READY:
        st.error("Presentation Maker needs a few extra packages. Install them, then restart the app:")
        st.code("pip install langgraph python-pptx pillow requests")
        st.caption(f"Details: {PPT_IMPORT_ERROR}")
        return

    _OUT["dir"] = Path(data_dir) / "presentations"
    _OUT["dir"].mkdir(parents=True, exist_ok=True)
    _db_init(get_db)

    tab_new, tab_saved = st.tabs(["Create presentation", "My presentations"])

    # ---------------- create ----------------
    with tab_new:
        source = st.radio("Content source", ["From my PDFs", "General topic (no PDFs)"],
                          horizontal=True, key="ppt_source")
        selected_ids = select_documents() if source == "From my PDFs" else []

        topic = st.text_input("Presentation topic", key="ppt_topic",
                              placeholder="Example: Ultrasound Working Principle")
        c1, c2, c3 = st.columns(3)
        n_slides = c1.slider("Slides", 5, 14, 8, key="ppt_slides")
        language = c2.selectbox("Language", ["English", "Italian", "Bengali", "Arabic", "Spanish", "French"],
                                key="ppt_language")
        tone = c3.selectbox("Tone", ["Professional", "Academic", "Inspiring", "Casual", "Persuasive"],
                            key="ppt_tone")
        audience = st.text_input("Audience", value="Students", key="ppt_audience")

        providers = active_providers()
        st.caption("Pictures from: " + ", ".join(providers) +
                   ("  (add PIXABAY_API_KEY in .env for better pictures)" if providers == ["wikimedia"] else ""))

        needs_pdf = source == "From my PDFs"
        if st.button("Generate presentation", type="primary", use_container_width=True, key="ppt_go",
                     disabled=not topic.strip() or (needs_pdf and not selected_ids)):
            try:
                context = ""
                if needs_pdf:
                    with st.spinner("Reading your PDFs..."):
                        docs = retrieve_context(
                            f"{topic} key concepts definitions processes examples important facts",
                            selected_ids, k_per_pdf=6)
                    if not docs:
                        st.warning("No relevant content found in the selected PDFs for this topic.")
                        st.stop()
                    limit = int(os.getenv("PPT_MAX_CONTEXT_CHARS", "9000"))
                    context = "\n\n".join(d.page_content for d in docs)[:limit]

                final = {}
                with st.status("Working...", expanded=True) as status:
                    inputs = {"topic": topic.strip(), "n_slides": n_slides, "audience": audience,
                              "tone": tone, "language": language, "context": context}
                    for update in _get_graph().stream(inputs, stream_mode="updates"):
                        for node, data in update.items():
                            final.update(data)
                            status.update(label=PPT_LABELS.get(node, node))
                            st.write("✓ " + PPT_LABELS.get(node, node))
                    status.update(label="Presentation ready!", state="complete")

                _db_add(get_db, topic.strip(), len(final["deck"].slides), final["pptx_path"], final["script_path"])
                st.session_state["ppt_result"] = final
            except Exception as e:  # show the reason instead of a blank page
                st.error(f"Presentation error: {e}")

        res = st.session_state.get("ppt_result")
        if res and os.path.exists(res.get("pptx_path", "")):
            st.divider()
            _show_result(res, "ppt_new")

    # ---------------- saved ----------------
    with tab_saved:
        rows = _db_list(get_db)
        if not rows:
            st.info("You haven't created any presentations yet.")
        else:
            st.caption(f"{len(rows)} saved presentation(s)")
            for pres_id, p_topic, p_slides, pptx_path, script_path, created in rows:
                with st.container(border=True):
                    left, right = st.columns([5, 1])
                    left.markdown(f"**{p_topic}**")
                    left.caption(f"{p_slides} slides · {created[:16]}")
                    if right.button("Delete", key=f"ppt_del_{pres_id}"):
                        _db_delete(get_db, pres_id)
                        st.rerun()
                    d1, d2 = st.columns(2)
                    if pptx_path and os.path.exists(pptx_path):
                        with open(pptx_path, "rb") as f:
                            d1.download_button("Download .pptx", f.read(), file_name=os.path.basename(pptx_path),
                                               mime=PPTX_MIME, key=f"ppt_dl_{pres_id}", use_container_width=True)
                    else:
                        d1.caption("File no longer on disk.")
                    if script_path and os.path.exists(script_path):
                        with open(script_path, "rb") as f:
                            d2.download_button("Download script", f.read(), file_name=os.path.basename(script_path),
                                               key=f"ppt_sc_{pres_id}", use_container_width=True)
