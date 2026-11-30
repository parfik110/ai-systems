"""Читання навчальних матеріалів: PDF, DOCX, PPTX, MD, TXT, HTML.

Текст розмічається маркерами «[стор. N]» / «[слайд N]», щоб модель могла вказати джерело.
Для PDF без текстового шару (скан) текст порожній — тоді модель отримує сам PDF і читає сторінки як зображення.
"""
from __future__ import annotations

import html
import re
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from . import config

SUPPORTED = {".pdf", ".docx", ".pptx", ".md", ".txt", ".html", ".htm"}


@dataclass
class Material:
    name: str
    path: Path
    kind: str
    text: str = ""                 # витягнутий текст з маркерами сторінок
    pdf_bytes: bytes | None = None # для сканованих PDF
    pages: int = 0
    truncated: bool = False

    @property
    def has_text(self) -> bool:
        return len(self.text.strip()) > 300


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        if tag in ("p", "br", "li", "tr", "h1", "h2", "h3", "h4", "div", "pre"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _xml_text(xml: str, para_tag: str, text_tag: str) -> list[str]:
    out = []
    for para in re.findall(rf"<{para_tag}[ >].*?</{para_tag}>", xml, flags=re.S):
        t = "".join(re.findall(rf"<{text_tag}(?: [^>]*)?>([^<]*)</{text_tag}>", para))
        if t.strip():
            out.append(html.unescape(t))
    return out


def read_docx(p: Path) -> str:
    with zipfile.ZipFile(p) as z:
        return "\n".join(_xml_text(z.read("word/document.xml").decode("utf-8"), "w:p", "w:t"))


def read_pptx(p: Path) -> tuple[str, int]:
    with zipfile.ZipFile(p) as z:
        slides = sorted((n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                        key=lambda n: int(re.findall(r"\d+", n)[0]))
        parts = []
        for i, n in enumerate(slides, 1):
            lines = _xml_text(z.read(n).decode("utf-8"), "a:p", "a:t")
            parts.append(f"[слайд {i}]\n" + "\n".join(lines))
    return "\n\n".join(parts), len(slides)


def parse_pages(spec: str | None, total: int) -> list[int] | None:
    """'5-12, 15' → [5..12, 15] (нумерація з 1)."""
    if not spec or not spec.strip():
        return None
    pages: set[int] = set()
    for part in spec.replace(" ", "").split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        elif part:
            pages.add(int(part))
    return sorted(p for p in pages if 1 <= p <= max(total, 1)) or None


def read_pdf(p: Path, pages_spec: str | None) -> tuple[str, bytes | None, int]:
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:                                   # без pypdf — віддаємо модельці весь PDF
        return "", p.read_bytes(), 0
    reader = PdfReader(str(p))
    total = len(reader.pages)
    sel = parse_pages(pages_spec, total) or list(range(1, total + 1))
    text = "\n\n".join(f"[стор. {i}]\n{(reader.pages[i - 1].extract_text() or '').strip()}" for i in sel)
    if len(re.sub(r"\[стор\. \d+\]|\s", "", text)) > 300:
        return text, None, total
    # скан: збираємо PDF лише з вибраних сторінок
    import io
    w = PdfWriter()
    for i in sel:
        w.add_page(reader.pages[i - 1])
    buf = io.BytesIO()
    w.write(buf)
    return "", buf.getvalue(), total


def _slice_markers(text: str, marker: str, pages_spec: str | None) -> str:
    """Вибір сторінок/слайдів для тексту з маркерами."""
    chunks = re.split(rf"(?=\[{marker} \d+\])", text)
    nums = [int(m) for c in chunks for m in re.findall(rf"^\[{marker} (\d+)\]", c)]
    sel = parse_pages(pages_spec, max(nums) if nums else 0)
    if not sel:
        return text
    return "".join(c for c in chunks if (m := re.match(rf"\[{marker} (\d+)\]", c)) and int(m.group(1)) in sel)


def load(path: str | Path, pages: str | None = None) -> Material:
    p = Path(path)
    if not p.is_absolute():
        p = config.MATERIALS_DIR / p
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Формат {ext} не підтримується ({', '.join(sorted(SUPPORTED))})")
    m = Material(name=p.stem, path=p, kind=ext.lstrip("."))
    if ext == ".pdf":
        m.text, m.pdf_bytes, m.pages = read_pdf(p, pages)
    elif ext == ".docx":
        m.text = read_docx(p)
    elif ext == ".pptx":
        txt, m.pages = read_pptx(p)
        m.text = _slice_markers(txt, "слайд", pages)
    elif ext in (".html", ".htm"):
        h = _HTMLText()
        h.feed(p.read_text(encoding="utf-8", errors="replace"))
        m.text = re.sub(r"\n\s*\n+", "\n\n", "".join(h.parts)).strip()
    else:
        m.text = p.read_text(encoding="utf-8-sig", errors="replace")
    if len(m.text) > config.MAX_CHARS:
        m.text, m.truncated = m.text[: config.MAX_CHARS], True
    return m


def list_materials() -> list[dict]:
    root = config.MATERIALS_DIR
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith(("~", ".")):
            out.append({"id": str(p.relative_to(root)).replace("\\", "/"), "name": p.stem,
                        "kind": p.suffix.lower().lstrip("."), "kb": round(p.stat().st_size / 1024)})
    return out
