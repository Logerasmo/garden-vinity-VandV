"""Read the supplied corpus and preserve physical PDF page boundaries."""

import base64
import csv
import hashlib
import io
import json
import re
import tempfile
import unicodedata
from pathlib import Path
from zipfile import ZipFile

from pypdf import PdfReader


ARTICLES = {"dev": re.compile(r"D\d{3}"), "test": re.compile(r"P\d{3}")}
REFERENCES = re.compile(r"(?im)^\s*(?:\d+\.?\s+)?(?:references|bibliography)\s*$")
SUPPLEMENT = re.compile(r"(?im)^\s*supplement(?:ary|al) (?:material|information|data)\s*$")
KEYWORDS = re.compile(
    r"\b(?:PCE|V\s*[_‐–-]?\s*oc|J\s*[_‐–-]?\s*sc|FF|EQE|MPP|T80|retained|"
    r"efficien\w*|fill factor|open.circuit|short.circuit|stabil\w*|hysteresis|"
    r"resistance|photovoltaic performance|table\s+[S\dIV]+)\b", re.I
)
METHODS = re.compile(
    r"\b(?:fabricat\w*|deposition|anneal\w*|substrate|structure|architecture|"
    r"bandgap|band gap|characteri[sz]ation|irradiance|AM\s*1\.5)\b", re.I
)
RESULT_UNIT = re.compile(r"\d\s*(?:%|mV\b|V\b|mA\b|A\s*(?:/|(?:cm|m)[−⁻-])|\b(?:hours?|days?|h)\b|Ω)", re.I)
RESULT_REFERENCE = re.compile(r"\b(?:table\s*[S\dIV]+|supplemen\w+|fig(?:ure)?\.?\s*S\d+)\b", re.I)


class CaseData:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.zip = ZipFile(self.path) if self.path.is_file() else None
        if not self.zip and not self.path.is_dir():
            raise ValueError(f"Материалы кейса не найдены: {self.path}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.zip:
            self.zip.close()

    def article_ids(self, split):
        if self.zip:
            names = (name[len(split) + 1:] for name in self.zip.namelist()
                     if name.startswith(split + "/"))
        else:
            names = (path.name for path in (self.path / split).glob("*.pdf"))
        ids = sorted({name[:-4] for name in names
                      if name.endswith(".pdf") and ARTICLES[split].fullmatch(name[:-4])})
        if not ids:
            raise ValueError(f"В материалах кейса отсутствуют PDF в {split}/")
        return ids

    def read(self, name):
        if self.zip:
            try:
                return self.zip.read(name)
            except KeyError as error:
                raise ValueError(f"В архиве отсутствует {name}") from error
        return (self.path / name).read_bytes()

    def pdf(self, split, article_id):
        return self.read(f"{split}/{article_id}.pdf")

    def csv(self, name):
        with io.StringIO(self.read(name).decode("utf-8-sig"), newline="") as stream:
            reader = csv.DictReader(stream)
            return reader.fieldnames, list(reader)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def pdf_hash(data):
    return hashlib.sha256(data).hexdigest()


def prepare_pdf(data, path):
    digest = pdf_hash(data)
    if path.is_file():
        cached = load_json(path)
        if cached.get("pdf_hash") == digest and cached.get("version") == 1:
            return cached

    pages = []
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page": number, "text": text})
    if not pages:
        raise ValueError("PDF не содержит страниц")
    value = {"version": 1, "pdf_hash": digest, "pages": pages}
    save_json(path, value)
    return value


def body_pages(pages):
    in_references = False
    body = []
    for page in pages:
        text = page["text"]
        if in_references and (supplement := SUPPLEMENT.search(text)):
            text = text[supplement.start():]
            in_references = False
        if in_references:
            continue
        if match := REFERENCES.search(text):
            text = text[:match.start()]
            in_references = True
            if not text.strip():
                continue
        body.append({"page": page["page"], "text": text})
    return body


def page_text(pages):
    return "\n\n".join(f"[PDF page {p['page']}]\n{p['text'].strip()}" for p in pages)


def result_chunks(pages, limit, *, evidence_only=False):
    candidates, focused = [], []
    for page in body_pages(pages):
        text = unicodedata.normalize("NFKC", page["text"])
        hits = list(KEYWORDS.finditer(text))
        sparse = len(text.strip()) < 120
        if not hits and not sparse:
            continue
        candidates.append(page)
        if evidence_only and (sparse or RESULT_REFERENCE.search(text) or any(
            RESULT_UNIT.search(text[max(0, hit.start() - 130):hit.end() + 130]) for hit in hits
        )):
            focused.append(page)

    chunk = []
    length = 0
    for page in focused or candidates:
        size = len(page["text"]) + 24
        if chunk and length + size > limit:
            yield chunk
            chunk, length = [], 0
        chunk.append(page)
        length += size
    if chunk:
        yield chunk


def inventory_pages(pages, limit):
    selected = []
    remaining = limit
    ranked = sorted(body_pages(pages), key=lambda p: (
        p["page"] > 2,
        -(len(METHODS.findall(p["text"])) + len(KEYWORDS.findall(p["text"]))),
        p["page"],
    ))
    for page in ranked:
        if remaining < 1000:
            break
        excerpt = page["text"].strip()[:remaining - 24]
        selected.append({"page": page["page"], "text": excerpt})
        remaining -= len(excerpt) + 24
    return sorted(selected, key=lambda p: p["page"])


def render_page(data, number):
    import pypdfium2

    with pypdfium2.PdfDocument(data) as document:
        page = document[number - 1]
        try:
            scale = min(2.0, 1550 / max(page.get_width(), page.get_height()))
            bitmap = page.render(scale=scale)
            try:
                with io.BytesIO() as output:
                    bitmap.to_pil().convert("RGB").save(output, format="JPEG", quality=88)
                    return base64.b64encode(output.getvalue()).decode("ascii")
            finally:
                bitmap.close()
        finally:
            page.close()
