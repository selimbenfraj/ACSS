"""Local, non-executing parsers for approved knowledge documents."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath
import io
import re
import os
import zipfile
import xml.etree.ElementTree as ET


MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_DOCX_EXPANDED_BYTES = 40 * 1024 * 1024
MAX_PDF_PAGES = 500
SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".pdf", ".docx"})


class DocumentParseError(ValueError):
    """A supported file could not be parsed safely."""


class DocumentTooLarge(DocumentParseError):
    """The upload or expanded document exceeded a configured bound."""


class ParserUnavailable(RuntimeError):
    """An optional local parser dependency is not installed."""


def max_document_bytes() -> int:
    """Return a bounded upload limit; malformed settings fail closed."""
    raw = os.getenv("ACSS_RAG_MAX_DOCUMENT_BYTES", str(MAX_DOCUMENT_BYTES)).strip()
    try:
        value = int(raw)
    except ValueError:
        raise DocumentParseError("The configured document size limit is invalid") from None
    if not 1 <= value <= MAX_DOCUMENT_BYTES:
        raise DocumentParseError("The configured document size limit is outside the supported range")
    return value


@dataclass(frozen=True)
class ExtractedSection:
    text: str
    page: int | None = None
    section: str | None = None


def safe_filename(filename: str) -> str:
    """Keep only a display basename; never use the client path on disk."""
    if not isinstance(filename, str) or not filename.strip() or len(filename) > 255:
        raise DocumentParseError("A valid document filename is required")
    if "\x00" in filename or "/" in filename or "\\" in filename:
        filename = PurePath(filename.replace("\\", "/")).name
    name = PurePath(filename).name
    if name in {"", ".", ".."} or len(name) > 255:
        raise DocumentParseError("The document filename is invalid")
    return name


def extract_document(filename: str, content: bytes) -> tuple[ExtractedSection, ...]:
    name = safe_filename(filename)
    extension = PurePath(name).suffix.casefold()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError("Only PDF, DOCX, TXT and Markdown files are supported")
    if not isinstance(content, bytes) or not content:
        raise DocumentParseError("The document is empty")
    if len(content) > max_document_bytes():
        raise DocumentTooLarge("The document exceeds the configured size limit")
    if extension in {".txt", ".md"}:
        if b"\x00" in content:
            raise DocumentParseError("The text document has an invalid binary signature")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise DocumentParseError("Text documents must be UTF-8 encoded") from None
        if extension == ".md":
            return _extract_markdown(text)
        return (ExtractedSection(text=text),)
    if extension == ".docx":
        return _extract_docx(content)
    return _extract_pdf(content)


def _extract_markdown(text: str) -> tuple[ExtractedSection, ...]:
    sections: list[ExtractedSection] = []
    heading: str | None = None
    buffer: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            if buffer:
                sections.append(ExtractedSection("\n".join(buffer).strip(), section=heading))
            heading = match.group(1).strip()
            buffer = [heading]
        else:
            buffer.append(line)
    if buffer:
        sections.append(ExtractedSection("\n".join(buffer).strip(), section=heading))
    return tuple(item for item in sections if item.text)


def _extract_docx(content: bytes) -> tuple[ExtractedSection, ...]:
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = archive.infolist()
            if sum(member.file_size for member in members) > MAX_DOCX_EXPANDED_BYTES:
                raise DocumentTooLarge("The DOCX document exceeds the expanded size limit")
            if any(member.flag_bits & 0x1 for member in members):
                raise DocumentParseError("Encrypted DOCX documents are not supported")
            if "[Content_Types].xml" not in archive.namelist() or "word/document.xml" not in archive.namelist():
                raise DocumentParseError("The DOCX container is invalid")
            root = ET.fromstring(archive.read("word/document.xml"))
    except (zipfile.BadZipFile, ET.ParseError, KeyError):
        raise DocumentParseError("The DOCX document could not be parsed") from None
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    sections: list[ExtractedSection] = []
    heading: str | None = None
    for paragraph in root.findall(".//w:body/w:p", namespace):
        value = "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace)).strip()
        if not value:
            continue
        style = paragraph.find("./w:pPr/w:pStyle", namespace)
        style_name = style.attrib.get(f"{{{namespace['w']}}}val", "") if style is not None else ""
        if style_name.casefold().startswith("heading"):
            heading = value
        sections.append(ExtractedSection(value, section=heading))
    if not sections:
        raise DocumentParseError("The DOCX document contains no extractable text")
    return tuple(sections)


def _extract_pdf(content: bytes) -> tuple[ExtractedSection, ...]:
    if not content.startswith(b"%PDF-"):
        raise DocumentParseError("The PDF signature is invalid")
    try:
        import pymupdf as fitz
    except ImportError:
        raise ParserUnavailable("PDF parsing requires the optional PyMuPDF package") from None
    try:
        with fitz.open(stream=content, filetype="pdf") as document:
            if document.page_count > MAX_PDF_PAGES:
                raise DocumentTooLarge("The PDF exceeds the configured page limit")
            pages = tuple(
                ExtractedSection(page.get_text("text"), page=index + 1)
                for index, page in enumerate(document)
            )
    except DocumentParseError:
        raise
    except Exception:
        raise DocumentParseError("The PDF document could not be parsed") from None
    if not any(section.text.strip() for section in pages):
        raise ParserUnavailable("The PDF has no extractable text; OCR is not configured")
    return pages
