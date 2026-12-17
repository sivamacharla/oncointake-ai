"""Section-aware chunking with configurable size and overlap.

Sections start at an all-caps header line ending in ':' (e.g. "FINAL DIAGNOSIS:") or a markdown
header. A chunk never spans two sections, so every chunk has one section label for citations.
Long sections are split on line, then sentence, then character boundaries, carrying up to
`overlap` characters of trailing sentences into the next chunk.

Every span is kept, including repeated identical text (a footer on every page, a section copied
twice): dropping repeats here would erase the page numbers of the later copies and lose content.
Repeats are collapsed later, where results are shown (RetrievalService), with all pages listed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SECTION_RE = re.compile(r"^(?:#{1,3}\s+(?P<md>.+?)|(?P<caps>[A-Z][A-Z0-9 /&(),'-]{2,60}):)\s*$")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+")
DEFAULT_SECTION = "GENERAL"


@dataclass
class Unit:
    text: str
    page: int | None


@dataclass
class Section:
    name: str
    units: list[Unit]


@dataclass
class ChunkSpan:
    section: str
    text: str
    page_start: int | None
    page_end: int | None


def split_sections(pages: list[tuple[int | None, str]]) -> list[Section]:
    sections: list[Section] = []
    current = Section(DEFAULT_SECTION, [])
    for page_no, text in pages:
        for raw in text.split("\n"):
            line = raw.strip()
            if not line:
                continue
            match = SECTION_RE.match(line)
            if match:
                if current.units:
                    sections.append(current)
                name = (match.group("md") or match.group("caps")).strip().upper()
                current = Section(name, [])
            else:
                current.units.append(Unit(line, page_no))
    if current.units:
        sections.append(current)
    return sections


def _split_long(unit: Unit, chunk_size: int) -> list[Unit]:
    if len(unit.text) <= chunk_size:
        return [unit]
    out: list[Unit] = []
    for sentence in SENTENCE_SPLIT.split(unit.text):
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > chunk_size:  # no sentence boundary small enough: hard split on a space
            cut = sentence.rfind(" ", 0, chunk_size)
            cut = cut if cut > chunk_size // 2 else chunk_size
            out.append(Unit(sentence[:cut].strip(), unit.page))
            sentence = sentence[cut:].strip()
        if sentence:
            out.append(Unit(sentence, unit.page))
    return out


def chunk_section(section: Section, chunk_size: int, overlap: int) -> list[ChunkSpan]:
    units = [piece for unit in section.units for piece in _split_long(unit, chunk_size)]
    groups: list[list[Unit]] = []
    current: list[Unit] = []
    length = 0
    for unit in units:
        added = len(unit.text) + (1 if current else 0)
        if current and length + added > chunk_size:
            groups.append(current)
            tail: list[Unit] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev.text) + 1 > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev.text) + 1
            current = tail if tail_len + len(unit.text) + 1 <= chunk_size else []
            length = sum(len(u.text) for u in current) + max(len(current) - 1, 0)
            added = len(unit.text) + (1 if current else 0)
        current.append(unit)
        length += added
    if current:
        groups.append(current)

    spans = []
    for group in groups:
        pages = [u.page for u in group if u.page is not None]
        spans.append(
            ChunkSpan(
                section=section.name,
                text="\n".join(u.text for u in group),
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
            )
        )
    return spans


def chunk_pages(pages: list[tuple[int | None, str]], chunk_size: int, overlap: int) -> list[ChunkSpan]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be in [0, chunk_size)")
    return [span for section in split_sections(pages) for span in chunk_section(section, chunk_size, overlap)]
