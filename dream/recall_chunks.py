"""Structural recall fragments with separate evidence and search context."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePath

from recall_render import _block_header, neutralize_forged_headers
from recall_scrub import scrub_text
from recall_types import RecallCandidate, RecallDocument

CHUNK_VERSION = "1"
_MAX_TEXT = 900
_MAX_CONTEXT_PART = 120
_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)(?:[ \t]+#+)?[ \t]*$")
_UNDERLINE = re.compile(r"^ {0,3}(=+|-{2,})\s*$")
_LIST_ITEM = re.compile(r"^ {0,3}(?:[-+*]|\d+[.)])\s+")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|?\s*$")
_FRONTMATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.DOTALL)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[^\W\d_])|\n+")


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    revision: str
    position: int
    section: str
    text: str
    search_text: str


def _clean(text: str, home: Path) -> str:
    return neutralize_forged_headers(scrub_text(text, home)).strip()


def _split_long(text: str, limit: int) -> Iterator[str]:
    while len(text) > limit:
        cut = max((match.start() for match in _SENTENCE_BOUNDARY.finditer(text, 0, limit + 1)), default=0)
        if cut < limit // 2:
            cut = max(text.rfind(" ", 0, limit + 1), text.rfind("\t", 0, limit + 1), 0)
        cut = cut or limit
        yield text[:cut].rstrip()
        text = text[cut:].lstrip()
    if text:
        yield text


def _pack(records: Iterable[tuple[str, str]], *, separator: str = "\n\n",
          prefix: str = "") -> Iterator[tuple[str, str]]:
    parts: list[str] = []
    sections: dict[str, None] = {}
    limit = _MAX_TEXT - len(prefix)
    length = 0
    for section, record in records:
        for part in _split_long(record, limit):
            if parts and length + len(separator) + len(part) > limit:
                yield " / ".join(sections), prefix + separator.join(parts)
                parts, sections, length = [], {}, 0
            length += len(part) + (len(separator) if parts else 0)
            parts.append(part)
            if section:
                sections[section] = None
    if parts:
        yield " / ".join(sections), prefix + separator.join(parts)


def _markdown_blocks(text: str) -> Iterator[tuple[int, str]]:
    lines = text.splitlines()
    current: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        following = lines[index] if index < len(lines) else ""
        heading = _HEADING.match(line)
        fence = _FENCE.match(line)
        underline = _UNDERLINE.fullmatch(following) if line.strip() and not current else None
        table = "|" in line and _TABLE_RULE.fullmatch(following)
        if heading or fence or underline or table or not line.strip() or _LIST_ITEM.match(line):
            if current:
                yield 0, "\n".join(current).strip()
                current = []
        if heading:
            yield len(heading[1]), heading[2].strip()
        elif underline:
            yield (1 if underline[1][0] == "=" else 2), line.strip()
            index += 1
        elif fence:
            block = [line]
            marker = fence[1]
            while index < len(lines):
                closing = lines[index].strip()
                block.append(lines[index])
                index += 1
                if closing.startswith(marker) and not closing.strip(marker[0]):
                    break
            yield 0, "\n".join(block)
        elif table:
            block = [line, following]
            index += 1
            while index < len(lines) and "|" in lines[index] and not _HEADING.match(lines[index]):
                block.append(lines[index])
                index += 1
            yield -1, "\n".join(block)
        elif line.strip():
            current.append(line)
    if current:
        yield 0, "\n".join(current).strip()


def _markdown_chunks(text: str) -> Iterator[tuple[str, str]]:
    headings: dict[int, str] = {}
    pending: list[tuple[str, str]] = []
    for level, block in _markdown_blocks(text):
        if level == 0:
            pending.append((" / ".join(headings.values()), block))
            continue
        yield from _pack(pending)
        pending = []
        if level > 0:
            headings = {depth: name for depth, name in headings.items() if depth < level}
            headings[level] = block
        else:
            section = " / ".join(headings.values())
            rows = block.split("\n")
            header = "\n".join(rows[:2]) + "\n"
            if len(rows) > 2 and len(header) <= _MAX_TEXT // 2:
                yield from _pack(((section, row.strip()) for row in rows[2:]), separator="\n", prefix=header)
            else:
                pending.append((section, block))
    yield from _pack(pending)


def _distilled_chunks(notes: dict | list, home: Path) -> Iterator[tuple[str, str]]:
    if isinstance(notes, list):
        groups = [("", notes)]
    else:
        groups = [("summary", [notes.get("summary")])]
        groups.extend((key.replace("_", " "), values) for key, values in notes.items() if isinstance(values, list))
    records = (
        (section, value)
        for section, items in groups
        for item in items
        if isinstance(item, str) and (value := _clean(item, home))
    )
    yield from _pack(records, separator="\n")


def chunk_document(doc: RecallDocument) -> list[Chunk]:
    if doc.source_kind not in {"approved_memory", "distilled_summary"}:
        return []
    home = Path.home()
    project = _clean(doc.project_slug or "", home)
    title = ""
    if doc.source_kind == "distilled_summary":
        source = doc.text.strip()
        try:
            notes = json.loads(source) if source.startswith(("{", "[")) else None
        except (json.JSONDecodeError, RecursionError):
            if source.startswith(("{", '["')):
                return []
            notes = None
        if isinstance(notes, (dict, list)):
            parts = _distilled_chunks(notes, home)
        else:
            parts = _markdown_chunks(_clean(doc.text, home))
    else:
        source = _clean(doc.text, home)
        title = _clean(PurePath(doc.source_path).stem, home)
        frontmatter = _FRONTMATTER.match(source)
        if frontmatter:
            description = re.search(r"^description:[ \t]*(.+)$", frontmatter[1], re.MULTILINE)
            if description:
                title = " — ".join(part for part in (title, description[1].strip().strip("\"'")) if part)
            source = source[frontmatter.end():]
        parts = _markdown_chunks(source)

    chunks: list[Chunk] = []
    for position, (section, evidence) in enumerate(parts):
        evidence = neutralize_forged_headers(evidence)
        section = _clean(section, home)
        context = "\n".join(part[:_MAX_CONTEXT_PART] for part in (project, title, section) if part)
        search_text = f"{context}\n{evidence}" if context else evidence
        identity = json.dumps([CHUNK_VERSION, doc.id, position, section, evidence, search_text], ensure_ascii=False)
        chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        chunks.append(Chunk(chunk_id, doc.id, doc.content_sha256, position, section, evidence, search_text))
    return chunks


def render_chunks(candidates: Iterable[RecallCandidate], budget: int, *,
                  threshold: float | None = None) -> tuple[str, tuple[RecallCandidate, ...]]:
    if budget <= 0:
        return "", ()
    blocks: list[str] = []
    kept: list[RecallCandidate] = []
    for candidate in candidates:
        evidence = neutralize_forged_headers(candidate.scrubbed_excerpt.strip())
        if not evidence:
            continue
        block = _block_header(candidate.document) + evidence
        cost = len(block) + (2 if blocks else 0)
        if cost <= budget:
            blocks.append(block)
            kept.append(candidate)
            budget -= cost
    if threshold is not None and not any(c.score >= threshold for c in kept):
        return "", ()
    return "\n\n".join(blocks), tuple(kept)
