from __future__ import annotations

from dataclasses import dataclass
import re

from .converter.prose_fidelity import continues, cross_page_sentence
from .equation_images import printed_equation
from .table_index import table_chunks_from_markdown


CHUNK_SCHEMA_VERSION = 15


@dataclass
class Block:
    kind: str  # "heading" | "text"
    text: str
    heading_path: str
    page: int | None = None
    conversion_fallback_kind: str = ""
    equation_number: int = 0
    asset_name: str = ""
    end_page: int | None = None
    printed_tag: str | None = None


def _parse_blocks(md: str, chunk_size: int = 1400) -> list[Block]:
    blocks: list[Block] = []
    heading_stack: list[tuple[int, str]] = []
    cur_page: int | None = None

    # Page marker inserted by our converter:
    # <!-- kb_page: 12 -->
    re_page = re.compile(r"^<!--\s*kb_page\s*:\s*(\d+)\s*-->$", flags=re.IGNORECASE)
    re_conversion_retry = re.compile(
        r"^<!--\s*kb:conversion_retry\s+(.+?)\s*-->$",
        flags=re.IGNORECASE,
    )
    re_marker_attr = re.compile(r"([A-Za-z_][\w-]*)=(?:\"([^\"]*)\"|'([^']*)'|([^\s]+))")

    def current_heading_path() -> str:
        return " / ".join([t for _, t in heading_stack])

    lines = md.splitlines()
    buf: list[str] = []

    join_next = False
    in_fence = ""

    def flush_buf() -> None:
        nonlocal buf, join_next
        s = "\n".join(buf).strip("\n")
        if join_next and s.strip():
            prev = blocks[-1]
            prefix, joined, suffix = cross_page_sentence(prev.text, s)
            if chunk_size <= 0 or len(joined) <= chunk_size:
                if prefix:
                    prev.text = prefix
                else:
                    blocks.pop()
                blocks.append(Block(kind="text", text=joined, heading_path=prev.heading_path,
                                    page=prev.page, end_page=cur_page))
                s = suffix
        join_next = False
        if s.strip():
            blocks.append(Block(kind="text", text=s, heading_path=current_heading_path(), page=cur_page))
        buf = []

    for index, line in enumerate(lines):
        stripped = line.strip()
        if in_fence:
            if stripped.startswith(in_fence) or (in_fence in {"$$", r"\]"} and stripped.endswith(in_fence)):
                in_fence = ""
        elif stripped.startswith(("\x60\x60\x60", "~~~")):
            in_fence = stripped[:3]
        elif stripped.startswith(("$$", r"\[")) and not stripped[2:].endswith(("$$", r"\]")):
            in_fence = "$$" if stripped.startswith("$$") else r"\]"
        m_page = re_page.match(stripped)
        if m_page:
            # Update current page and drop the marker from text (avoid polluting retrieval).
            possible_join = (
                not in_fence and cur_page and int(m_page[1]) == cur_page + 1 and buf
                and index + 1 < len(lines) and continues(buf[-1], lines[index + 1])
                and not re.search(r"references|bibliography|参考文献", current_heading_path(), re.I)
            )
            flush_buf()
            join_next = bool(possible_join and blocks and blocks[-1].page == cur_page and not blocks[-1].end_page)
            try:
                cur_page = int(m_page.group(1))
            except Exception:
                cur_page = cur_page
            continue

        if not in_fence and (printed := printed_equation(stripped, cur_page)):
            flush_buf()
            blocks.append(Block(
                kind="text", text=printed.locator(), heading_path=current_heading_path(), page=cur_page,
                conversion_fallback_kind="equation_image", equation_number=printed.number, asset_name=printed.asset,
                printed_tag=printed.tag,
            ))
            continue

        m_retry = re_conversion_retry.match(stripped)
        if m_retry:
            # Internal diagnostics must never leak into retrieval text. Equation
            # image fallbacks get a small, factual locator so queries such as
            # "Equation (3)" can still reach the source without inventing TeX.
            attrs = {
                match.group(1).lower(): next((value for value in match.groups()[1:] if value is not None), "")
                for match in re_marker_attr.finditer(m_retry.group(1))
            }
            try:
                marker_page = int(attrs.get("page") or 0)
            except Exception:
                marker_page = 0
            if marker_page > 0:
                cur_page = marker_page
            if str(attrs.get("kind") or "").lower() == "equation":
                flush_buf()
                try:
                    equation_number = int(attrs.get("number") or 0)
                except Exception:
                    equation_number = 0
                label = f"Equation ({equation_number})" if equation_number > 0 else "An equation"
                page_label = f" on page {marker_page}" if marker_page > 0 else ""
                blocks.append(Block(
                    kind="text",
                    text=f"{label} is preserved as a source image{page_label}; use the source image for exact notation.",
                    heading_path=current_heading_path(),
                    page=cur_page,
                    conversion_fallback_kind="equation_image",
                    equation_number=equation_number,
                    asset_name=str(attrs.get("asset") or ""),
                ))
            continue

        # A printed delimiter can decode as '#', even in a multi-line
        # display. It must never become a section inherited by later pages.
        if not in_fence and re.match(r"^#{1,6}[ \t]+\S", stripped):
            # Flush previous text block
            flush_buf()

            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()

            # Maintain stack
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))

            blocks.append(Block(kind="heading", text=stripped, heading_path=current_heading_path(), page=cur_page))
            continue

        # Keep paragraph structure; blank lines separate paragraphs.
        if stripped == "":
            flush_buf()
        else:
            buf.append(line)

    flush_buf()
    _bind_interrupted_figures(blocks)
    return blocks


def _bind_interrupted_figures(blocks: list[Block]) -> None:
    """Keep an isolated figure with its printed label across an equation image.

    The equation must have its own navigation chunk. Move only the asset
    marker in the index, preserving prose, page boundaries and Markdown.
    """
    for i, eq in enumerate(blocks):
        if not eq.printed_tag or i == 0 or i + 2 >= len(blocks):
            continue
        image, paragraph, caption = blocks[i - 1], blocks[i + 1], blocks[i + 2]
        if any(b.page != eq.page or b.end_page or b.kind != "text" or b.conversion_fallback_kind
               for b in (image, paragraph, caption)):
            continue
        asset = re.fullmatch(r"!\[Figure ([1-9]\d{0,3}[a-z]?)\]\(\./assets/page_([1-9]\d*)_fig_[1-9]\d*\.png\)", image.text)
        if (not asset or asset[2] != str(eq.page) or not caption.text.startswith(f"**Figure {asset[1]}.** ")
                or not re.fullmatch(r"[A-Z][^\n|]{10,600}[.!?]", paragraph.text) or "![" in paragraph.text
                or re.match(r"(?:Fig(?:ure)?\.?|Table)\s+\d", paragraph.text)):
            continue
        blocks[i - 1:i + 2] = [eq, paragraph, image]


def _semantic_overlap_tail(text: str, overlap: int) -> str:
    src = str(text or "")
    max_len = int(overlap or 0)
    if max_len <= 0 or len(src) <= max_len:
        return src

    start = max(0, len(src) - max_len)
    window = src[start:]
    min_tail = min(80, max(24, max_len // 3))

    boundary_re = re.compile(r"(?:\n\s*\n+|(?<=[。！？.!?])\s+)")
    best = ""
    for match in boundary_re.finditer(window):
        candidate = window[match.end() :].strip()
        if len(candidate) >= min_tail:
            best = candidate
            break
    if best:
        return best

    # If the raw character window starts inside a token, drop the partial token.
    prev = src[start - 1] if start > 0 else ""
    if prev and window and re.match(r"[A-Za-z0-9]", prev) and re.match(r"[A-Za-z0-9]", window[0]):
        trimmed = re.sub(r"^\S+\s*", "", window, count=1).strip()
        if len(trimmed) >= min_tail:
            return trimmed

    return window.strip()


def _merge_blocks_into_chunks(
    blocks: list[Block],
    source_path: str,
    chunk_size: int,
    overlap: int,
) -> list[dict]:
    chunks: list[dict] = []
    cur: list[str] = []
    cur_len = 0
    cur_heading_path = ""
    cur_page_start: int | None = None
    cur_page_end: int | None = None
    cur_fallback_kinds: set[str] = set()
    cur_equation_numbers: set[int] = set()
    cur_equation_assets: set[str] = set()

    def flush(force: bool = False) -> None:
        nonlocal cur, cur_len, cur_heading_path, cur_page_start, cur_page_end
        nonlocal cur_fallback_kinds, cur_equation_numbers, cur_equation_assets
        if not cur:
            return
        text = "\n".join(cur).strip()
        if not text:
            cur = []
            cur_len = 0
            cur_page_start = None
            cur_page_end = None
            return

        meta = {
            "source_path": source_path,
            "heading_path": cur_heading_path,
            "char_len": len(text),
        }
        if cur_page_start is not None:
            meta["page_start"] = int(cur_page_start)
        if cur_page_end is not None:
            meta["page_end"] = int(cur_page_end)
        if cur_fallback_kinds:
            meta["conversion_fallback_kinds"] = sorted(cur_fallback_kinds)
        if cur_equation_numbers:
            meta["equation_numbers"] = sorted(cur_equation_numbers)
        if cur_equation_assets:
            meta["equation_assets"] = sorted(cur_equation_assets)

        chunks.append(
            {
                "text": text,
                "meta": meta,
            }
        )

        if force or overlap <= 0:
            cur = []
            cur_len = 0
            cur_page_start = None
            cur_page_end = None
            cur_fallback_kinds = set()
            cur_equation_numbers = set()
            cur_equation_assets = set()
            return

        # Keep tail as overlap, but avoid starting the next chunk in the
        # middle of a word/sentence. Mid-token overlaps make evidence cards look
        # fragmentary even when the original markdown is fine.
        tail = _semantic_overlap_tail(text, overlap)
        cur = [tail]
        cur_len = len(tail)
        cur_fallback_kinds = set()
        cur_equation_numbers = set()
        cur_equation_assets = set()
        # Overlap keeps the same approximate page range.

    for b in blocks:
        if b.kind == "heading":
            # Start a new chunk at headings to help retrieval & navigation.
            flush(force=True)
            cur_heading_path = b.heading_path
            cur = [b.text]
            cur_len = len(b.text)
            cur_page_start = b.page
            cur_page_end = b.page
            continue

        if b.printed_tag is not None:
            # This generated locator is not a sentence from the paper. Keep
            # the page, printed tag and filename together, outside overlap.
            flush(force=True)
            cur_heading_path = b.heading_path
            cur_page_start = cur_page_end = b.page
            cur = [b.text]
            cur_fallback_kinds.add("equation_image")
            cur_equation_assets.add(b.asset_name)
            if b.equation_number:
                cur_equation_numbers.add(b.equation_number)
            flush(force=True)
            chunks[-1]["meta"].update(printed_equation_tag=b.printed_tag, cite_policy="locate_only")
            continue

        if b.end_page:
            flush(force=True)
            cur_heading_path = b.heading_path
            cur_page_start, cur_page_end = b.page, b.end_page
            cur = [b.text]
            cur_len = len(b.text)
            flush(force=True)
            continue

        # Page markers are exact reader-locate boundaries. Do not carry text or
        # semantic overlap across them, otherwise a claim on page 18 can inherit
        # a broad page range from unrelated material on pages 13–17.
        next_page_heading_prefix = ""
        if (
            cur
            and b.page is not None
            and cur_page_end is not None
            and int(b.page) != int(cur_page_end)
        ):
            # A PDF page can end immediately after a section heading. Keep the
            # exact page boundary, but repeat that otherwise orphaned heading
            # as a search prefix for the first body chunk on the next page.
            if len(cur) == 1 and re.match(r"^#{1,6}\s+\S", str(cur[0]).strip()):
                next_page_heading_prefix = str(cur[0]).strip()
            flush(force=True)

        if not cur:
            cur_heading_path = b.heading_path
            cur_page_start = b.page
            cur_page_end = b.page
            if next_page_heading_prefix:
                cur = [next_page_heading_prefix]
                cur_len = len(next_page_heading_prefix)

        if cur_len + len(b.text) + 1 > chunk_size and cur_len > 200:
            flush(force=False)

        cur.append(b.text)
        cur_len += len(b.text) + 1
        if b.conversion_fallback_kind:
            cur_fallback_kinds.add(b.conversion_fallback_kind)
        if b.equation_number > 0:
            cur_equation_numbers.add(b.equation_number)
        if b.asset_name:
            cur_equation_assets.add(b.asset_name)
        if b.page is not None:
            if cur_page_start is None:
                cur_page_start = b.page
                cur_page_end = b.page
            else:
                cur_page_start = min(cur_page_start, b.page)
                cur_page_end = max(cur_page_end or b.page, b.page)

    flush(force=True)
    return chunks


_MD_TABLE_SEP_LINE_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def _split_oversized_table_blocks(blocks: list[Block], chunk_size: int) -> list[Block]:
    """Split oversized raw Markdown tables by row batches while repeating the 2-line column header."""
    if chunk_size <= 0:
        return blocks
    out: list[Block] = []
    for blk in blocks:
        if blk.kind != "text" or len(blk.text) <= chunk_size or "|" not in blk.text:
            out.append(blk)
            continue
        lines = [ln for ln in blk.text.splitlines() if ln.strip()]
        if len(lines) < 4 or not lines[0].lstrip().startswith("|") or not _MD_TABLE_SEP_LINE_RE.match(lines[1]):
            out.append(blk)
            continue
        header_prefix = f"{lines[0]}\n{lines[1]}"
        budget = max(240, chunk_size - len(header_prefix) - 2)
        cur_rows: list[str] = []
        cur_chars = 0
        for row_ln in lines[2:]:
            if cur_rows and cur_chars + len(row_ln) + 1 > budget:
                out.append(
                    Block(
                        kind="text",
                        text=f"{header_prefix}\n" + "\n".join(cur_rows),
                        heading_path=blk.heading_path,
                        page=blk.page,
                        conversion_fallback_kind=blk.conversion_fallback_kind,
                        equation_number=blk.equation_number,
                        asset_name=blk.asset_name,
                    )
                )
                cur_rows = []
                cur_chars = 0
            cur_rows.append(row_ln)
            cur_chars += len(row_ln) + 1
        if cur_rows:
            out.append(
                Block(
                    kind="text",
                    text=f"{header_prefix}\n" + "\n".join(cur_rows),
                    heading_path=blk.heading_path,
                    page=blk.page,
                    conversion_fallback_kind=blk.conversion_fallback_kind,
                    equation_number=blk.equation_number,
                    asset_name=blk.asset_name,
                )
            )
    return out


def chunk_markdown(
    md: str,
    source_path: str,
    chunk_size: int = 1400,
    overlap: int = 200,
) -> list[dict]:
    blocks = _split_oversized_table_blocks(_parse_blocks(md, chunk_size), chunk_size)
    chunks = _merge_blocks_into_chunks(
        blocks=blocks,
        source_path=source_path,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    for chunk in chunks:
        meta = dict(chunk.get("meta") or {})
        meta["chunk_schema_version"] = CHUNK_SCHEMA_VERSION
        chunk["meta"] = meta
    tables = table_chunks_from_markdown(md, source_path=source_path, schema_version=CHUNK_SCHEMA_VERSION)
    if tables:
        from .grouped_table_evidence import stamp_grouped_rows

        stamp_grouped_rows(md, tables, chunks)
        chunks.extend(tables)
    return chunks
