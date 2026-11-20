"""Vietnamese Financial Document Chunker.

Implements semantic and structure-preserving chunking for Vietnamese financial markdown
documents, using MarkdownHeaderTextSplitter and RecursiveCharacterTextSplitter with
specialized protection for financial fee tables so rows are never split mid-row.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from loguru import logger


class VietnameseDocumentChunker:
    """Specialized chunker for Vietnamese financial and banking markdown documents.

    Ensures hierarchical section preservation and guarantees that markdown fee tables
    are never split mid-row, repeating table headers across chunks if a large table spans
    multiple splits.
    """

    DEFAULT_HEADERS_TO_SPLIT_ON: list[tuple[str, str]] = [
        ("#", "header_1"),
        ("##", "header_2"),
        ("###", "header_3"),
        ("####", "header_4"),
    ]

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        min_chunk_chars: int = 30,
        headers_to_split_on: Optional[list[tuple[str, str]]] = None,
    ) -> None:
        """Initialize chunker with target size, overlap, and markdown header schema.

        Args:
            chunk_size: Target maximum character length per chunk.
            chunk_overlap: Character overlap for regular narrative text.
            min_chunk_chars: Minimum character threshold to keep a standalone chunk.
            headers_to_split_on: List of (markdown_tag, metadata_key) tuples.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self.headers_to_split_on = headers_to_split_on or self.DEFAULT_HEADERS_TO_SPLIT_ON

        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )

        # Standard text splitter for non-table narrative paragraphs
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

        logger.info(
            f"Initialized VietnameseDocumentChunker (chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap})"
        )

    def _is_table_separator(self, line: str) -> bool:
        """Check if a line matches markdown table header-separator syntax (| :--- |)."""
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            return False
        cells = [c.strip() for c in stripped[1:-1].split("|")]
        return all(re.match(r"^:?-+:?$", cell) for cell in cells if cell)

    def _is_table_row(self, line: str) -> bool:
        """Check if a line qualifies as a markdown table row."""
        stripped = line.strip()
        return stripped.startswith("|") and stripped.endswith("|") and ("|" in stripped[1:-1] or len(stripped) > 2)

    def _extract_table_blocks(self, text: str) -> list[tuple[bool, str]]:
        """Segment raw text into a sequence of (is_table, content_block) tuples."""
        lines = text.split("\n")
        blocks: list[tuple[bool, str]] = []
        current_block: list[str] = []
        in_table = False

        for i, line in enumerate(lines):
            is_row = self._is_table_row(line)
            is_sep = self._is_table_separator(line)

            if is_row or is_sep:
                if not in_table:
                    next_is_sep = (i + 1 < len(lines)) and self._is_table_separator(lines[i + 1])
                    if is_sep or next_is_sep:
                        if current_block:
                            blocks.append((False, "\n".join(current_block)))
                            current_block = []
                        in_table = True
                        current_block.append(line)
                    else:
                        current_block.append(line)
                else:
                    current_block.append(line)
            else:
                if in_table:
                    if current_block:
                        blocks.append((True, "\n".join(current_block)))
                        current_block = []
                    in_table = False
                current_block.append(line)

        if current_block:
            blocks.append((in_table, "\n".join(current_block)))

        return [(is_tbl, b.strip()) for is_tbl, b in blocks if b.strip()]

    def _chunk_table(self, table_text: str, prefix: str = "") -> list[str]:
        """Split a markdown table row-by-row so rows are NEVER split mid-row.

        If a table exceeds `chunk_size`, the column headers are repeated in each chunk.
        An optional leading prefix (like a section header) is embedded in the first chunk.
        """
        table_lines = [l.strip() for l in table_text.strip().split("\n") if l.strip()]
        if len(table_lines) <= 2:
            combined = f"{prefix}\n\n{table_text}".strip() if prefix else table_text
            return [combined]

        header_row = table_lines[0]
        delimiter_row = table_lines[1]
        header_prefix = f"{header_row}\n{delimiter_row}\n"
        data_rows = table_lines[2:]

        # If the entire table (plus prefix) fits, keep together
        full_text = f"{prefix}\n\n{table_text}".strip() if prefix else table_text
        if len(full_text) <= self.chunk_size:
            return [full_text]

        chunks: list[str] = []
        current_rows: list[str] = []
        first_chunk_prefix = f"{prefix}\n\n{header_prefix}".strip() + "\n" if prefix else header_prefix
        current_prefix = first_chunk_prefix
        current_len = len(current_prefix)

        for row in data_rows:
            row_len = len(row) + 1
            if current_len + row_len > self.chunk_size and current_rows:
                chunk_str = current_prefix + "\n".join(current_rows)
                chunks.append(chunk_str)
                current_prefix = header_prefix
                current_rows = [row]
                current_len = len(current_prefix) + row_len
            else:
                current_rows.append(row)
                current_len += row_len

        if current_rows:
            chunks.append(current_prefix + "\n".join(current_rows))

        return chunks

    def _format_section_title(self, metadata: dict[str, Any]) -> str:
        """Compose human-readable section breadcrumb from markdown headers."""
        headers = []
        for key in ["header_1", "header_2", "header_3", "header_4"]:
            if key in metadata and metadata[key]:
                val = str(metadata[key]).strip()
                val = re.sub(r"^#+\s*", "", val)
                headers.append(val)
        return " > ".join(headers) if headers else "Tài liệu chung"

    def split_text(
        self,
        text: str,
        source_file: str = "document.md",
    ) -> list[dict[str, Any]]:
        """Chunk a markdown text string while preserving markdown table integrity.

        Args:
            text: Raw markdown content.
            source_file: Filename used for logging and metadata reference.

        Returns:
            list[dict[str, Any]]: List of chunks with text and rich metadata.
        """
        if not text or not text.strip():
            logger.warning(f"Empty text provided for chunking from '{source_file}'.")
            return []

        try:
            header_splits = self.header_splitter.split_text(text)
        except Exception as exc:
            logger.error(f"Error during markdown header splitting on '{source_file}': {exc}")
            header_splits = []

        if not header_splits:
            from langchain_core.documents import Document
            header_splits = [Document(page_content=text, metadata={})]

        file_stem = Path(source_file).stem
        final_chunks: list[dict[str, Any]] = []
        chunk_counter = 0

        for doc in header_splits:
            section_title = self._format_section_title(doc.metadata)
            raw_section_text = doc.page_content

            blocks = self._extract_table_blocks(raw_section_text)

            i = 0
            while i < len(blocks):
                is_tbl, content = blocks[i]

                # Check if this non-table block is a short heading (< 200 chars) preceding a table
                if (
                    not is_tbl
                    and len(content) < 200
                    and i + 1 < len(blocks)
                    and blocks[i + 1][0]  # next is a table
                ):
                    tbl_content = blocks[i + 1][1]
                    table_chunks = self._chunk_table(table_text=tbl_content, prefix=content)
                    for tbl_chunk in table_chunks:
                        chunk_counter += 1
                        metadata: dict[str, Any] = {
                            "doc_id": f"{file_stem}_{chunk_counter:04d}",
                            "source_file": source_file,
                            "section_title": section_title,
                            "chunk_index": chunk_counter - 1,
                            "char_count": len(tbl_chunk),
                            "word_count": len(tbl_chunk.split()),
                            "has_table": True,
                            **doc.metadata,
                        }
                        final_chunks.append({
                            "content": tbl_chunk,
                            "metadata": metadata,
                        })
                    i += 2
                    continue

                if is_tbl:
                    table_chunks = self._chunk_table(table_text=content)
                    for tbl_chunk in table_chunks:
                        chunk_counter += 1
                        metadata = {
                            "doc_id": f"{file_stem}_{chunk_counter:04d}",
                            "source_file": source_file,
                            "section_title": section_title,
                            "chunk_index": chunk_counter - 1,
                            "char_count": len(tbl_chunk),
                            "word_count": len(tbl_chunk.split()),
                            "has_table": True,
                            **doc.metadata,
                        }
                        final_chunks.append({
                            "content": tbl_chunk,
                            "metadata": metadata,
                        })
                    i += 1
                else:
                    text_sub_chunks = self.text_splitter.split_text(content)
                    for text_chunk in text_sub_chunks:
                        cleaned = text_chunk.strip()
                        if len(cleaned) < self.min_chunk_chars or cleaned in ["---", "***", "___"]:
                            continue
                        chunk_counter += 1
                        metadata = {
                            "doc_id": f"{file_stem}_{chunk_counter:04d}",
                            "source_file": source_file,
                            "section_title": section_title,
                            "chunk_index": chunk_counter - 1,
                            "char_count": len(text_chunk),
                            "word_count": len(text_chunk.split()),
                            "has_table": False,
                            **doc.metadata,
                        }
                        final_chunks.append({
                            "content": text_chunk,
                            "metadata": metadata,
                        })
                    i += 1

        logger.info(
            f"Chunked '{source_file}' into {len(final_chunks)} chunks "
            f"(with table row preservation)."
        )
        return final_chunks

    def split_file(self, file_path: Path | str) -> list[dict[str, Any]]:
        """Read and chunk a markdown file from disk."""
        path = Path(file_path).resolve()
        if not path.is_file():
            logger.error(f"File not found: {path}")
            raise FileNotFoundError(f"Markdown file does not exist: {path}")

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            logger.warning(f"UTF-8 decode failed for {path.name}, attempting fallback: {exc}")
            content = path.read_text(encoding="latin-1")

        return self.split_text(text=content, source_file=path.name)

    def split_directory(
        self,
        directory_path: Path | str,
        pattern: str = "*.md",
    ) -> list[dict[str, Any]]:
        """Chunk all matching markdown documents within a directory."""
        dir_path = Path(directory_path).resolve()
        if not dir_path.is_dir():
            logger.error(f"Directory not found: {dir_path}")
            raise NotADirectoryError(f"Directory does not exist: {dir_path}")

        files = sorted(list(dir_path.glob(pattern)))
        logger.info(f"Discovered {len(files)} files matching '{pattern}' in {dir_path}")

        all_chunks: list[dict[str, Any]] = []
        for file in files:
            chunks = self.split_file(file)
            all_chunks.extend(chunks)

        logger.info(
            f"Total {len(all_chunks)} chunks generated from {len(files)} documents."
        )
        return all_chunks

    chunk_text = split_text
    chunk_file = split_file
    chunk_directory = split_directory
