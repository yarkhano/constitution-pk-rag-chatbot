"""OFFLINE: PDF -> clean text -> articles -> chunks (writes artifacts/chunks.jsonl).

Run with `make chunks` (same as `python -m chatbot.offline.prepare`).
"""

import json
import logging
import re
from pathlib import Path

import yaml
from langchain_core.documents import Document

log = logging.getLogger(__name__)

PDF_PATH = Path("data/constitution_1973.pdf")
OUT_PATH = Path("artifacts/chunks.jsonl")
CONFIG_PATH = Path("config.yaml")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
HEADER_TOKENS = 30  # room kept for "Article N. Title" at the top of each chunk

ARTICLE_RE = re.compile(r"^(?:\d{1,2}\s+)?(\d{1,4})([A-Z]{0,3})\.(?:\s|—|–)")
MARKER_RE = re.compile(r"\d+\[|[\[\]]")
FOOTNOTE_RE = re.compile(r'^\d{1,3}[ \t]+[A-Z"]')


# --------------------------------------------------------------------------- 1. load


def load_sections(pdf_path: Path = PDF_PATH) -> list[Document]:
    """Read the PDF into one Document per layout section."""
    from langchain_pymupdf_layout import PyMuPDFLayoutLoader  # offline-only package

    loader = PyMuPDFLayoutLoader(file_path=str(pdf_path), mode="json", layout_chunking="section")
    return loader.load()


# --------------------------------------------------------------------------- 2. clean


def clean_text(text: str) -> str:
    """Remove page breaks, footnotes, markdown and amendment markers from one section."""
    # page breaks and footnotes: skip from a footnote line to the running header
    cleaned_lines: list[str] = []
    skipping = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "CONSTITUTION OF PAKISTAN":
            skipping = False
            if cleaned_lines and cleaned_lines[-1].strip().isdigit():
                cleaned_lines.pop()
            continue
        if FOOTNOTE_RE.match(stripped):
            skipping = True
        if stripped.isdigit():
            continue
        if not skipping:
            cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)

    # markdown: first "### title" line and bold markers (tables are kept)
    text = re.sub(r"^###[^\n]*\n?", "", text, count=1, flags=re.MULTILINE)
    text = text.replace("**", "")

    # markers (order: stars, N-brackets, word-end numbers, brackets)
    text = re.sub(r"\d+\*(\s*\*)*", "", text)
    text = re.sub(r"(?<=[A-Za-z])\d+\[(?=[A-Za-z])", " ", text)
    text = re.sub(r"\d+\[", "", text)
    text = re.sub(r"(?<=[a-z]{2})\d{1,2}\b", "", text)
    text = text.replace("[", "").replace("]", "")

    # whitespace, keeping table rows and clause line breaks
    lines = []
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            line = re.sub(r" {2,}", " ", line)
            line = re.sub(r" +([.,;:?!])", r"\1", line)
        lines.append(line.strip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def clean_data(data: list[Document]) -> list[Document]:
    """Drop the front matter, clean every section and keep only useful metadata."""
    start = next((i for i, d in enumerate(data) if d.metadata.get("heading") == "Preamble"), 0)
    docs = data[start:]
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
        meta = doc.metadata
        doc.metadata = {
            "heading": meta.get("heading"),
            "page": meta["page"] + 1 if "page" in meta else None,  # 1-based
            "page_end": meta["page_end"] + 1 if "page_end" in meta else None,
            "source": meta.get("source"),
        }
    return docs


# --------------------------------------------------------------------------- 3. articles


def article_number(line: str, last: int) -> str | None:
    """Article number at the start of a line, or None.

    It must come right after the last article found (no big jumps). A footnote
    number is sometimes glued on ("154." is really "54."), so also try without
    the first digit.
    """
    match = ARTICLE_RE.match(line)
    if not match:
        return None
    digits, letters = match.group(1), match.group(2)
    for d in (digits, digits[1:]):
        if d and 0 <= int(d) - last <= 3:
            return d + letters
    return None


def strip_number(text: str) -> str:
    """'25. (1) All citizens' -> '(1) All citizens'."""
    return ARTICLE_RE.sub("", text, count=1).strip(" —–")


def number_value(number: str) -> int:
    """'25A' -> 25."""
    return int(re.match(r"\d+", number).group())  # type: ignore[union-attr]


def new_article(number: str, title: str, part: str, chapter: str, doc: Document, text: str) -> dict:
    return {
        "article": number,
        "title": title.rstrip("."),
        "part": part,
        "chapter": chapter,
        "page": doc.metadata["page"],
        "page_end": doc.metadata["page_end"],
        "text": text,
    }


def add_text(article: dict, text: str, doc: Document) -> None:
    article["text"] += "\n" + text
    article["page_end"] = doc.metadata["page_end"]


def group_into_articles(docs: list[Document]) -> list[dict]:
    """Join the loader's sections into complete, numbered articles."""
    articles: list[dict] = []
    part = ""
    chapter = ""
    waiting_for_part_name = False
    in_schedules = False
    last = 0  # number of the last article found
    pending_title = ""  # last empty heading: sometimes the next article's title

    for doc in docs:
        heading = MARKER_RE.sub("", doc.metadata["heading"]).strip(" ")
        text = doc.page_content.strip()

        # Preamble, Annex and Schedules are units of their own
        if heading == "Preamble":
            articles.append(new_article("Preamble", heading, "", "", doc, text))
            continue
        if "ANNEX" in heading or "SCHEDULE" in heading:
            in_schedules = True
            articles.append(new_article(heading, heading, "", "", doc, text))
            continue
        if in_schedules:  # numbered lines here are list items, not articles
            if text:
                add_text(articles[-1], text, doc)
            continue

        # labels: remember the part and chapter
        if heading.startswith("PART ") and not text:
            part = heading
            waiting_for_part_name = True
            continue
        if waiting_for_part_name and not text:
            part = f"{part}: {heading}"
            waiting_for_part_name = False
            continue
        if heading.startswith("CHAPTER"):
            chapter = heading
        elif not text:
            pending_title = heading
            continue

        # the heading itself is an article's first line ("109. The Governor may—")
        first_line = text.splitlines()[0] if text else ""
        num = article_number(heading, last)
        if num and not article_number(first_line, last):
            articles.append(
                new_article(num, pending_title, part, chapter, doc, strip_number(heading))
            )
            last = number_value(num)

        # line by line: an article can also start in the middle of a section
        for i, line in enumerate(text.splitlines()):
            num = article_number(line, last)
            current = articles[-1]["article"] if articles else None
            if num and num != current:
                if i == 0:  # top of the section: the heading is the title
                    title = strip_number(heading) if ARTICLE_RE.match(heading) else heading
                    body = strip_number(line)
                else:  # middle of the section: this line is "62. Title"
                    title, body = strip_number(line), ""
                articles.append(new_article(num, title, part, chapter, doc, body))
                last = number_value(num)
            elif num:  # same number again: body line after a title line
                add_text(articles[-1], strip_number(line), doc)
            elif articles:  # no number: continuation of the current article
                add_text(articles[-1], line, doc)
        pending_title = ""

    for article in articles:
        article["text"] = article["text"].strip()
    return articles


# --------------------------------------------------------------------------- 4. chunk


def make_header(article: dict) -> str:
    if article["article"][0].isdigit():  # a numbered article: "25", "19A"
        return f"Article {article['article']}. {article['title']}"
    return article["title"]  # Preamble, Annex, Schedules


def make_id(article: dict, i: int) -> str:
    if article["article"][0].isdigit():
        return f"art-{article['article']}-{i}"
    name = article["article"].lower().replace(" ", "-")  # "FIRST SCHEDULE" -> "first-schedule"
    return f"{name}-{i}"


def chunk_articles(
    articles: list[dict], max_tokens: int = 400, overlap: int = 50
) -> list[Document]:
    """Split each article on its own into chunks of at most max_tokens tokens."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=max_tokens - HEADER_TOKENS,
        chunk_overlap=overlap,
        separators=["\n", "; ", ". ", " "],
    )

    chunks = []
    for article in articles:
        header = make_header(article)
        text = article["text"] or article["title"]  # omitted articles have no text
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append(
                Document(
                    page_content=header + "\n" + piece,
                    metadata={
                        "chunk_id": make_id(article, i),
                        "article": article["article"],
                        "title": article["title"],
                        "part": article["part"],
                        "chapter": article["chapter"],
                        "page": article["page"],
                        "page_end": article["page_end"],
                    },
                )
            )
    return chunks


# --------------------------------------------------------------------------- 5. save and run


def save_chunks(chunks: list[Document], path: Path = OUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, **c.metadata}, ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["chunking"]

    docs = clean_data(load_sections(PDF_PATH))
    articles = group_into_articles(docs)
    chunks = chunk_articles(articles, settings["max_tokens"], settings["overlap_tokens"])
    save_chunks(chunks, OUT_PATH)
    log.info("%d articles -> %d chunks written to %s", len(articles), len(chunks), OUT_PATH)


if __name__ == "__main__":
    main()
