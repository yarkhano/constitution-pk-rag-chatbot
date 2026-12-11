"""Tests for prepare.py: cleaning, grouping into articles and chunking."""

import json

from langchain_core.documents import Document

from chatbot.offline.prepare import (
    article_number,
    chunk_articles,
    clean_data,
    clean_text,
    group_into_articles,
    make_id,
    save_chunks,
)


def section(heading: str, text: str = "", page: int = 1) -> Document:
    """A fake loader section, like the ones PyMuPDFLayoutLoader returns."""
    metadata = {"heading": heading, "page": page, "page_end": page}
    return Document(page_content=text, metadata=metadata)


def test_clean_removes_page_break() -> None:
    text = (
        "(a) first clause;\n"
        "2 Subs. by the Constitution (Eighteenth Amendment) Act, 2010.\n"
        "6\n"
        "CONSTITUTION OF PAKISTAN\n"
        "(b) second clause."
    )
    cleaned = clean_text(text)
    assert "Subs. by" not in cleaned
    assert "CONSTITUTION OF PAKISTAN" not in cleaned
    assert "6" not in cleaned.split()
    assert "(a) first clause;" in cleaned
    assert "(b) second clause." in cleaned


def test_clean_removes_markers() -> None:
    assert clean_text("2[Majlis-e-Shoora (Parliament)]") == "Majlis-e-Shoora (Parliament)"
    assert clean_text("The President 2* * * shall be elected") == "The President shall be elected"


def test_clean_data_drops_front_matter() -> None:
    docs = [
        Document(page_content="Table of contents", metadata={"heading": "CONTENTS", "page": 2}),
        Document(page_content="Whereas ...", metadata={"heading": "Preamble", "page": 11}),
    ]
    cleaned = clean_data(docs)
    assert len(cleaned) == 1
    assert cleaned[0].metadata["heading"] == "Preamble"
    assert cleaned[0].metadata["page"] == 12  # the loader counts from 0


def test_article_number_glued_footnote() -> None:
    assert article_number("154. (1) The President may summon", 53) == "54"
    assert article_number("25A. The State shall provide", 25) == "25A"
    assert article_number("(a) not an article", 25) is None


def test_group_joins_sections() -> None:
    docs = [
        section("PART I"),
        section("Introductory"),
        section("The Republic and its territories", "1. (1) Pakistan shall be a Federal Republic."),
        section("(2) The territories of Pakistan shall comprise—", "(a) the Provinces;", page=2),
    ]
    articles = group_into_articles(docs)
    assert len(articles) == 1
    article = articles[0]
    assert article["article"] == "1"
    assert article["title"] == "The Republic and its territories"
    assert article["part"] == "PART I: Introductory"
    assert "(a) the Provinces;" in article["text"]
    assert article["page_end"] == 2


def test_make_id() -> None:
    assert make_id({"article": "25"}, 0) == "art-25-0"
    assert make_id({"article": "FIRST SCHEDULE"}, 2) == "first-schedule-2"


def test_chunk_long_article_is_split() -> None:
    clause = "The State shall make provision for the welfare of the people of Pakistan."
    article = {
        "article": "99",
        "title": "A long article",
        "part": "",
        "chapter": "",
        "page": 1,
        "page_end": 3,
        "text": "\n".join(f"({k}) {clause}" for k in range(1, 61)),
    }
    chunks = chunk_articles([article], max_tokens=400, overlap=50)
    assert len(chunks) > 1
    assert all(c.page_content.startswith("Article 99. A long article") for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == [f"art-99-{i}" for i in range(len(chunks))]


def test_save_chunks(tmp_path) -> None:
    chunks = [
        Document(page_content="Article 1. Title\ntext", metadata={"chunk_id": "art-1-0"}),
        Document(page_content="Article 2. Title\ntext", metadata={"chunk_id": "art-2-0"}),
    ]
    out = tmp_path / "chunks.jsonl"
    save_chunks(chunks, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["chunk_id"] == "art-1-0"


def test_build_bm25_and_manifest(tmp_path) -> None:
    import joblib

    from chatbot.offline.build import build_bm25, load_chunks, load_config, write_manifest

    chunks_file = tmp_path / "chunks.jsonl"
    chunks_file.write_text(
        '{"chunk_id": "art-25-0", "text": "equality of citizens"}\n'
        '{"chunk_id": "art-25A-0", "text": "right to education"}\n'
        '{"chunk_id": "art-19A-0", "text": "right to information"}\n',
        encoding="utf-8",
    )
    chunks = load_chunks(chunks_file)
    assert len(chunks) == 3

    build_bm25(chunks, tmp_path / "bm25.pkl")
    saved = joblib.load(tmp_path / "bm25.pkl")
    assert saved["ids"] == ["art-25-0", "art-25A-0", "art-19A-0"]
    scores = saved["bm25"].get_scores(["education"])
    assert scores.argmax() == 1

    write_manifest(chunks, load_config(), tmp_path / "manifest.json")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_chunks"] == 3
    assert manifest["namespace"] == "c400-o50"
    assert len(manifest["pdf_sha256"]) == 64


def test_train_scope_classifier(tmp_path) -> None:
    import csv

    import joblib

    from chatbot.offline.build import train

    data = tmp_path / "scope.csv"
    with data.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "label"])
        for i in range(10):
            writer.writerow([f"What does Article {i} of the Constitution say?", 1])
            writer.writerow([f"What is the weather in city {i} today?", 0])

    train(data, tmp_path / "scope.joblib", tmp_path / "holdout.csv")
    classifier = joblib.load(tmp_path / "scope.joblib")
    assert classifier.predict(["What does Article 25 of the Constitution say?"])[0] == 1
    assert (tmp_path / "holdout.csv").read_text(encoding="utf-8").startswith("question,label")
