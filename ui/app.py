"""Streamlit chat page. Talks to the API only (never to Pinecone or the LLM)."""

import csv
import os
from datetime import UTC, datetime
from pathlib import Path

import requests
import streamlit as st

try:  # local runs: read API_URL and API_KEY from .env (Docker passes them directly)
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

API_URL = os.environ.get("API_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "")
HISTORY_TURNS = 4  # user + assistant pairs sent with each question
FEEDBACK_PATH = Path("results/feedback.csv")
TIMEOUT_S = 60
SLOW_MESSAGE = "The server is taking too long. Please try again."
DOWN_MESSAGE = "The server is not reachable right now. Please try later."


def ask_api(question: str, history: list[dict]) -> dict:
    """POST /chat and return the JSON answer. Raises requests errors on failure."""
    response = requests.post(
        f"{API_URL}/chat",
        json={"question": question, "history": history[-HISTORY_TURNS * 2 :]},
        headers={"X-API-Key": API_KEY},
        timeout=TIMEOUT_S,
    )
    if response.status_code in (400, 422, 429):
        detail = response.json().get("detail", "Please rephrase your question.")
        if response.status_code == 429:
            detail = "Too many questions in a short time. Please wait a minute."
        return {"answer": str(detail), "sources": []}
    response.raise_for_status()
    return response.json()


def save_feedback(question: str, answer: str, thumbs_up: bool) -> None:
    """Append one row to results/feedback.csv (used for the survey results)."""
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", "question", "answer", "thumbs_up"])
        writer.writerow([datetime.now(UTC).isoformat(), question, answer, thumbs_up])


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for s in sources:
            label = f"Article {s['article']}" if s["article"][:1].isdigit() else s["article"]
            st.markdown(f"**{label}: {s['title']}** (page {s['page']})")
            st.caption(s["snippet"])


st.set_page_config(page_title="Constitution of Pakistan Q&A", page_icon="📜")
st.title("📜 Constitution of Pakistan 1973 Q&A")
st.caption("Answers come only from the Constitution text, with article citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "sources", "question"}

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))
            rating = st.feedback("thumbs", key=f"feedback_{i}")
            if rating is not None and not message.get("rated"):
                save_feedback(message["question"], message["content"], rating == 1)
                message["rated"] = True

if question := st.chat_input("Ask about the Constitution, e.g. What does Article 25 say?"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"), st.spinner("Searching the Constitution..."):
        try:
            result = ask_api(question, history)
        except requests.Timeout:
            result = {"answer": SLOW_MESSAGE, "sources": []}
        except requests.RequestException:
            result = {"answer": DOWN_MESSAGE, "sources": []}

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
            "question": question,
        }
    )
    st.rerun()  # redraw so the new answer shows with its Sources and feedback buttons
