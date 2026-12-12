"""Retrieval metrics (Precision@k, Recall@k, F1@k, MRR) and scope classifier metrics.

Run:  uv run python -m evaluation.metrics      (needs artifacts/ and the keys in .env)
Writes to results/:
  retrieval_metrics.csv       one row: the averages over all answerable questions
  retrieval_per_question.csv  one row per question (what was retrieved, hit or miss)
  scope_metrics.csv           accuracy, precision, recall, F1 of the scope classifier
  scope_confusion_matrix.png  confusion matrix picture for the report
"""

import csv
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger("evaluation.metrics")

TEST_SET = Path("data/test_set.csv")
HOLDOUT = Path("artifacts/scope_holdout.csv")
RESULTS = Path("results")
K = 5  # the pipeline sends the top 5 chunks to the LLM


# --------------------------------------------------------------------------- data


def load_test_set(path: Path = TEST_SET, answerable_only: bool = False) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if answerable_only:
        rows = [r for r in rows if r["answerable"] == "yes"]
    return rows


def gold_set(row: dict) -> set[str]:
    """'175A;177' -> {'175A', '177'}"""
    return {a.strip().upper() for a in row["gold_articles"].split(";") if a.strip()}


def articles_of(chunks: list[dict]) -> list[str]:
    """Article number of each retrieved chunk, in rank order."""
    return [str(c.get("article", "")).upper() for c in chunks]


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- retrieval metrics


def precision_at_k(retrieved: list[str], gold: set[str], k: int = K) -> float:
    """Share of the top-k chunks whose article is a gold article."""
    top = retrieved[:k]
    return sum(a in gold for a in top) / len(top) if top else 0.0


def recall_at_k(retrieved: list[str], gold: set[str], k: int = K) -> float:
    """Share of the gold articles found in the top k."""
    return len(set(retrieved[:k]) & gold) / len(gold) if gold else 0.0


def f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def reciprocal_rank(retrieved: list[str], gold: set[str]) -> float:
    """1 / position of the first correct chunk (1.0 if it is first, 0 if never found)."""
    for position, article in enumerate(retrieved, start=1):
        if article in gold:
            return 1 / position
    return 0.0


def score_retrieval(
    search: Callable[[str], list[str]], rows: list[dict], k: int = K
) -> tuple[list[dict], dict]:
    """Run `search` (question -> ranked article numbers) on every row.

    Returns (one result per question, averages over all questions).
    """
    per_question = []
    for row in rows:
        gold = gold_set(row)
        retrieved = search(row["question"])
        p, r = precision_at_k(retrieved, gold, k), recall_at_k(retrieved, gold, k)
        per_question.append(
            {
                "id": row["id"],
                "question": row["question"],
                "category": row["category"],
                "difficulty": row["difficulty"],
                "gold": ";".join(sorted(gold)),
                "retrieved": ";".join(retrieved[:k]),
                f"precision@{k}": round(p, 3),
                f"recall@{k}": round(r, 3),
                f"f1@{k}": round(f1(p, r), 3),
                "rr": round(reciprocal_rank(retrieved, gold), 3),
                "hit": int(r > 0),
            }
        )
    n = len(per_question) or 1
    summary = {
        "questions": len(per_question),
        f"precision@{k}": round(sum(q[f"precision@{k}"] for q in per_question) / n, 3),
        f"recall@{k}": round(sum(q[f"recall@{k}"] for q in per_question) / n, 3),
        f"f1@{k}": round(sum(q[f"f1@{k}"] for q in per_question) / n, 3),
        "mrr": round(sum(q["rr"] for q in per_question) / n, 3),
        f"hit_rate@{k}": round(sum(q["hit"] for q in per_question) / n, 3),
    }
    return per_question, summary


# --------------------------------------------------------------------------- scope classifier


def scope_metrics(classifier: Any, path: Path = HOLDOUT, threshold: float = 0.5) -> dict:
    """Accuracy, precision, recall, F1 and confusion matrix on the held-out questions."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    questions = [r["question"] for r in rows]
    truth = [int(r["label"]) for r in rows]
    predicted = [int(p[1] >= threshold) for p in classifier.predict_proba(questions)]
    return {
        "questions": len(rows),
        "accuracy": round(accuracy_score(truth, predicted), 3),
        "precision": round(precision_score(truth, predicted, zero_division=0), 3),
        "recall": round(recall_score(truth, predicted, zero_division=0), 3),
        "f1": round(f1_score(truth, predicted, zero_division=0), 3),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
    }


def plot_confusion_matrix(matrix: list[list[int]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")  # draw to a file, no window
    import matplotlib.pyplot as plt

    labels = ["out of scope (0)", "in scope (1)"]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, matrix[i][j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Scope classifier (held-out)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- run


def main() -> None:
    from chatbot.core import get_settings
    from chatbot.online.pipeline import Pipeline

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()
    pipeline = Pipeline.load(settings)

    rows = load_test_set(answerable_only=True)
    per_question, summary = score_retrieval(
        lambda q: articles_of(pipeline.retriever.search(q)), rows
    )
    save_csv(per_question, RESULTS / "retrieval_per_question.csv")
    save_csv([summary], RESULTS / "retrieval_metrics.csv")
    log.info("retrieval: %s", summary)

    scope = scope_metrics(pipeline.classifier, threshold=settings.scope.threshold)
    plot_confusion_matrix(scope["confusion_matrix"], RESULTS / "scope_confusion_matrix.png")
    scope["confusion_matrix"] = str(scope["confusion_matrix"])
    save_csv([scope], RESULTS / "scope_metrics.csv")
    log.info("scope classifier: %s", scope)


if __name__ == "__main__":
    main()
