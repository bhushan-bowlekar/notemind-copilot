"""Measure how often search finds the right notebook.

Reads ``references/retrieval_eval.csv`` (columns ``question`` and
``expected_notebooks``, ids separated by ``;``), runs every question through
:func:`src.models.search.search` and reports:

* hit@1 - the first result is from an expected notebook
* hit@5 - an expected notebook is in the top 5
* MRR@10 - mean of 1 / rank of the first correct result (0 if not in top 10)

Questions that miss the top 5 are listed so they can be checked.

Usage (from the project root)::

    python -m src.models.evaluate_retrieval
"""

import argparse
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
EVAL_FILE = PROJECT_DIR / "references" / "retrieval_eval.csv"


def read_eval(path=EVAL_FILE):
    """Read the evaluation questions.

    Args:
        path: CSV with ``question`` and ``expected_notebooks`` columns.

    Returns:
        list: ``(question, set_of_expected_ids)`` tuples.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [(r["question"],
                 {x.strip() for x in r["expected_notebooks"].split(";")
                  if x.strip()})
                for r in csv.DictReader(fh)]


def first_hit_rank(result_ids, expected):
    """Return the 1-based rank of the first expected notebook.

    Args:
        result_ids: Notebook ids of the results, best first.
        expected: Set of acceptable notebook ids.

    Returns:
        int: Rank, or 0 when no expected notebook is present.
    """
    for rank, nid in enumerate(result_ids, 1):
        if nid in expected:
            return rank
    return 0


def score(ranks):
    """Compute hit@1, hit@5 and MRR from first-hit ranks.

    Args:
        ranks: List of ranks (0 = not found in the top 10).

    Returns:
        dict: ``hit@1``, ``hit@5`` and ``mrr@10`` between 0 and 1.
    """
    n = len(ranks) or 1
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@5": sum(1 <= r <= 5 for r in ranks) / n,
        "mrr@10": sum(1 / r for r in ranks if r) / n,
    }


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    from src.models.search import search

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval", default=str(EVAL_FILE))
    args = parser.parse_args(argv)

    ranks, misses = [], []
    for question, expected in read_eval(args.eval):
        hits = search(question, k=10)
        rank = first_hit_rank([h["notebook_id"] for h in hits], expected)
        ranks.append(rank)
        if not 1 <= rank <= 5:
            top = ", ".join(h["notebook_id"] for h in hits[:5])
            misses.append(f"  rank {rank or '>10'}: {question}\n"
                          f"     expected {sorted(expected)}, got {top}")

    result = score(ranks)
    print(f"Questions: {len(ranks)}")
    for name, value in result.items():
        print(f"  {name:7} {value:.2f}")
    if misses:
        print(f"\nNot in top 5 ({len(misses)}):")
        print("\n".join(misses))


if __name__ == "__main__":
    main()
