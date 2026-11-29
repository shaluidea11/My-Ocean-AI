"""Write transparent per-iteration scorecards and final quality reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")


def write_reports(
    output_dir: str | Path,
    *,
    evaluation: dict[str, Any],
    history: list[dict[str, Any]],
    requirements: dict[str, Any],
    definition: dict[str, Any],
    evalgen_shortfall: str | None = None,
) -> tuple[Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    outcomes = evaluation.get("outcomes", [])
    failures = evaluation.get("failures", [])
    counts = {category: sum(item.get("category") == category for item in failures) for category in CATEGORIES}
    table = ["| Version | Score | Retrieval miss | Prompt defect | Hallucination | Wrong refusal |",
             "|---|---:|---:|---:|---:|---:|"]
    if history:
        initial_counts = history[0].get("category_failures_before", {})
        initial_score = history[0].get("score_before", evaluation.get("score", 0.0))
    else:
        initial_counts = counts
        initial_score = evaluation.get("score", 0.0)
    table.append(
        f"| v0 | {initial_score:.3f} | "
        + " | ".join(str(initial_counts.get(category, 0)) for category in CATEGORIES)
        + " |"
    )
    for item in history:
        category_counts = item.get("category_failures_after", {})
        table.append(
            f"| v{item['iteration']} | {item['score_after']:.3f} | "
            + " | ".join(str(category_counts.get(category, 0)) for category in CATEGORIES)
            + (" (reverted) |" if item.get("reverted") else " |")
        )
    scorecard = "# Scorecard\n\n" + "\n".join(table) + "\n"
    (directory / "scorecard.md").write_text(scorecard, encoding="utf-8")

    remaining = [
        f"- {item['case_id']} ({item['category']}): {item['reason']}"
        for item in failures
    ] or ["- No failures remained in the evaluated cases."]
    ungrounded = requirements.get("ungrounded", [])
    ungrounded_lines = [f"- {item.get('topic', item)}: {item.get('reason', 'unsupported by source documents')}"
                        for item in ungrounded] or ["- None flagged."]
    attached = definition.get("tools", [])
    tool_lines = [
        f"- {item.get('name', item)}: {item.get('justification', 'No justification recorded.')}"
        if isinstance(item, dict) else f"- {item}: no justification recorded"
        for item in attached
    ] or ["- None."]
    report = [
        "# Evaluation Report", "",
        f"Observed final score: {evaluation.get('score', 0.0):.3f} across {len(outcomes)} cases.",
        "This is a finite test-set result, not a guarantee of general correctness.", "",
        "## Evaluation set shortfall",
        evalgen_shortfall or "- None.", "",
        "## Remaining failures", *remaining, "",
        "## Ungrounded topics", *ungrounded_lines, "",
        "## Attached tools", *tool_lines, "",
        "## Judge limitations",
        "- Small-model bias can affect both generated answers and any ambiguous tie-break judgment.",
        "- Verbosity can obscure unsupported claims; deterministic checks do not fully parse answer semantics.",
        "- Fuzzy matching can miss valid paraphrases or accept misleading lexical overlap; numeric facts are checked exactly.",
        "- Retrieval and citation checks are deterministic proxies and do not establish factual completeness.", "",
        "## Caveats",
        "- The evaluation set is document-derived and may not cover unseen user phrasing or rare cases.",
        "- Remaining failures are listed above; a strong score should not be read as proof of perfection.",
    ]
    (directory / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return directory / "scorecard.md", directory / "report.md"