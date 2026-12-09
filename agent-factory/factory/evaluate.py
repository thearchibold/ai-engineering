"""Eval: run a fixed question set and score every run, so changes can be measured.

Scores are deterministic (no model as judge): status, grounding, key-fact recall, cost.
"""
from datetime import datetime
from pathlib import Path

import yaml

from factory.config import Factory
from factory.factory import run_task
from factory.grounding import squash


def recall(answer: str, facts: list[str]) -> float:
    """Share of expected key facts that appear in the answer (case/whitespace-insensitive)."""
    if not facts:
        return 1.0
    text = squash(answer)
    return sum(squash(f) in text for f in facts) / len(facts)


def evaluate(questions_path: Path, cfg: Factory, web, limit: int | None = None,
             runs_dir: Path = Path("runs")) -> str:
    questions = yaml.safe_load(questions_path.read_text())[:limit]
    rows = []
    for i, q in enumerate(questions, 1):
        print(f"== [{i}/{len(questions)}] {q['question']}", flush=True)
        r = run_task(q["question"], cfg, web, yes=True, runs_dir=runs_dir)
        rows.append((q["question"], r, recall(r.answer, q.get("facts", []))))

    n = len(rows)
    out = [f"# Factory eval — {datetime.now():%Y-%m-%d %H:%M}", "",
           f"Default model: `{cfg.model}` · questions: {n}", "",
           "| # | Question | Status | Budget exhausted | Findings acc/prop | Answer check | Recall "
           "| Model calls | Tokens in+out | Seconds |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for i, (question, r, rec) in enumerate(rows, 1):
        s = r.scores
        out.append(f"| {i} | {question} | {r.status} | {'yes' if r.budget_exhausted else 'no'} "
                   f"| {s['findings_accepted']}/{s['findings_proposed']} "
                   f"| {'pass' if s['answer_check_passed'] else 'fail'} | {rec:.2f} | {s['model_calls']} "
                   f"| {s['prompt_tokens']}+{s['output_tokens']} | {s['seconds']:.0f} |")
    if n:
        def avg(key):
            return sum(r.scores[key] for _, r, _ in rows) / n
        accepted, proposed = avg("findings_accepted") * n, avg("findings_proposed") * n
        out.append(f"| | **Average** | {sum(r.status == 'ok' for _, r, _ in rows)}/{n} ok "
                   f"| {sum(r.budget_exhausted for _, r, _ in rows)}/{n} "
                   f"| {accepted / proposed if proposed else 0:.0%} accepted "
                   f"| {avg('answer_check_passed'):.0%} pass | {sum(rec for *_, rec in rows) / n:.2f} "
                   f"| {avg('model_calls'):.1f} | {avg('prompt_tokens'):.0f}+{avg('output_tokens'):.0f} "
                   f"| {avg('seconds'):.0f} |")
    out += ["", "Traces: " + ", ".join(f"`{r.run_dir}`" for _, r, _ in rows)]
    return "\n".join(out) + "\n"
