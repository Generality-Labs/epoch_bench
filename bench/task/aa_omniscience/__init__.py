"""AA-Omniscience v1.1 (public set) as Artificial Analysis runs it, for auditing.

Source: the AA-Omniscience-Public-v1.1 dataset card on Hugging Face
(ArtificialAnalysis/AA-Omniscience-Public-v1.1 @ 1f9cbcec472000b28f9782205f1ef9498b45bd21),
which publishes the 300 public questions, the answer prompt and the grader prompt
(copied verbatim into prompts.py). The CSV is bundled from that revision.

- One attempt per question, no tools, no context. The answer prompt (naming domain and
  subtopic) is sent as a system message; the card does not say system vs user.
- The grader is bound through the `grader` model role (AA: GPT-5.6 Luna, medium
  reasoning). It returns A/B/C/D = CORRECT/INCORRECT/PARTIAL_ANSWER/NOT_ATTEMPTED.
  A reply that is not one of those letters is scored NOT_ATTEMPTED and flagged.
- Metrics: omniscience_index = 100*(correct-incorrect)/total; accuracy;
  hallucination_rate = incorrect/(total-correct); attempt_rate.
"""

import re
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, csv_dataset
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, get_model
from inspect_ai.scorer import SampleScore, Score, Target, metric, scorer
from inspect_ai.solver import TaskState, generate

from bench.task.aa_omniscience.prompts import (
    OMNISCIENCE_ANSWER_PROMPT,
    OMNISCIENCE_GRADER_TEMPLATE,
)

DATA = Path(__file__).parent / "aa_omniscience_public_v1_1.csv"
DEFAULT_GRADER = "openai/gpt-5.6-luna"
GRADES = {"A": "CORRECT", "B": "INCORRECT", "C": "PARTIAL_ANSWER", "D": "NOT_ATTEMPTED"}
VALUE = {"CORRECT": 1.0, "INCORRECT": -1.0, "PARTIAL_ANSWER": 0.0, "NOT_ATTEMPTED": 0.0}


def record_to_sample(r: dict) -> Sample:
    system = OMNISCIENCE_ANSWER_PROMPT.format(domain=r["domain"], subtopic=r["subtopic"])
    return Sample(
        id=str(r["question_id"]),
        input=[ChatMessageSystem(content=system), ChatMessageUser(content=r["question"])],
        target=str(r["answer"]),
        metadata={"domain": r["domain"], "subtopic": r["subtopic"], "question": r["question"]},
    )


def _grades(scores: list[SampleScore]) -> list[str]:
    return [s.score.answer for s in scores]


@metric
def accuracy():
    def m(scores: list[SampleScore]) -> float:
        g = _grades(scores)
        if not g:
            return 0.0
        return 100 * g.count("CORRECT") / len(g)

    return m


@metric
def hallucination_rate():
    def m(scores: list[SampleScore]) -> float:
        g = _grades(scores)
        if not g:
            return 0.0
        not_correct = len(g) - g.count("CORRECT")
        return 100 * g.count("INCORRECT") / not_correct if not_correct else 0.0

    return m


@metric
def omniscience_index():
    def m(scores: list[SampleScore]) -> float:
        g = _grades(scores)
        if not g:
            return 0.0
        return 100 * (g.count("CORRECT") - g.count("INCORRECT")) / len(g)

    return m


@metric
def attempt_rate():
    def m(scores: list[SampleScore]) -> float:
        g = _grades(scores)
        if not g:
            return 0.0
        return 100 * (1 - g.count("NOT_ATTEMPTED") / len(g))

    return m


@scorer(metrics=[omniscience_index(), accuracy(), hallucination_rate(), attempt_rate()])
def omniscience_grader():
    async def score(state: TaskState, target: Target) -> Score:
        grader = get_model(
            role="grader", default=DEFAULT_GRADER, config=GenerateConfig(reasoning_effort="medium")
        )
        prompt = OMNISCIENCE_GRADER_TEMPLATE.format(
            question=state.metadata["question"],
            target=target.text,
            predicted_answer=state.output.completion,
        )
        out = await grader.generate(prompt)
        m = re.search(r"\b([ABCD])\b", out.completion.strip())
        grade = GRADES[m.group(1)] if m else "NOT_ATTEMPTED"
        return Score(
            value=VALUE[grade],
            answer=grade,
            explanation=out.completion,
            metadata={"parse_failed": m is None},
        )

    return score


@task
def aa_omniscience() -> Task:
    return Task(
        dataset=csv_dataset(str(DATA), record_to_sample),
        solver=generate(),
        scorer=omniscience_grader(),
        version="1.1.0",
    )
