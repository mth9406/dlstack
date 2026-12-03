"""Reward functions for online RL (GRPO). TRL calls each as fn(prompts, completions, **columns) and
expects one float per completion. Extra dataset columns (such as `answer`) arrive as keyword lists.
"""

import re


def _text(completion) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion


class RewardFn:
    """Base class. TRL logs each reward under the instance's __name__."""

    def __init__(self):
        self.__name__ = type(self).__name__

    def __call__(self, prompts, completions, **columns) -> list:
        raise NotImplementedError


class ExactMatch(RewardFn):
    """1.0 when the last number in the completion equals the reference answer, else 0.0.

    Args:
        answer_column: Dataset column with the reference answer.
    """

    _NUMBER = re.compile(r"-?\d+(?:\.\d+)?")

    def __init__(self, answer_column: str = "answer"):
        super().__init__()
        self.answer_column = answer_column

    def __call__(self, prompts, completions, **columns):
        answers = columns[self.answer_column]
        scores = []
        for completion, answer in zip(completions, answers):
            numbers = self._NUMBER.findall(_text(completion))
            scores.append(1.0 if numbers and numbers[-1] == str(answer).strip() else 0.0)
        return scores


class FormatMatch(RewardFn):
    """1.0 when the completion matches a regular expression, else 0.0.

    Args:
        pattern: Regular expression searched in the completion.
    """

    def __init__(self, pattern: str):
        super().__init__()
        self.pattern = pattern
        self._compiled = re.compile(pattern, re.DOTALL)

    def __call__(self, prompts, completions, **columns):
        return [1.0 if self._compiled.search(_text(c)) else 0.0 for c in completions]


__all__ = ["ExactMatch", "FormatMatch", "RewardFn"]
