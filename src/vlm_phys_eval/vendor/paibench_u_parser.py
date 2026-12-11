"""PAI-Bench-U parser from lmms-eval abf4805859a7382588be1b3e22f7546d1bfd71c0.

Unmodified function; imports adapted to the local package.
Adopted from https://github.com/EvolvingLMMs-Lab/lmms-eval.
"""

import re
from .lmms_mcq_extract import extract_final_mcq_answer


def parse_multi_choice_response(response):
    """
    Changed from MMMU-style complex parsing into simple parsing.
    Fixed to avoid 'D. A book' be parsed as A.
    Same as original LongVideoBench paper (from author Haoning Wu), if parsing failed,
    it will assign a random choice to model.
    """
    final_answer = extract_final_mcq_answer(response, list("ABCDE"))
    if final_answer:
        return final_answer

    import random

    s = response.strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is",
        "The correct option is",
        "Best answer:",
        "Best option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")

    if len(s.split()) > 10 and not re.search("[ABCDE]", s):
        return random.choice(["A", "B", "C", "D", "E"])

    # Try multiple patterns for robustness: (A), [A], A), A
    patterns = [
        r"\(([ABCDE])\)",  # (A)
        r"\[([ABCDE])\]",  # [A]
        r"([ABCDE])\)",  # A)
        r"([ABCDE])\.",  # A.
        r"([ABCDE])",  # A
    ]

    for pattern in patterns:
        matches = re.search(pattern, s)
        if matches is not None:
            return matches[1]

    return random.choice(["A", "B", "C", "D", "E"])

