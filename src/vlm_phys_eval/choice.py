"""Deterministic scoring of a single choice from the options shown to the model."""

import re

from .common import accuracy_metrics, final_answer, metric


def listed_choices(text, *, ordered=False):
    # ERQA labels are consecutive. In "B. E. C. F." the notes E and F are values.
    # MindCube can present labels out of order.
    marks = []
    for match in re.finditer(r"(?<!\S)([A-Z])[.:)]\s+", text):
        if not ordered or match[1] == chr(ord("A") + len(marks)):
            marks.append(match)
    ends = [mark.start() for mark in marks[1:]] + [len(text)]
    return {mark[1]: text[mark.end():end].strip() for mark, end in zip(marks, ends)}


def _plain(text):
    wrappers = " \t'\"”‘’“`"
    return " ".join(text.split()).lstrip(wrappers).rstrip(wrappers + ".。")


def _matching_letters(text, options):
    # Letter case can distinguish answers such as MMMU's AA and Aa genotypes.
    exact = [letter for letter, option in options.items() if option == text]
    return exact or [letter for letter, option in options.items() if option.casefold() == text.casefold()]


def parse_choice(response, choices):
    """Return one offered letter or None. Never scan reasoning for isolated letters."""
    text = final_answer(response)
    # Some models emit <B. No</B> or <B. No</answer>. Still require the
    # letter and the complete option text to agree below.
    wrapped = re.fullmatch(r"<(([A-Z])\.\s*[^<>]+?)(?:</(?:answer|\2))?>", text, re.I)
    if wrapped:
        text = wrapped[1]
    text = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([a-zA-Z])\}", r"\1", text)
    text = re.split(r"(?:^|[.!?\n]\s*|\b(?:thus|so|therefore),?\s+)"
                    r"(?:✅\s*)?(?:(?:the |my )?(?:(?:final|best|correct) )?(?:choice|option)"
                    r"\s*(?:is\b|[:：=])\s*|i (?:choose|pick|select) )", text, flags=re.I)[-1]
    text = _plain(text)
    if not text:
        return None

    # A single letter takes priority over a coincidentally identical option text.
    if len(text) == 1 and text.upper() in choices:
        return text.upper()
    options = {letter: _plain(option) for letter, option in choices.items()}
    matches = _matching_letters(text, options)
    if matches:
        # Some MMMU options are identical. Only collapse literal duplicates.
        return matches[0] if len({choices[k] for k in matches}) == 1 else None

    # PAI's prompt ends in "(" so "B)" is also a complete response.
    label = re.fullmatch(r"(?:(?:option|choice) )?[(\[（]? *([a-z])(?: *[)\]）.:：,] *(.*)| (.+))?", text, re.I)
    if not label or label[1].upper() not in choices:
        return None
    letter = label[1].upper()
    detail = label[2] or label[3]
    if not detail or detail.casefold().startswith(("because ", "since ")):
        return letter
    if re.fullmatch(r"is (?:the )?(?:correct|right|best)(?: answer)?", detail, re.I):
        return letter
    # Unpunctuated "A book" could be an article. Only a labelled option can repeat its text.
    if label[2] and letter in _matching_letters(_plain(detail), options):
        return letter
    return None


def score_choices(samples, predictions, get_choices, groups):
    rows = []
    for sample, text in zip(samples, predictions):
        answer = parse_choice(text, get_choices(sample))
        rows.append({
            "id": sample["id"], "prediction": text, "parsed_answer": answer,
            "target": sample["target"], "correct": answer == sample["target"],
            "metadata": sample["metadata"],
        })
    metrics = accuracy_metrics(rows, groups)
    metrics.append(metric("unparsed_count", sum(r["parsed_answer"] is None for r in rows),
                          len(rows), unit="count"))
    return {"metrics": metrics, "samples": rows}
