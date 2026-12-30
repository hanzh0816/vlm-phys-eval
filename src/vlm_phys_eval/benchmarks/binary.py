"""Read explicit binary answers without treating arbitrary prose as a label."""

import re

from ..common import final_answer


def binary_answer(text, *, numeric=False):
    wrappers = " \t\r\n*_()[]\"'`"
    text = final_answer(text).casefold().strip(wrappers)
    if numeric:
        # A frame number, decimal or list of alternatives is not a binary answer.
        answer = text.rstrip(".!。！").strip(wrappers)
        return answer if answer in ("0", "1") else None

    # IntPhys allows analysis before a standalone final Yes/No.
    last = re.split(r"\n|(?<=[.!?。！？])\s+", text)[-1]
    answer = re.fullmatch(r"(?:(?:i say|so|therefore|thus)[,\s]+)?(yes|no)", last.strip(wrappers + ".!。！"))
    if answer:
        return answer[1]
    # Also accept "Yes, ..." and "No. ..." but not "no objects" or "yes/no".
    match = re.match(r"^(yes|no)\b(?:[\s*_]*[,.:;!。，：；！]|\s+(?:indeed|because|since)\b)", text)
    if match and len(set(re.findall(r"\b(?:yes|no)\b", text))) == 1:
        return match[1]
    return None
