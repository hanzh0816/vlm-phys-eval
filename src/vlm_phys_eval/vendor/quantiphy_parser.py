"""Unmodified parsing and context functions from the official QuantiPhy example.

Source: Paulineli/QuantiPhy, aa8daa7a5736ce3514ed985189ad27ef4a2e6e68.
Only module imports are isolated from the API/inference example.
"""
import re
import numpy as np
import pandas as pd

# 2. Number Parsing
# ───────────────────────────────────────────────────────────────
num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
EXACT_NUMBER_WITH_UNIT_RE = re.compile(
    r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?\s*(?:"
    r"meters?|meter|m|kilometers?|kilometer|km|centimeters?|centimeter|cm|millimeters?|millimeter|mm|"
    r"inches?|inch|in|feet|foot|ft|yards?|yard|yd|"
    r"seconds?|second|s|minutes?|minute|min|hours?|hour|h|"
    r"m/s|m/s²|m/s^2|m/s2|km/h|kph|mph|ft/s|cm/s|mm/s|"
    r"m/s/s|m/s²|m/s^2|m/s2|ft/s²|ft/s^2|ft/s2|cm/s²|cm/s^2|cm/s2|mm/s²|mm/s^2|mm/s2|g"
    r")?\s*$",
    re.IGNORECASE,
)

def parse_number(text: str) -> float:
    """
    Extract numerical value from text following a 5-step process:
    1. Exact Match Validation: Check if response strictly matches numerical format with units
    2. Delimiter Search: Find last occurrence of answer markers ("=", "Final Answer:", "Answer:", "=>", ":", "is:", "The answer is:", "Example:")
    3. Unit Sanitization: Remove common physical units
    4. Heuristic Extraction: Extract last valid number, take absolute value
    5. Failure Handling: Return NaN if no valid number found

    Returns:
        float: Numerical value (absolute value) or np.nan if parsing fails
    """
    if not text or pd.isna(text):
        return np.nan

    original_text = str(text).strip()

    # Step 1: Exact Match Validation
    # Check if the response is concise (only value and unit matching requested physical quantity)
    # Pattern: optional sign, number, optional unit
    if EXACT_NUMBER_WITH_UNIT_RE.match(original_text):
        # Extract number from exact match
        num_match = num_re.search(original_text)
        if num_match:
            try:
                value = float(num_match.group(0))
                return abs(value)  # Take absolute value
            except ValueError:
                pass

    # Step 2: Delimiter Search
    # Find the last occurrence of answer markers
    text_to_parse = original_text
    delimiters = ["Final Answer:", "Answer:", "=>", "=", ":", "is:", "The answer is:", "Example:"]

    # Find the last occurrence of any delimiter
    last_delimiter_pos = -1
    last_delimiter = None
    for delimiter in delimiters:
        # Find all occurrences
        positions = [m.start() for m in re.finditer(re.escape(delimiter), text_to_parse, re.IGNORECASE)]
        if positions:
            last_pos = max(positions)
            if last_pos > last_delimiter_pos:
                last_delimiter_pos = last_pos
                last_delimiter = delimiter

    # If delimiter found, extract text after the last occurrence
    if last_delimiter_pos >= 0 and last_delimiter:
        # Split at the last occurrence and take everything after it
        parts = text_to_parse.rsplit(last_delimiter, 1)
        if len(parts) > 1:
            text_to_parse = parts[-1].strip()

    # Step 3: Unit Sanitization
    # Remove common physical units
    text_cleaned = text_to_parse.lower()
    units_to_remove = [
        # size / distance
        'kilometers', 'kilometer', 'km',
        'meters', 'meter', 'm',
        'centimeters', 'centimeter', 'cm',
        'millimeters', 'millimeter', 'mm',
        'inches', 'inch', 'in',
        'feet', 'foot', 'ft',
        'yards', 'yard', 'yd',
        # time
        'hours', 'hour', 'h',
        'minutes', 'minute', 'min',
        'seconds', 'second', 's',
        # speed
        'km/h', 'kph', 'mph', 'ft/s', 'm/s', 'cm/s', 'mm/s',
        # acceleration
        'm/s/s', 'm/s²', 'm/s^2', 'm/s2',
        'ft/s²', 'ft/s^2', 'ft/s2',
        'cm/s²', 'cm/s^2', 'cm/s2',
        'mm/s²', 'mm/s^2', 'mm/s2',
        'g',
        # area (existing support retained)
        'm^2', 'm²',
    ]
    for unit in units_to_remove:
        text_cleaned = text_cleaned.replace(unit, '')

    # Step 4: Heuristic Extraction
    # Find all numbers in the cleaned text
    all_numbers = num_re.findall(text_cleaned)

    if all_numbers:
        # Take the last valid number (assuming final conclusion is at the end)
        try:
            value = float(all_numbers[-1])
            return abs(value)  # Take absolute value
        except (ValueError, IndexError):
            pass

    # If still no number found, try the original text (before delimiter search)
    all_numbers_original = num_re.findall(original_text)
    if all_numbers_original:
        try:
            value = float(all_numbers_original[-1])
            return abs(value)  # Take absolute value
        except (ValueError, IndexError):
            pass

    # Step 5: Failure Handling
    # Return NaN if no valid number identified
    return np.nan
def build_context_prefix(prior=None, depth_info=None):
    """Construct a shared context prefix for prompts based on prior and depth information.
    
    Args:
        prior: The prior information (can be ground_truth_prior or alt_prior)
        depth_info: Optional depth information
    """
    parts = []

    if prior is not None and not pd.isna(prior):
        prior_text = str(prior).strip()
        if prior_text:
            parts.append(f"Given that {prior_text}.")

    if depth_info is not None and not pd.isna(depth_info):
        depth_text = str(depth_info).strip()
        if depth_text:
            parts.append(
                "Additionally, you have the following information about the distance between the objects in the video and the shooting camera: "
                f"{depth_text}"
            )

    if not parts:
        return ""

    context = " ".join(parts).strip()
    if context[-1] not in ".!?":
        context += "."
    return context + " "
