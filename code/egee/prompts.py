"""Prompt text shared by every method and every branch (design doc §5.6)."""
LETTERS = "ABCDEFGH"


def question_text(item):
    lines = [f"Question: {item['question']}", "Options:"]
    for letter, opt in zip(LETTERS, item["options"]):
        lines.append(f"{letter}. {opt}")
    lines.append("Answer with the option's letter from the given choices.")
    return "\n".join(lines)


def option_letters(item):
    return list(LETTERS[: len(item["options"])])
