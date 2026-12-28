"""Turn the [1], [2] citations of a report into links to the cited papers (for display only)."""
import re

from src.research_assistant.schemas import PaperSummary

# Math and code are matched first so that brackets inside them are left alone.
_PATTERN = re.compile(
    r"(?P<skip>```.*?```|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]+\$)"
    r"|(?<!\\)\[(?P<numbers>\d+(?:\s*[,;]\s*\d+)*)\](?!\()",
    re.DOTALL,
)


def link_citations(markdown: str, sources: list[PaperSummary]) -> str:
    """Link every [n] (also [1, 2]) to source n. Numbers without a matching source stay text."""

    def replace(match: re.Match) -> str:
        if match["skip"]:
            return match["skip"]
        numbers = [int(number) for number in re.findall(r"\d+", match["numbers"])]
        if not all(1 <= number <= len(sources) and sources[number - 1].url for number in numbers):
            return match[0]
        return "".join(f"[\\[{number}\\]](<{sources[number - 1].url}>)" for number in numbers)

    return _PATTERN.sub(replace, markdown)
