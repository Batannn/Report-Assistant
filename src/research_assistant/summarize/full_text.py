"""Methods and conclusions from the PDF of an arXiv paper.

Only excerpts are kept: whole papers do not fit into the token limits of free LLM tiers, and
these are the parts that abstracts leave out.
"""
import io
import logging
import re
import time

import requests
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from src.research_assistant.schemas import Paper

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 30.0
MAX_PDF_BYTES = 30_000_000
# arXiv asks automated clients to wait three seconds between requests.
ARXIV_DELAY_SECONDS = 3.0
METHODS_CHARS = 4000
CONCLUSIONS_CHARS = 5000

_NUMBERING = r"^[ \t]*(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?[ \t]+)?"
_MORE = r"(?:[ \t]+(?:and|&)[ \t]+[\w \t]{1,40})?[ \t]*[:.]?[ \t]*$"


def _heading(names: str) -> re.Pattern:
    return re.compile(f"{_NUMBERING}(?:{names}){_MORE}", re.IGNORECASE | re.MULTILINE)


_METHODS = _heading(
    r"(?:materials and )?methods?|methodology|(?:our |proposed )?approach|(?:experimental|numerical) (?:setup|methods?|details)"
)
_CONCLUSIONS = _heading(r"limitations?|(?:general )?discussions?|(?:summary and )?conclusions?|concluding remarks")
_END = _heading(r"references|bibliography|acknowledge?ments?")


def fetch_excerpts(paper: Paper) -> str | None:
    """Excerpts from the paper's PDF, or None if it is not on arXiv or cannot be read."""
    match = re.match(r"https?://arxiv\.org/abs/([\w./-]+)$", paper.url)
    if not match:
        return None
    time.sleep(ARXIV_DELAY_SECONDS)
    try:
        return extract_excerpts(_pdf_text(_download(f"https://arxiv.org/pdf/{match[1]}")))
    except (requests.RequestException, PyPdfError, ValueError) as exc:
        logger.warning("No full text for %s: %s", paper.url, exc)
        return None


def _download(url: str) -> bytes:
    with requests.get(
        url, timeout=REQUEST_TIMEOUT, stream=True, headers={"User-Agent": "ReportAssistant/1.0"}
    ) as response:
        response.raise_for_status()
        content = bytearray()
        for chunk in response.iter_content(1 << 16):
            content += chunk
            if len(content) > MAX_PDF_BYTES:
                raise ValueError("the PDF is too large")
        return bytes(content)


def _pdf_text(content: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)


def extract_excerpts(text: str) -> str | None:
    """The start of the methods and of the conclusions, or of the body and its end if not found."""
    ends = [match.start() for match in _END.finditer(text) if match.start() > len(text) * 0.3]
    body = text[: ends[0]] if ends else text
    if len(body.strip()) < 500:  # a scan without a text layer
        return None

    methods = _METHODS.search(body)
    start = methods.start() if methods else 0
    methods_end = start + METHODS_CHARS
    parts = [body[start:methods_end]]

    conclusions = [match.start() for match in _CONCLUSIONS.finditer(body) if match.start() > len(body) * 0.3]
    start = conclusions[0] if conclusions else max(0, len(body) - CONCLUSIONS_CHARS)
    parts.append(body[max(start, methods_end) :][:CONCLUSIONS_CHARS])
    return "\n[...]\n".join(_clean(part) for part in parts if part.strip())


def _clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # words hyphenated at line ends
    return re.sub(r"\s+", " ", text).strip()
