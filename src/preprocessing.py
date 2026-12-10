import html
import json
import re
from html.parser import HTMLParser
from typing import Any


URL_PATTERN = re.compile(
    r"""(?ix)
    \b(?:
        https?://
        |www\.
    )
    [^\s<>"']+
    """
)

WHITESPACE_PATTERN = re.compile(r"\s+")
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
SPACED_LETTERS_PATTERN = re.compile(
    r"\b(?:[A-Za-z]\s+){2,}[A-Za-z]\b"
)
MARKDOWN_LINK_PATTERN = re.compile(r"!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)")
MARKDOWN_REFERENCE_PATTERN = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*\S+.*$", re.MULTILINE)
MARKDOWN_HEADING_PATTERN = re.compile(r"(?m)^\s{0,3}#{1,6}\s*")
MARKDOWN_LIST_PATTERN = re.compile(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+")
MARKDOWN_QUOTE_PATTERN = re.compile(r"(?m)^\s*>\s?")
MARKDOWN_FENCE_PATTERN = re.compile(r"(?m)^\s*(```+|~~~+)[^\n]*$")
HTML_COMMENT_PATTERN = re.compile(r"<!--.*?-->", re.DOTALL)
CSS_COMMENT_PATTERN = re.compile(r"/\*.*?\*/", re.DOTALL)
JS_LINE_COMMENT_PATTERN = re.compile(r"(?m)^\s*//.*$")
CSS_DECLARATION_PATTERN = re.compile(
    r"(?i)(?:^|[\s;{])(?:color|background(?:-color)?|font(?:-size|-family|-weight)?|"
    r"display|position|margin(?:-[a-z]+)?|padding(?:-[a-z]+)?|width|height|"
    r"border(?:-[a-z]+)?|opacity|z-index)\s*:\s*[^;{}]+;?"
)
CODE_KEYWORD_PATTERN = re.compile(
    r"(?i)(?:\b(?:console\.log|document\.write|window\.location|"
    r"function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=|"
    r"from\s+[\w.]+\s+import\s+\w+|export\s+default|def\s+\w+\s*\(|class\s+\w+\s*[:({]|"
    r"SELECT\s+.+\s+FROM\s+|INSERT\s+INTO\s+|UPDATE\s+\w+\s+SET\s+)\b|"
    r"(?:^|[\n;])\s*import\s+(?:os|sys|re|json|math|time|datetime|pathlib|typing|"
    r"numpy|pandas|torch|fastapi|requests|streamlit|sklearn|transformers)\b)"
)


class _ReviewHTMLParser(HTMLParser):
    """Remove markup and the contents of non-visible HTML blocks."""

    _DROP_CONTENT_TAGS = {"script", "style", "noscript", "template"}
    _BLOCK_TAGS = {
        "address", "article", "aside", "blockquote", "br", "dd", "div", "dl",
        "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2",
        "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol",
        "p", "pre", "section", "table", "td", "th", "tr", "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._drop_stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self._drop_stack:
            if tag in self._DROP_CONTENT_TAGS:
                self._drop_stack.append(tag)
            return
        if tag in self._DROP_CONTENT_TAGS:
            self._drop_stack.append(tag)
        elif tag in self._BLOCK_TAGS:
            self.parts.append(" ")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._drop_stack and tag.lower() in self._BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._drop_stack:
            if tag == self._drop_stack[-1]:
                self._drop_stack.pop()
            elif tag in self._drop_stack:
                while self._drop_stack:
                    current = self._drop_stack.pop()
                    if current == tag:
                        break
            return
        if tag in self._BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._drop_stack:
            self.parts.append(data)


def _remove_html_markup(text: str) -> str:
    text = HTML_COMMENT_PATTERN.sub(" ", text)
    parser = _ReviewHTMLParser()
    try:
        parser.feed(text)
        parser.close()
        return " ".join(parser.parts)
    except Exception:
        # Conservative fallback: remove tag-shaped markup, preserve surrounding text.
        return re.sub(r"</?[A-Za-z][^>]*>", " ", text)


def _decode_entities_repeatedly(text: str, max_passes: int = 3) -> str:
    for _ in range(max_passes):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def _extract_json_review_if_whole_input(text: str) -> str:
    """Extract common review fields only when the entire input is valid JSON."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return text
    try:
        value: Any = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return text

    review_keys = ("review", "customer review", "customer_review", "text", "content", "comment")
    if isinstance(value, dict):
        lowered = {str(key).strip().lower(): item for key, item in value.items()}
        for key in review_keys:
            candidate = lowered.get(key)
            if isinstance(candidate, str):
                return candidate
        # Do not turn an arbitrary JSON object into a fake review.
        return ""
    if isinstance(value, list):
        # This function is for a single review, not a whole JSON batch.
        return ""
    return text


def normalize_spaced_letters(text: str) -> str:
    """Join isolated letters in patterns such as 'b a g u s' -> 'bagus'."""
    def join_letters(match: re.Match[str]) -> str:
        return re.sub(r"\s+", "", match.group(0))

    return SPACED_LETTERS_PATTERN.sub(join_letters, text)


def clean_review_text(text: Any) -> str:
    """
    Normalize common web-crawling artefacts while preserving review meaning.

    Emojis and punctuation are intentionally preserved because they may carry
    sentiment. This function is deliberately conservative with code-like text:
    it removes recognizable markup/boilerplate patterns, not every symbol.
    """
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    text = text.replace("\ufeff", " ")
    text = CONTROL_CHAR_PATTERN.sub(" ", text)
    text = _decode_entities_repeatedly(text)
    text = _extract_json_review_if_whole_input(text)

    # Remove non-visible markup blocks before removing the remaining tags.
    text = _remove_html_markup(text)

    # Markdown: keep link text before URL removal so links remain readable.
    text = MARKDOWN_LINK_PATTERN.sub(r"\1", text)

    # Remove URLs but retain nearby readable text.
    text = URL_PATTERN.sub(" ", text)

    # Common comments and obvious CSS/JS artefacts.
    text = CSS_COMMENT_PATTERN.sub(" ", text)
    text = JS_LINE_COMMENT_PATTERN.sub(" ", text)
    text = CSS_DECLARATION_PATTERN.sub(" ", text)

    # Markdown: remove reference definitions and formatting markers.
    text = MARKDOWN_REFERENCE_PATTERN.sub(" ", text)
    text = MARKDOWN_HEADING_PATTERN.sub("", text)
    text = MARKDOWN_LIST_PATTERN.sub("", text)
    text = MARKDOWN_QUOTE_PATTERN.sub("", text)
    text = MARKDOWN_FENCE_PATTERN.sub(" ", text)
    text = re.sub(r"(?<!\w)(?:\*\*|__|~~|`|\*|_)(?=\S)", "", text)
    text = re.sub(r"(?<=\S)(?:\*\*|__|~~|`|\*|_)(?!\w)", "", text)

    # Remove standalone, recognizable code fragments; do not erase ordinary
    # product reviews merely because they mention an error or a technology.
    if CODE_KEYWORD_PATTERN.search(text):
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\b(?:console\.log|document\.write)\s*\([^)]*\)", " ", text, flags=re.I)
        text = re.sub(r"\b(?:const|let|var)\s+\w+\s*=\s*[^;\n]+;?", " ", text, flags=re.I)
        text = re.sub(r"\bfunction\s+\w+\s*\([^)]*\)\s*\{[^}]*\}", " ", text, flags=re.I)
        text = re.sub(r"\bdef\s+\w+\s*\([^)]*\)\s*:\s*[^;\n]+", " ", text, flags=re.I)

    text = normalize_spaced_letters(text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()
    return text


def validate_review_content(text: Any, min_letters: int = 2) -> tuple[bool, str]:
    """
    Return (is_valid, cleaned_text).

    A review must contain at least `min_letters` alphabetic characters.
    This rejects empty input, numbers-only, punctuation-only, URL-only and
    emoji-only input, while allowing meaningful short reviews such as 'OK'.
    """
    cleaned = clean_review_text(text)
    letter_count = sum(character.isalpha() for character in cleaned)
    if not cleaned:
        return False, cleaned
    if letter_count < min_letters:
        return False, cleaned
    return True, cleaned
