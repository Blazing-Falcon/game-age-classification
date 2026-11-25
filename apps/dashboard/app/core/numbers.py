"""Number formatting shared by the Indonesian and English interfaces."""

from app.config import Language

INDONESIAN_SEPARATORS = str.maketrans(",.", ".,")


def format_number(
    value: int | float | None, language: Language, digits: int = 0, *, percent: bool = False
) -> str:
    if value is None:
        return "–"
    if isinstance(value, int) and not digits and not percent:
        formatted = f"{value:,}"
    else:
        formatted = f"{value:,.{digits}{'%' if percent else 'f'}}"
    return formatted.translate(INDONESIAN_SEPARATORS) if language == "id" else formatted
