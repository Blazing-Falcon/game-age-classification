"""Number formatting shared by the Indonesian and English interfaces."""

from decimal import Decimal

from app.config import Language

INDONESIAN_SEPARATORS = str.maketrans(",.", ".,")


def format_number(
    value: int | float | None,
    language: Language,
    digits: int | None = 0,
    *,
    percent: bool = False,
    grouped: bool = True,
    scientific: bool = False,
    signed: bool = False,
) -> str:
    if value is None:
        return "–"
    separator = "," if grouped else ""
    if digits is None:
        decimal = Decimal(str(value))
        if percent:
            decimal = decimal.scaleb(2)
        formatted = f"{decimal.normalize():z{separator}f}" + ("%" if percent else "")
    elif scientific:
        mantissa, exponent = f"{value:z.{digits}e}".split("e")
        formatted = f"{mantissa}e{int(exponent)}"
    elif isinstance(value, int) and not digits and not percent:
        formatted = f"{value:{separator}}"
    else:
        formatted = f"{value:z{separator}.{digits}{'%' if percent else 'f'}}"
    if signed and value > 0 and formatted.partition("e")[0].strip("0.,%"):
        formatted = "+" + formatted
    return formatted.translate(INDONESIAN_SEPARATORS) if language == "id" else formatted
