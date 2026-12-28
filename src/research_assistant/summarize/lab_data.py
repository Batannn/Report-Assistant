"""Deterministic summaries of uploaded lab measurements (.csv / .xlsx).

All statistics are computed here with pandas; the LLM only ever sees the finished table.
"""
import csv
import io
import math
from pathlib import Path

import pandas as pd

SUPPORTED_SUFFIXES = (".csv", ".xlsx")


def summarize_lab_data(content: bytes, filename: str) -> str:
    """Return a Markdown summary of the measurements in `content`.

    The first row must hold the column names. Raises ValueError with a user-readable
    message if the file cannot be read as a table.
    """
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        tables = {filename: _read_csv(content)}
    elif suffix == ".xlsx":
        tables = {f"{filename}, sheet {name}": df for name, df in _read_xlsx(content).items()}
    else:
        raise ValueError(f"Unsupported file type '{suffix}'; use {' or '.join(SUPPORTED_SUFFIXES)}.")

    tables = {name: df for name, df in tables.items() if not df.empty}
    if not tables:
        raise ValueError(f"No measurements found in '{filename}'.")
    sections = {name: _describe(name, df) for name, df in tables.items()}
    if not any(sections.values()):
        raise ValueError(f"No numeric columns found in '{filename}'.")
    return "\n\n".join(
        section or f"**{_escape(name)}**: no numeric columns, not summarized"
        for name, section in sections.items()
    )


# ---------- reading ----------

def _read_csv(content: bytes) -> pd.DataFrame:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1250", errors="replace")  # Excel's CSV export on Polish Windows

    header = next((line for line in text.splitlines() if line.strip()), "")
    # ";" and tab win over ",", which may just be part of a column name or a decimal comma.
    # Without any delimiter the file is one column, so its commas are decimal commas too.
    delimiter = next((d for d in (";", "\t", ",") if d in header), ";")

    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    columns: list[str] | None = None
    rows: list[list[str | None]] = []
    for row in _checked(reader):
        if not any(cell.strip() for cell in row):
            continue
        if columns is None:
            columns = row
            continue
        while len(row) > len(columns) and not row[-1].strip():
            row.pop()  # trailing delimiter
        if len(row) > len(columns):
            raise ValueError(
                f"Line {reader.line_num} has {len(row)} values but there are {len(columns)} columns. "
                "If the file uses decimal commas, separate the columns with ';'."
            )
        rows.append(row + [None] * (len(columns) - len(row)))

    df = pd.DataFrame(rows, columns=columns, dtype=object)
    if delimiter != ",":
        df = df.map(_parse_decimal_comma)
    return df


def _checked(reader):
    try:
        yield from reader
    except csv.Error as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc


def _parse_decimal_comma(cell: str | None) -> object:
    number = _to_number(cell.replace(",", ".")) if cell else None
    return cell if number is None else number


def _read_xlsx(content: bytes) -> dict[str, pd.DataFrame]:
    try:
        sheets = pd.read_excel(io.BytesIO(content), sheet_name=None, dtype=object, engine="openpyxl")
    except Exception as exc:  # openpyxl raises many unrelated types for damaged files
        raise ValueError(f"Could not read the Excel file: {exc}") from exc
    return {name: df.dropna(how="all") for name, df in sheets.items()}


# ---------- statistics ----------

def _to_number(cell: object) -> float | None:
    """The cell as a finite number, or None (text, dates, booleans, inf)."""
    if isinstance(cell, bool) or not isinstance(cell, (int, float, str)):
        return None
    if isinstance(cell, str) and "_" in cell:  # float("1_2") is 12.0, but here it is a sample ID
        return None
    try:
        number = float(cell)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _is_blank(cell: object) -> bool:
    return bool(pd.isna(cell)) or (isinstance(cell, str) and not cell.strip())


def _escape(text: object) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _describe(name: str, df: pd.DataFrame) -> str | None:
    """Statistics table plus notes on everything left out, or None without numeric columns."""
    lines = [
        f"**{_escape(name)}**: {len(df)} rows, {len(df.columns)} columns",
        "",
        "| Column | n | Mean | Std (sample) | Min | Median | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    notes = []
    has_numbers = False
    for position, column in enumerate(df.columns):
        label = _escape(column) or f"Column {position + 1}"
        cells = [cell for cell in df.iloc[:, position] if not _is_blank(cell)]
        blank = len(df) - len(cells)
        numbers = [number for number in map(_to_number, cells) if number is not None]
        if not numbers:
            notes.append(f"- {label}: no numeric values, not summarized")
            continue
        has_numbers = True
        values = pd.Series(numbers, dtype=float)
        stats = [values.mean(), values.std(), values.min(), values.median(), values.max()]
        cols = " | ".join("n/a" if pd.isna(stat) else f"{stat:.6g}" for stat in stats)
        lines.append(f"| {label} | {len(values)} | {cols} |")

        skipped = [cell for cell in cells if _to_number(cell) is None]
        if skipped:
            notes.append(f"- {label}: skipped {len(skipped)} non-numeric value(s), e.g. '{_escape(skipped[0])}'")
        if blank:
            notes.append(f"- {label}: {blank} empty value(s)")
    if not has_numbers:
        return None
    return "\n".join(lines + ([""] + notes if notes else []))
