"""Write trimmed EIA-923 and EIA-860 workbooks for the tests from EIA's yearly zip files.

Keeps the workbook layout (title rows, header row, sheet names) but only the
rows the tests need. Needs xlsxwriter (pip install xlsxwriter).

    tests/fixtures/eia923_2024_subset.xlsx  pages 1 and 5: NYISO plants (NYIS) and plant 3 (Barry)
    tests/fixtures/eia923_2023_subset.xlsx  pages 1 and 5: NYISO plants
    tests/fixtures/eia860_2022_plant.xlsx   NYISO plants
    tests/fixtures/eia860_2022_generator.xlsx  their operable generators

Run: python scripts/make_eia_fixtures.py
"""

import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import polars as pl
import xlsxwriter

from commoditiesq.data import http

OUT = Path(__file__).parents[1] / "tests" / "fixtures"
F923 = "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_{year}.zip"
F860 = "https://www.eia.gov/electricity/data/eia860/archive/xls/eia860{year}.zip"
PAGES = {"Page 1 Generation and Fuel Data": "Plant Id", "Page 5 Fuel Receipts and Costs": "YEAR"}


def _cell(v: object) -> object:
    try:
        return float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return v


def _member(url: str, contains: str) -> bytes:
    body = http.get(url)
    assert body is not None, url
    zf = zipfile.ZipFile(io.BytesIO(body))
    return zf.read(next(n for n in zf.namelist() if contains in n))


def subset(xlsx: bytes, sheets: dict[str, str], keep: Callable[[dict[str, str]], bool], out: Path) -> None:
    book = xlsxwriter.Workbook(out)
    for name, first in sheets.items():
        raw = pl.read_excel(xlsx, sheet_name=name, engine="calamine", read_options={"header_row": None})
        raw = raw.cast(pl.String)
        col0 = raw[raw.columns[0]]
        header = next(i for i, v in enumerate(col0) if v is not None and v.strip() == first)
        names = [" ".join(str(v).split()) for v in raw.row(header)]
        rows = [r for r in raw.slice(header + 1).iter_rows() if keep(dict(zip(names, r, strict=True)))]
        sheet = book.add_worksheet(name)
        for i, row in enumerate([*raw.head(header + 1).iter_rows(), *rows]):
            for j, v in enumerate(row):
                if v not in (None, ""):
                    sheet.write(i, j, v if i <= header else _cell(v))
    book.close()
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")


def main() -> None:
    def ny_or_barry(r: dict[str, str]) -> bool:
        return r.get("Balancing Authority Code") == "NYIS" or r.get("Plant Id") == "3"

    def ny(r: dict[str, str]) -> bool:
        return r.get("Balancing Authority Code") == "NYIS"

    for year, keep in ((2024, ny_or_barry), (2023, ny)):
        workbook = _member(F923.format(year=year), "Schedules_2_3_4_5")
        subset(workbook, PAGES, keep, OUT / f"eia923_{year}_subset.xlsx")
    plants = _member(F860.format(year=2022), "2___Plant")
    subset(plants, {"Plant": "Utility ID"}, ny, OUT / "eia860_2022_plant.xlsx")
    sheet = pl.read_excel(plants, sheet_name="Plant", engine="calamine", read_options={"header_row": 1})
    codes = set(sheet.filter(pl.col("Balancing Authority Code") == "NYIS")["Plant Code"].cast(pl.String))
    generators = _member(F860.format(year=2022), "3_1_Generator")
    subset(
        generators,
        {"Operable": "Utility ID"},
        lambda r: r.get("Plant Code") in codes,
        OUT / "eia860_2022_generator.xlsx",
    )


if __name__ == "__main__":
    main()
