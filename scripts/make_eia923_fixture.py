"""Write tests/fixtures/eia923_2024_subset.xlsx from EIA's 2024 EIA-923 file.

Keeps the workbook layout (title rows, header row, sheet names) but only the
rows the tests need: every NYISO plant (balancing authority NYIS) plus plant 3
(Barry, a coal plant in Southern Co.). Needs xlsxwriter (pip install xlsxwriter).

Run: python scripts/make_eia923_fixture.py
"""

import io
import zipfile
from pathlib import Path

import polars as pl
import xlsxwriter

from commoditiesq.data import http

URL = "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_2024.zip"
OUT = Path(__file__).parents[1] / "tests" / "fixtures" / "eia923_2024_subset.xlsx"
SHEETS = {"Page 1 Generation and Fuel Data": "Plant Id", "Page 5 Fuel Receipts and Costs": "YEAR"}


def _cell(v: object) -> object:
    try:
        return float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return v


def main() -> None:
    body = http.get(URL)
    assert body is not None
    zf = zipfile.ZipFile(io.BytesIO(body))
    member = next(n for n in zf.namelist() if "Schedules_2_3_4_5" in n)
    xlsx = zf.read(member)
    book = xlsxwriter.Workbook(OUT)
    for name, first in SHEETS.items():
        raw = pl.read_excel(xlsx, sheet_name=name, engine="calamine", read_options={"header_row": None})
        col0 = raw[raw.columns[0]].cast(pl.String)
        header = next(i for i, v in enumerate(col0) if v is not None and v.strip() == first)
        names = [" ".join(str(v).split()) for v in raw.row(header)]
        ba, plant = names.index("Balancing Authority Code"), names.index("Plant Id")
        keep = [r for r in raw.slice(header + 1).iter_rows() if r[ba] == "NYIS" or r[plant] == "3"]
        sheet = book.add_worksheet(name)
        for i, row in enumerate([*raw.head(header + 1).iter_rows(), *keep]):
            for j, v in enumerate(row):
                if v not in (None, ""):
                    sheet.write(i, j, v if i <= header else _cell(v))
    book.close()
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
