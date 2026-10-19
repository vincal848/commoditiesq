"""A library of historical stress windows, turned into Scenarios from your own price history.

No prices are stored here: each entry is a window (first and last day) and what happened, and
historical_scenarios measures each underlying's log move over the window in the levels you pass
(a front-month or continuous series per underlying, as in risk.from_history). Days that are not
in the levels (weekends, holidays) snap to the last row on or before them.

The windows bracket the move rather than pin its exact extremes; widen or narrow them to taste.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import polars as pl

from ..risk.tenor import Scenario, from_history


@dataclass(frozen=True)
class Window:
    start: date
    end: date
    what: str


HISTORICAL: dict[str, Window] = {
    "2008 crash": Window(date(2008, 7, 3), date(2008, 12, 19),
                         "Crude from its July 2008 peak through the financial crisis"),
    "2014 OPEC price war": Window(date(2014, 6, 20), date(2015, 1, 13),
                                  "Crude halves as OPEC declines to cut output (Nov 2014 meeting)"),
    "2020 COVID": Window(date(2020, 2, 20), date(2020, 4, 28),
                         "Demand collapse; front WTI settled negative on 20 Apr 2020"),
    "2021 Winter Storm Uri": Window(date(2021, 2, 8), date(2021, 2, 17),
                                    "Texas freeze: gas and ERCOT power spike, production freeze-offs"),
    "2022 Russia-Ukraine": Window(date(2022, 2, 23), date(2022, 3, 8),
                                  "Invasion of Ukraine on 24 Feb 2022: crude, gas and wheat surge"),
    "2022 European gas peak": Window(date(2022, 7, 1), date(2022, 8, 26),
                                     "Nord Stream flows cut; TTF peaks in late August 2022"),
}  # fmt: skip


def _snap(levels: pl.DataFrame, d: date) -> date:
    before = levels.filter(pl.col("date") <= d)
    if before.is_empty():
        raise ValueError(f"levels start after {d}")
    last: date = before["date"].max()  # type: ignore[assignment]
    return last


def historical_scenarios(levels: pl.DataFrame, names: Sequence[str] | None = None) -> list[Scenario]:
    """Scenarios for the named windows (all of HISTORICAL by default) from `levels`: a `date`
    column and one price column per underlying. Windows outside the levels raise.

    A window where a level is not positive (front WTI in April 2020, unrolled) raises, as a log
    move through zero is undefined; use a rolled or later-contract series for it."""
    unknown = set(names or ()) - set(HISTORICAL)
    if unknown:
        raise KeyError(f"no historical window {sorted(unknown)}; known: {sorted(HISTORICAL)}")
    out = []
    for name in names or list(HISTORICAL):
        w = HISTORICAL[name]
        out.append(from_history(name, levels, _snap(levels, w.start), _snap(levels, w.end)))
    return out
