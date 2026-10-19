# Bring your own data

Everything above the data layer reads one schema per dataset, so data from Bloomberg,
Refinitiv, CME DataMine, an internal database or a spreadsheet works everywhere once it has that
shape: curves, `cq.market`, the backtesters, risk and the desk tools.

## A file or frame

`conform` renames, casts and stamps a frame; `read_files` does the same for CSV, Parquet or
Excel files (globs allowed). Say when each row became known, as a column, a lag after the row's
time, or a clock time on its date. A futures export only needs dates, tickers and settles:
contract codes and delivery dates come from the contract specs.

```python
from datetime import time

from commoditiesq.data import read_files

settles = read_files(
    "exports/cl_*.csv",
    "futures_settlements",
    rename={
        "DATE": "trade_date",
        "TICKER": "contract",
        "PX_SETTLE": "settle",
        "PX_VOLUME": "volume",
        "OPEN_INT": "open_interest",
    },
    source="bloomberg",
    unit="USD/bbl",
    currency="USD",
    available_time=time(17, 30),
    tz="America/New_York",  # settlements known at 17:30 ET
)
```

Tickers can be exchange codes (`CLZ24`), Bloomberg (`CLZ4 Comdty`, `C Z4 Comdty`) or Refinitiv
(`LCOZ4`). One-digit years resolve against each row's own trade date. Desk-specific codes map
with `parse_ticker(..., roots={"WTI": "CL"})`.

## A vendor of your own

`register_source` turns a function into a vendor, so `cq.get` and `cq.market` call it with the
dataset's query, validate what comes back and keep only the query window. `cache=False` keeps
licensed rows out of the cache.

```python
import commoditiesq as cq
from commoditiesq.data import conform, register_source


def from_my_database(query):
    frame = run_sql(query.roots, query.start, query.end)  # your code
    return conform(
        frame,
        "futures_settlements",
        unit="USD/bbl",
        currency="USD",
        available_time=time(17, 30),
        tz="America/New_York",
    )


register_source("futures_settlements", "desk_db", from_my_database, cache=False)
market = cq.market(["CL", "BZ"], asof, vendor="desk_db")
```

## A contract the library does not list

```python
from commoditiesq.instruments import ContractSpec, register_spec

register_spec(
    ContractSpec(
        "XGAS",
        "My regional gas",
        "OTC",
        commodity,
        calendar,
        expiry_rule,
        size=10_000,
        price_unit="USD/MMBtu",
        tick=0.001,
        settlement="financial",
    )
)
```

After that, `XGASH25` parses, curves build, and the backtester and desk tools trade it.

## Option settlements and margin tables

Daily option settlements go into `option_settlements` the same way (`kind` may be C/P or
Call/Put; `underlying` any futures ticker), and `pricing.surfaces_from_settlements` turns a
day's out-of-the-money settles into SVI surfaces for every contract. The exchange's margin
schedule goes into `exchange_margins` (rate per contract by delivery-month range and effective
date); `desk.outright_margins` charges a book at those rates and `desk.implied_scan_ranges`
scales `span_margin` to them.
