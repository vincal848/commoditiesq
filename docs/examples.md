# Examples

Each script lives in `examples/` and runs on keyless public data (cached after
the first run). The output below is recorded from a real run.

## Calibrate Schwartz-Smith to WTI

```python
--8 < --"examples/calibrate_crude.py"
```

```text
--8<-- "docs/examples/calibrate_crude.txt"
```

## Value gas storage: intrinsic, hedge, LSMC, deltas

```python
--8 < --"examples/value_gas_storage.py"
```

```text
--8<-- "docs/examples/value_gas_storage.txt"
```

The intrinsic hedge is all-or-nothing (buy the cheapest month, sell the
dearest); the LSMC deltas spread the exposure across the curve because the
optimal schedule depends on how prices move.

## Weekly gas storage estimate from weather

```python
--8 < --"examples/storage_estimate.py"
```

```text
--8<-- "docs/examples/storage_estimate.txt"
```

## Storage-report event study (point-in-time backtest)

```python
--8 < --"examples/backtest_storage_report.py"
```

```text
--8<-- "docs/examples/backtest_storage_report.txt"
```

A negative result, kept on purpose: the weather-based estimate beats the
5-year average by a wide margin, but by Wednesday's close the market already
knows the weather.

## NYISO merit order

Needs `pip install "commoditiesq[iso]"`.

```python
--8 < --"examples/merit_order_nyiso.py"
```

```text
--8<-- "docs/examples/merit_order_nyiso.txt"
```
