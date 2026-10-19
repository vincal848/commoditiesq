"""Every code block of every tutorial runs, in order, on the recorded data (no network).

A page's blocks share one namespace, as in a notebook. Each page also has a check that the
result is what the text says (the storage deal has positive value, the backtest trades and
rolls, ...), so a tutorial cannot silently stop making sense.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_quick import offline  # noqa: F401  (autouse: recorded EIA and FRED data, no network)

TUTORIALS = Path(__file__).parents[1] / "docs" / "tutorials"


def _run(page: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    monkeypatch.setenv("COMMODITIESQ_DATA", str(tmp_path))
    text = (TUTORIALS / page).read_text()
    blocks = [part.split("```", 1)[0] for part in text.split("```python\n")[1:]]
    assert blocks, f"{page} has no code"
    scope: dict[str, object] = {}
    for i, code in enumerate(blocks):
        exec(compile(code, f"{page}[{i}]", "exec"), scope)
    return scope


def test_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("storage.md", tmp_path, monkeypatch)
    plan, value = s["plan"], s["value"]
    assert plan.value > 0  # type: ignore[attr-defined]
    assert value >= plan.value * 0.95  # type: ignore[attr-defined]
    assert s["engine"].price(s["realistic"], s["market"]) < value  # type: ignore[attr-defined]


def test_backtest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = _run("backtest.md", tmp_path, monkeypatch)["result"]
    assert r.contracts_traded > 0  # type: ignore[attr-defined]
    assert (r.trades["reason"] == "roll").sum() > 20  # type: ignore[attr-defined]
    assert np.isfinite(r.sharpe())  # type: ignore[attr-defined]


def test_stress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("stress.md", tmp_path, monkeypatch)
    from commoditiesq.risk import explain_summary, pnl_explain, stress

    results = stress(s["book"], s["market"], s["scenarios"])  # type: ignore[arg-type]
    assert results.height == 4
    assert (results["pnl"].abs() > 1_000).all()  # every scenario moves the book
    by_position = pnl_explain(s["book"], s["yesterday"], s["market"])  # type: ignore[arg-type]
    out = explain_summary(by_position)
    parts = dict(zip(out["component"], out["pnl"], strict=True))
    # A hedged book's net PnL can be small; judge the residual against the gross move.
    gross = float(by_position.filter(pl.col("component") == "actual")["pnl"].abs().to_numpy().sum())
    assert abs(parts["unexplained"]) < 0.005 * gross


def test_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("models.md", tmp_path, monkeypatch)
    assert s["fit"].params["kappa"] > 0  # type: ignore[attr-defined]
    model, market = np.asarray(s["model_curve"]), np.asarray(s["market_curve"])
    assert np.max(np.abs(model / market - 1)) < 0.05  # the fitted curve sits near the market's
    assert s["price"] > 0  # type: ignore[operator]


def test_spreads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("spreads.md", tmp_path, monkeypatch)
    assert 0.5 < s["market"].corr("CLN24", "CLQ24") <= 1.0  # type: ignore[attr-defined]


def test_research(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("research.md", tmp_path, monkeypatch)
    stats = summary_of(s)
    assert 0.0 < stats["annual_vol"] < 0.5  # vol-scaled to 10%, realised a little off
    from commoditiesq import evaluation as ev

    strategy = s["strategy"]
    assert isinstance(strategy, pl.DataFrame)
    assert 0.0 <= ev.deflated_sharpe(strategy["return"].to_numpy(), n_trials=6) <= 1.0


def summary_of(scope: dict[str, object]) -> dict[str, float]:
    from commoditiesq.backtest import summary

    return summary(scope["strategy"])  # type: ignore[arg-type]


def test_every_tutorial_is_tested_and_in_the_docs() -> None:
    pages = sorted(p.name for p in TUTORIALS.glob("*.md"))
    tested = sorted(
        n.removeprefix("test_") + ".md"
        for n in globals()
        if n.startswith("test_") and n != "test_every_tutorial_is_tested_and_in_the_docs"
    )
    assert pages == tested
    nav = (Path(__file__).parents[1] / "mkdocs.yml").read_text()
    for page in pages:
        assert f"tutorials/{page}" in nav


def test_termvol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("termvol.md", tmp_path, monkeypatch)
    model, vols = s["model"], s["vols"]
    assert model.sigma_0 > model.sigma_inf  # type: ignore[attr-defined]
    assert list(vols) == sorted(vols, reverse=True)  # type: ignore[call-overload]
    price, atm = float(s["price"]), float(s["atm"])  # type: ignore[arg-type]
    assert 0 < price < abs(atm) + 1.0


def test_desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = _run("desk.md", tmp_path, monkeypatch)
    report, margin = s["report"], s["margin"]
    assert report.height == 4  # type: ignore[attr-defined]
    assert report["day_pnl"].null_count() == 0  # type: ignore[index]
    assert margin.total > 0  # type: ignore[attr-defined]
    stressed = s["stress"](s["blotter"].positions(s["today"]), s["market"], [])  # type: ignore[operator, attr-defined]
    assert stressed.height == 0
