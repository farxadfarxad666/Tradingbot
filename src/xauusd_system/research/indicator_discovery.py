from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from xauusd_system.market_structure import discover_indicator_edges
from xauusd_system.research.dataset import load_price_csv


def build_indicator_discovery_report(
    *,
    prices_path: str | Path = "data/raw/xauusd_prices.csv",
    output_path: str | Path | None = "artifacts/indicator_discovery.json",
) -> dict[str, Any]:
    candles = load_price_csv(prices_path)
    rows = discover_indicator_edges(candles, horizon_bars=16)
    report = {
        "status": "indicator-discovery-ready",
        "symbol": "GOLD",
        "data_coverage": {
            "price_rows": len(candles),
            "price_start": candles[0].time.isoformat() if candles else None,
            "price_end": candles[-1].time.isoformat() if candles else None,
            "timeframe": "M15",
            "forward_horizon_bars": 16,
        },
        "principle": (
            "The model ranks indicator rules on historical GOLD data. New indicators stay advisory "
            "until they survive walk-forward and live-forward validation."
        ),
        "rows": [asdict(row) for row in rows],
        "best_candidates": [asdict(row) for row in rows if row.recommendation == "candidate"][:10],
        "implementation_note": (
            "Fibonacci and Elliott are included as structure context. They can add confirmation or conflict, "
            "but they should not open trades alone without trend/regime and risk confirmation."
        ),
    }
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
