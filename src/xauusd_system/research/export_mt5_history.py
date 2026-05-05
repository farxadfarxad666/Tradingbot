from __future__ import annotations

import argparse

from xauusd_system.data.collector import MT5DataCollector, TIMEFRAMES
from xauusd_system.env import load_env_file


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Export XM MT5 GOLD/XAUUSD candles to CSV.")
    parser.add_argument("--timeframe", default="M15", choices=sorted(TIMEFRAMES))
    parser.add_argument("--from-date", default="2021-04-27")
    parser.add_argument("--to-date", default="2026-04-27")
    parser.add_argument("--output", default="data/raw/xauusd_prices.csv")
    args = parser.parse_args()

    result = MT5DataCollector().collect_candles(
        timeframe=args.timeframe,
        from_date=args.from_date,
        to_date=args.to_date,
        output=args.output,
    )
    print(f"exported {result.rows} {result.timeframe} candles for {result.symbol} to {result.output}")


if __name__ == "__main__":
    main()
