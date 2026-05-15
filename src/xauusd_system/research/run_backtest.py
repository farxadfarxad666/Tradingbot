from __future__ import annotations

import argparse

from dataclasses import replace

from xauusd_system.config import AppConfig
from xauusd_system.research.backtest import (
    BacktestConfig,
    run_backtest,
    run_combined_backtest,
    run_walk_forward_combined,
    save_backtest_outputs,
    save_walk_forward_report,
)
from xauusd_system.models import TradingHorizon


def main() -> None:
    live_risk = AppConfig().risk
    parser = argparse.ArgumentParser(description="Run strict XAUUSD strategy backtest.")
    parser.add_argument("--prices", default="data/raw/xauusd_prices.csv")
    parser.add_argument("--fundamentals", default="data/raw/fundamentals.csv")
    parser.add_argument("--politics", default="data/raw/political.csv")
    parser.add_argument("--calendar", default="data/raw/economic_calendar.csv")
    parser.add_argument("--report-output", default="artifacts/backtest_report.json")
    parser.add_argument("--trades-output", default="artifacts/backtest_trades.csv")
    parser.add_argument(
        "--risk-per-trade-pct",
        type=float,
        default=None,
        help="Optional override. Default uses the same live RiskConfig/HORIZON_PROFILES sizing as the trader loop.",
    )
    parser.add_argument(
        "--max-trades-per-month",
        type=int,
        default=live_risk.max_trades_per_month,
        help="0 disables the monthly trade cap, matching live default.",
    )
    parser.add_argument("--max-trades-per-day", type=int, default=None)
    parser.add_argument("--spread", type=float, default=0.47, help="Legacy fixed spread used only with --legacy-fixed-spread.")
    parser.add_argument(
        "--legacy-fixed-spread",
        action="store_true",
        help="Disable calibrated cost model and use old fixed-spread execution for comparison.",
    )
    parser.add_argument("--min-adx", type=float, default=24.0)
    parser.add_argument("--horizon", choices=[item.value for item in TradingHorizon], default=TradingHorizon.DAY.value)
    parser.add_argument("--combined", action="store_true", help="Run SHORT/DAY/LONG as one shared GOLD portfolio.")
    parser.add_argument("--walk-forward", action="store_true", help="Run train/validation/forward combined reports.")
    parser.add_argument("--walk-forward-output", default="artifacts/walk_forward_report.json")
    parser.add_argument(
        "--enabled-horizons",
        default="LONG,DAY,SHORT",
        help="Comma-separated horizons for combined/walk-forward runs, e.g. LONG or LONG,DAY.",
    )
    args = parser.parse_args()
    enabled_horizons = {TradingHorizon(item.strip().upper()) for item in args.enabled_horizons.split(",") if item.strip()}

    if args.walk_forward:
        reports = run_walk_forward_combined(
            price_path=args.prices,
            fundamentals_path=args.fundamentals,
            political_path=args.politics,
            calendar_path=args.calendar,
            global_max_trades_per_day=(
                args.max_trades_per_day if args.max_trades_per_day is not None else live_risk.max_trades_per_day
            ),
            global_max_trades_per_month=args.max_trades_per_month,
            spread=args.spread,
            use_realistic_costs=not args.legacy_fixed_spread,
            enabled_horizons=enabled_horizons,
        )
        save_walk_forward_report(reports, args.walk_forward_output)
        for name, report in reports.items():
            print(
                f"{name}: trades={report.trade_count} return_pct={report.return_pct} "
                f"max_dd_pct={report.max_drawdown_pct} expectancy_r={report.expectancy_r} "
                f"horizons={report.horizon_trade_counts} costs={report.realized_costs_breakdown}"
            )
        print(f"walk_forward={args.walk_forward_output}")
        return

    if args.combined:
        report, trades = run_combined_backtest(
            price_path=args.prices,
            fundamentals_path=args.fundamentals,
            political_path=args.politics,
            calendar_path=args.calendar,
            global_max_trades_per_day=(
                args.max_trades_per_day if args.max_trades_per_day is not None else live_risk.max_trades_per_day
            ),
            global_max_trades_per_month=args.max_trades_per_month,
            spread=args.spread,
            use_realistic_costs=not args.legacy_fixed_spread,
            enabled_horizons=enabled_horizons,
        )
    else:
        patch = {
            "max_trades_per_month": args.max_trades_per_month,
            "spread": args.spread,
            "min_adx": args.min_adx,
            "use_realistic_costs": not args.legacy_fixed_spread,
        }
        if args.risk_per_trade_pct is not None:
            patch["risk_per_trade_pct"] = args.risk_per_trade_pct
        horizon_config = replace(BacktestConfig.for_horizon(TradingHorizon(args.horizon)), **patch)
        if args.max_trades_per_day is not None:
            horizon_config = replace(horizon_config, max_trades_per_day=args.max_trades_per_day)
        report, trades = run_backtest(
            price_path=args.prices,
            fundamentals_path=args.fundamentals,
            political_path=args.politics,
            calendar_path=args.calendar,
            config=horizon_config,
        )
    save_backtest_outputs(report, trades, report_path=args.report_output, trades_path=args.trades_output)
    print(
        f"trades={report.trade_count} return_pct={report.return_pct} "
        f"max_dd_pct={report.max_drawdown_pct} winrate={report.winrate_pct} "
        f"expectancy_r={report.expectancy_r} avg_trades_month={report.average_trades_per_month} "
        f"horizons={report.horizon_trade_counts} costs={report.realized_costs_breakdown}"
    )
    print(f"report={args.report_output}")
    print(f"trades_csv={args.trades_output}")


if __name__ == "__main__":
    main()
