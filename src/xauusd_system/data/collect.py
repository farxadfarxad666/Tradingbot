from __future__ import annotations

import argparse

from xauusd_system.data.collector import MT5DataCollector, TIMEFRAMES
from xauusd_system.data.bls_collector import BlsDataCollector
from xauusd_system.data.company_risk_collector import CompanyRiskCollector
from xauusd_system.data.economic_calendar import EconomicCalendar
from xauusd_system.data.external_calendar_collector import ExternalEconomicCalendarCollector
from xauusd_system.data.fundamental_collector import FundamentalDataCollector
from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector
from xauusd_system.data.live_source import LiveDataSource
from xauusd_system.data.mt5_calendar_bridge import MT5CalendarBridge, default_mt5_common_calendar_path
from xauusd_system.data.political_collector import PoliticalDataCollector
from xauusd_system.data.political_news_collector import PoliticalNewsCollector
from xauusd_system.data.store import MarketDataStore
from xauusd_system.env import load_env_file


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Collect market data for the XAUUSD system.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    mt5_prices = subparsers.add_parser("mt5-prices", help="Export MT5 candles to CSV.")
    mt5_prices.add_argument("--timeframe", default="M15", choices=sorted(TIMEFRAMES))
    mt5_prices.add_argument("--from-date", default="2021-04-27")
    mt5_prices.add_argument("--to-date", default="2026-04-27")
    mt5_prices.add_argument("--output", default="data/raw/xauusd_prices.csv")

    fundamentals = subparsers.add_parser("fundamentals", help="Collect free fundamental data to CSV.")
    fundamentals.add_argument("--from-date", default="2021-04-27")
    fundamentals.add_argument("--to-date", default="2026-04-27")
    fundamentals.add_argument("--output", default="data/raw/fundamentals.csv")

    fred_check = subparsers.add_parser("fred-check", help="Check FRED_API_KEY connectivity.")

    politics = subparsers.add_parser("political", help="Collect political/geopolitical data to CSV.")
    politics.add_argument("--from-date", default="2021-04-27")
    politics.add_argument("--to-date", default="2026-04-27")
    politics.add_argument("--output", default="data/raw/political.csv")
    politics.add_argument("--no-gdelt", action="store_true", help="Disable recent GDELT enrichment.")
    politics.add_argument("--gdelt-historical", action="store_true", help="Enable slower monthly historical GDELT scoring.")
    politics.add_argument("--no-news", action="store_true", help="Disable live political/news enrichment.")

    political_news = subparsers.add_parser("political-news", help="Collect live political/news headlines to CSV.")
    political_news.add_argument("--output", default="data/raw/political_news.csv")
    political_news.add_argument("--no-gdelt", action="store_true", help="Disable GDELT article enrichment.")
    political_news.add_argument("--max-items-per-source", type=int, default=25)

    all_data = subparsers.add_parser("all", help="Collect MT5 prices, fundamentals, and political data.")
    all_data.add_argument("--timeframe", default="M15", choices=sorted(TIMEFRAMES))
    all_data.add_argument("--from-date", default="2021-04-27")
    all_data.add_argument("--to-date", default="2026-04-27")
    all_data.add_argument("--prices-output", default="data/raw/xauusd_prices.csv")
    all_data.add_argument("--fundamentals-output", default="data/raw/fundamentals.csv")
    all_data.add_argument("--political-output", default="data/raw/political.csv")

    live = subparsers.add_parser("live-snapshot", help="Read current MT5 + latest fundamental/political snapshot.")
    live.add_argument("--symbol", default=None)

    calendar = subparsers.add_parser("calendar-upcoming", help="Show upcoming economic calendar events.")
    calendar.add_argument("--hours", type=int, default=48)
    calendar.add_argument("--currency", default="USD")
    calendar.add_argument("--impact", default="HIGH", choices=["LOW", "MEDIUM", "HIGH"])

    fred_calendar = subparsers.add_parser("fred-calendar", help="Collect FRED future/historical release calendar.")
    fred_calendar.add_argument("--from-date", default="2021-04-27")
    fred_calendar.add_argument("--to-date", default="2026-12-31")
    fred_calendar.add_argument("--output", default="data/raw/economic_calendar.csv")

    external_calendar = subparsers.add_parser("external-calendar", help="Collect richer calendar from TE/FMP if keys exist.")
    external_calendar.add_argument("--from-date", default="2026-04-27")
    external_calendar.add_argument("--to-date", default="2026-12-31")
    external_calendar.add_argument("--output", default="data/raw/economic_calendar.csv")

    mt5_calendar = subparsers.add_parser("mt5-calendar", help="Import MT5 built-in calendar export into CSV/SQLite.")
    mt5_calendar.add_argument("--source", default=None)
    mt5_calendar.add_argument("--output", default="data/raw/economic_calendar.csv")
    mt5_calendar.add_argument("--currency", default="USD")
    mt5_calendar.add_argument("--impact", default="LOW", choices=["LOW", "MEDIUM", "HIGH"])

    mt5_calendar_path = subparsers.add_parser("mt5-calendar-path", help="Show expected MT5 common calendar export path.")

    bls = subparsers.add_parser("bls-labor", help="Read latest BLS labor deltas.")

    company_risk = subparsers.add_parser("company-risk", help="Read recent SEC/SP500 filing risk proxy.")
    company_risk.add_argument("--lookback-days", type=int, default=7)

    db_import = subparsers.add_parser("db-import", help="Import raw CSV files into SQLite market DB.")

    db_counts = subparsers.add_parser("db-counts", help="Show SQLite market DB row counts.")

    refresh_live = subparsers.add_parser("refresh-live", help="Refresh FRED-backed fundamentals and political CSV.")
    refresh_live.add_argument("--from-date", default="2021-04-27")
    refresh_live.add_argument("--to-date", default="2026-04-27")

    args = parser.parse_args()
    if args.command == "mt5-prices":
        result = MT5DataCollector().collect_candles(
            timeframe=args.timeframe,
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.output,
        )
        print(
            f"source={result.source} symbol={result.symbol} timeframe={result.timeframe} "
            f"rows={result.rows} output={result.output}"
        )
    elif args.command == "fundamentals":
        rows = FundamentalDataCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.output,
        )
        print(f"source=fundamentals rows={rows} output={args.output}")
    elif args.command == "fred-check":
        ok, message = FundamentalDataCollector().check_fred()
        print(message)
        raise SystemExit(0 if ok else 1)
    elif args.command == "political":
        rows = PoliticalDataCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.output,
            include_gdelt_recent=not args.no_gdelt,
            include_gdelt_historical=args.gdelt_historical,
            include_news=not args.no_news,
        )
        print(f"source=political rows={rows} output={args.output}")
    elif args.command == "political-news":
        rows = PoliticalNewsCollector().collect(
            output=args.output,
            include_gdelt=not args.no_gdelt,
            max_items_per_source=args.max_items_per_source,
        )
        print(f"source=political-news rows={rows} output={args.output}")
    elif args.command == "all":
        price_result = MT5DataCollector().collect_candles(
            timeframe=args.timeframe,
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.prices_output,
        )
        fundamental_rows = FundamentalDataCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.fundamentals_output,
        )
        political_rows = PoliticalDataCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.political_output,
        )
        calendar_rows = FredReleaseCalendarCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output="data/raw/economic_calendar.csv",
        )
        print(
            f"prices_rows={price_result.rows} fundamentals_rows={fundamental_rows} "
            f"political_rows={political_rows} calendar_rows={calendar_rows}"
        )
    elif args.command == "live-snapshot":
        snapshot = LiveDataSource().snapshot(symbol=args.symbol)
        print(f"symbol={snapshot.symbol}")
        print(f"bid={snapshot.tick.bid} ask={snapshot.tick.ask} spread={snapshot.tick.spread}")
        print(
            "macro="
            f"dxy={snapshot.macro.dxy_trend} us10y={snapshot.macro.us10y_trend} "
            f"real_yield={snapshot.macro.real_yield_trend} fed={snapshot.macro.fed_bias} "
            f"inflation={snapshot.macro.inflation_surprise} jobs={snapshot.macro.jobs_surprise}"
        )
        print(
            "political="
            f"regime={snapshot.political.regime.value} "
            f"safe_haven={snapshot.political.safe_haven_pressure} "
            f"note={snapshot.political.manual_note}"
        )
    elif args.command == "refresh-live":
        fundamental_rows = FundamentalDataCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output="data/raw/fundamentals.csv",
        )
        political_rows = PoliticalDataCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output="data/raw/political.csv",
        )
        print(f"fundamentals_rows={fundamental_rows} political_rows={political_rows}")
    elif args.command == "calendar-upcoming":
        events = EconomicCalendar().upcoming(
            hours=args.hours,
            currency=args.currency,
            min_impact=args.impact,
        )
        for event in events:
            print(
                f"{event.time.isoformat()} {event.currency} {event.impact} "
                f"{event.event} forecast={event.forecast} previous={event.previous} actual={event.actual}"
            )
    elif args.command == "fred-calendar":
        rows = FredReleaseCalendarCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.output,
        )
        print(f"source=fred-release-calendar rows={rows} output={args.output}")
    elif args.command == "external-calendar":
        rows = ExternalEconomicCalendarCollector().collect(
            from_date=args.from_date,
            to_date=args.to_date,
            output=args.output,
        )
        if rows:
            print(f"source=external-economic-calendar rows={rows} output={args.output}")
        else:
            print("source=external-economic-calendar rows=0 missing TRADING_ECONOMICS_KEY/FMP_API_KEY or no data")
    elif args.command == "mt5-calendar":
        bridge = MT5CalendarBridge(source_path=args.source, output_path=args.output)
        rows = bridge.import_export(currency=args.currency, min_impact=args.impact)
        print(f"source=mt5-calendar rows={rows} input={bridge.source_path} output={args.output}")
    elif args.command == "mt5-calendar-path":
        print(default_mt5_common_calendar_path())
    elif args.command == "bls-labor":
        snapshot = BlsDataCollector().latest_labor_snapshot()
        print(snapshot)
    elif args.command == "company-risk":
        score, notes = CompanyRiskCollector().recent_sp500_risk_score(args.lookback_days)
        print(f"score={score} notes={notes}")
    elif args.command == "db-import":
        print(MarketDataStore().import_all_raw())
    elif args.command == "db-counts":
        print(MarketDataStore().counts())


if __name__ == "__main__":
    main()
