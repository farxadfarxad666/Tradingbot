from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.data.fred_release_calendar import FredReleaseCalendarCollector
from xauusd_system.data.fundamental_collector import FundamentalDataCollector
from xauusd_system.data.live_source import LiveDataSource
from xauusd_system.data.mt5_calendar_bridge import MT5CalendarBridge
from xauusd_system.data.collector import MT5DataCollector
from xauusd_system.data.political_collector import PoliticalDataCollector
from xauusd_system.data.political_news_collector import PoliticalNewsCollector
from xauusd_system.data.store import MarketDataStore
from xauusd_system.env import load_env_file


@dataclass
class MonitorSchedule:
    tick_seconds: int = 30
    prices_seconds: int = 86400
    fundamentals_seconds: int = 3600
    political_seconds: int = 1800
    political_news_seconds: int = 900
    calendar_seconds: int = 300
    db_import_seconds: int = 300


@dataclass
class JobStatus:
    name: str
    last_run: str | None = None
    ok: bool = False
    rows: int | None = None
    message: str = "not run"


@dataclass
class MonitorStatus:
    updated_at: str
    schedule: dict[str, int]
    jobs: dict[str, JobStatus] = field(default_factory=dict)
    db_counts: dict[str, int] = field(default_factory=dict)


class DataMonitor:
    def __init__(
        self,
        schedule: MonitorSchedule | None = None,
        *,
        status_path: str | Path = "data/runtime/data_monitor_status.json",
    ) -> None:
        self.schedule = schedule or MonitorSchedule()
        self.status_path = Path(status_path)
        self.last_run: dict[str, float] = {}
        self.jobs: dict[str, JobStatus] = {}

    def run(self, *, from_date: str, to_date: str, symbol: str = "GOLD") -> None:
        print("monitor=started")
        self._write_status()
        while True:
            now = time.time()
            self._refresh_if_due(now, from_date, to_date)
            self._print_live_snapshot(symbol)
            time.sleep(self.schedule.tick_seconds)

    def run_once(self, *, from_date: str, to_date: str, symbol: str = "GOLD") -> None:
        now = time.time()
        self._refresh_if_due(now, from_date, to_date, force=True)
        self._print_live_snapshot(symbol)

    def _refresh_if_due(self, now: float, from_date: str, to_date: str, force: bool = False) -> None:
        updated_raw = False
        updated_raw |= self._run_due(
            "prices",
            now,
            self.schedule.prices_seconds,
            force,
            lambda: self._refresh_prices(from_date),
        )
        updated_raw |= self._run_due(
            "fundamentals",
            now,
            self.schedule.fundamentals_seconds,
            force,
            lambda: self._safe_csv_refresh(
                "data/raw/fundamentals.csv",
                lambda output: FundamentalDataCollector().collect(
                    from_date=from_date,
                    to_date=to_date,
                    output=output,
                ),
                attempts=2,
            ),
        )
        updated_raw |= self._run_due(
            "political_news",
            now,
            self.schedule.political_news_seconds,
            force,
            lambda: self._safe_csv_refresh(
                "data/raw/political_news.csv",
                lambda output: PoliticalNewsCollector().collect(output=output),
                attempts=2,
            ),
        )
        updated_raw |= self._run_due(
            "political",
            now,
            self.schedule.political_seconds,
            force,
            lambda: self._safe_csv_refresh(
                "data/raw/political.csv",
                lambda output: PoliticalDataCollector().collect(
                    from_date=from_date,
                    to_date=to_date,
                    output=output,
                ),
                attempts=2,
            ),
        )
        updated_raw |= self._run_due(
            "calendar",
            now,
            self.schedule.calendar_seconds,
            force,
            lambda: self._refresh_calendar(from_date, to_date),
        )

        if updated_raw or self._is_due("db_import", now, self.schedule.db_import_seconds, force):
            self._run_job("db_import", now, lambda: MarketDataStore().import_all_raw())
        self._write_status()

    def _run_due(
        self,
        name: str,
        now: float,
        interval_seconds: int,
        force: bool,
        action,
    ) -> bool:
        if not self._is_due(name, now, interval_seconds, force):
            return False
        return self._run_job(name, now, action)

    def _is_due(self, name: str, now: float, interval_seconds: int, force: bool) -> bool:
        return force or now - self.last_run.get(name, 0.0) >= interval_seconds

    def _run_job(self, name: str, now: float, action) -> bool:
        try:
            result = action()
        except Exception as exc:
            self.last_run[name] = now
            self.jobs[name] = JobStatus(
                name=name,
                last_run=_utc_now(),
                ok=False,
                message=f"{type(exc).__name__}: {exc}",
            )
            print(f"monitor={name} status=error error={type(exc).__name__}: {exc}")
            return False

        self.last_run[name] = now
        rows, message = _result_summary(result)
        self.jobs[name] = JobStatus(
            name=name,
            last_run=_utc_now(),
            ok=True,
            rows=rows,
            message=message,
        )
        print(f"monitor={name} status=ok {message}")
        return True

    @staticmethod
    def _refresh_prices(from_date: str) -> tuple[int, str]:
        target = Path("data/raw/xauusd_prices.csv")
        temp = target.with_name(f"{target.stem}.monitor.tmp{target.suffix}")
        if temp.exists():
            temp.unlink()
        start = _latest_csv_time(target) or f"{from_date}T00:00:00+00:00"
        start_day = datetime.fromisoformat(start.replace("Z", "+00:00")).date().isoformat()
        end_day = (date.today() + timedelta(days=1)).isoformat()
        result = MT5DataCollector().collect_candles(
            timeframe="M15",
            from_date=start_day,
            to_date=end_day,
            output=temp,
        )
        merged_rows, added_rows = _merge_csv_by_time(target, temp)
        if temp.exists():
            temp.unlink()
        return merged_rows, f"updated={target} added_rows={added_rows} source_rows={result.rows} from={start_day} to={end_day}"

    @staticmethod
    def _refresh_calendar(from_date: str, to_date: str) -> tuple[int, str]:
        rows = MT5CalendarBridge(output_path="data/raw/economic_calendar.csv").import_export(
            currency="USD",
            min_impact="MEDIUM",
        )
        if rows:
            return rows, "source=mt5-calendar"
        rows = FredReleaseCalendarCollector().collect(
            from_date=from_date,
            to_date=to_date,
            output="data/raw/economic_calendar.csv",
        )
        return rows, "source=fred-calendar"

    @staticmethod
    def _safe_csv_refresh(path: str | Path, collect_action, *, attempts: int = 1) -> tuple[int, str]:
        target = Path(path)
        existing_rows = _csv_rows(target)
        temp = target.with_name(f"{target.stem}.monitor.tmp{target.suffix}")
        if temp.exists():
            temp.unlink()
        rows = 0
        for attempt in range(1, attempts + 1):
            if temp.exists():
                temp.unlink()
            if target.exists():
                shutil.copy2(target, temp)
            rows = int(collect_action(temp) or 0)
            if rows:
                break
            if attempt < attempts:
                time.sleep(2)
        if existing_rows and rows < max(1, int(existing_rows * 0.75)):
            if temp.exists():
                temp.unlink()
            return existing_rows, f"preserved={target} attempted_rows={rows} attempts={attempts}"
        if temp.exists():
            temp.replace(target)
        return rows, f"updated={target} attempts={attempts}"

    def _write_status(self) -> None:
        try:
            counts = MarketDataStore().counts()
        except Exception:
            counts = {}
        status = MonitorStatus(
            updated_at=_utc_now(),
            schedule=asdict(self.schedule),
            jobs=self.jobs,
            db_counts=counts,
        )
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": status.updated_at,
            "schedule": status.schedule,
            "jobs": {name: asdict(job) for name, job in status.jobs.items()},
            "db_counts": status.db_counts,
        }
        self.status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def _print_live_snapshot(symbol: str) -> None:
        try:
            snapshot = LiveDataSource().snapshot(symbol=symbol)
        except Exception as exc:
            print(f"monitor=tick status=error error={type(exc).__name__}: {exc}")
            return
        print(
            f"monitor=tick time={datetime.now(timezone.utc).isoformat()} "
            f"symbol={snapshot.symbol} bid={snapshot.tick.bid} ask={snapshot.tick.ask} "
            f"spread={snapshot.tick.spread:.2f} "
            f"event_now={snapshot.macro.high_impact_event_now} "
            f"event_soon={snapshot.macro.high_impact_event_soon} "
            f"political={snapshot.political.regime.value}"
        )


def main() -> None:
    load_env_file()
    parser = argparse.ArgumentParser(description="Continuously monitor MT5, FRED, and political data.")
    parser.add_argument("--from-date", default="2021-04-27")
    parser.add_argument("--to-date", default=None)
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--tick-seconds", type=int, default=30)
    parser.add_argument("--prices-seconds", type=int, default=86400)
    parser.add_argument("--fundamentals-seconds", type=int, default=3600)
    parser.add_argument("--political-seconds", type=int, default=1800)
    parser.add_argument("--political-news-seconds", type=int, default=900)
    parser.add_argument("--calendar-seconds", type=int, default=300)
    parser.add_argument("--db-import-seconds", type=int, default=300)
    parser.add_argument("--status-path", default="data/runtime/data_monitor_status.json")
    args = parser.parse_args()

    monitor = DataMonitor(
        MonitorSchedule(
            tick_seconds=args.tick_seconds,
            prices_seconds=args.prices_seconds,
            fundamentals_seconds=args.fundamentals_seconds,
            political_seconds=args.political_seconds,
            political_news_seconds=args.political_news_seconds,
            calendar_seconds=args.calendar_seconds,
            db_import_seconds=args.db_import_seconds,
        ),
        status_path=args.status_path,
    )
    to_date = args.to_date or date.today().isoformat()
    if args.once:
        monitor.run_once(from_date=args.from_date, to_date=to_date, symbol=args.symbol)
    else:
        monitor.run(from_date=args.from_date, to_date=to_date, symbol=args.symbol)


def _result_summary(result) -> tuple[int | None, str]:
    if isinstance(result, tuple) and result and isinstance(result[0], int):
        rows = result[0]
        suffix = " ".join(str(item) for item in result[1:])
        return rows, f"rows={rows} {suffix}".strip()
    if isinstance(result, int):
        return result, f"rows={result}"
    if isinstance(result, dict):
        rows = sum(int(value) for value in result.values() if isinstance(value, int))
        return rows, f"counts={result}"
    return None, f"result={result}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)


def _latest_csv_time(path: Path) -> str | None:
    if not path.exists():
        return None
    import csv

    latest: str | None = None
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = row.get("time")
            if value:
                latest = value
    return latest


def _merge_csv_by_time(target: Path, update: Path) -> tuple[int, int]:
    import csv

    rows_by_time: dict[str, dict[str, str]] = {}
    existing_count = 0
    fieldnames: list[str] = []
    for path in [target, update]:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and not fieldnames:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                time_value = row.get("time")
                if not time_value:
                    continue
                if path == target:
                    existing_count += 1
                rows_by_time[time_value] = row
    if not fieldnames:
        fieldnames = ["time", "open", "high", "low", "close", "tick_volume"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for time_value in sorted(rows_by_time):
            writer.writerow(rows_by_time[time_value])
    return len(rows_by_time), max(len(rows_by_time) - existing_count, 0)


if __name__ == "__main__":
    main()
