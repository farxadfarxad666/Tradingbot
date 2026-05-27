from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from xauusd_system.config import AppConfig
from xauusd_system.data.collector import MT5DataCollector
from xauusd_system.data.economic_calendar import EconomicCalendar
from xauusd_system.data.store import MarketDataStore
from xauusd_system.models import MacroState, MarketSnapshot, PoliticalRegime, PoliticalState
from xauusd_system.research.dataset import FundamentalRow, PoliticalRow, load_fundamental_csv, load_political_csv


class LiveDataSource:
    """Build a current market snapshot from all three live data directions.

    Technical:
        XM MT5 live tick and recent M5/M15/H1 candles.
    Fundamental:
        Latest row from data/raw/fundamentals.csv, refreshed by collectors.
    Political:
        Latest row from data/raw/political.csv, refreshed by collectors.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        fundamentals_path: str | Path = "data/raw/fundamentals.csv",
        political_path: str | Path = "data/raw/political.csv",
        calendar_path: str | Path = "data/raw/economic_calendar.csv",
    ) -> None:
        self.config = config or AppConfig()
        self.fundamentals_path = Path(fundamentals_path)
        self.political_path = Path(political_path)
        self.calendar = EconomicCalendar(calendar_path)
        self.store = MarketDataStore() if MarketDataStore.central_configured() else None

    def snapshot(self, symbol: str | None = None) -> MarketSnapshot:
        base = MT5DataCollector(self.config).live_snapshot(symbol=symbol)
        macro = self._latest_macro()
        # Inject live DXY trend from MT5. The CSV-backed macro path
        # historically hardcoded dxy_trend=0.0 because FRED doesn't ship
        # DXY directly, so CorrelationVetoAgent and the AI macro agents
        # always saw zero. Live MT5 fetch is real-time and broker-aligned.
        live_dxy, dxy_source = self._live_dxy_trend()
        if live_dxy is None:
            macro = replace(macro, dxy_source=dxy_source)
        else:
            macro = replace(macro, dxy_trend=live_dxy, dxy_source=dxy_source)
        return MarketSnapshot(
            symbol=base.symbol,
            tick=base.tick,
            candles_m5=base.candles_m5,
            candles_m15=base.candles_m15,
            candles_h1=base.candles_h1,
            candles_h4=getattr(base, "candles_h4", []),
            candles_d1=getattr(base, "candles_d1", []),
            macro=macro,
            political=self._latest_political(),
        )

    def _live_dxy_trend(self) -> tuple[float | None, str]:
        try:
            from xauusd_system.mt5_connector import MT5Connector
            connector = MT5Connector(self.config.symbol.symbol_candidates)
            try:
                connector.connect()
                return float(connector.dxy_trend()), "mt5"
            finally:
                connector.shutdown()
        except Exception:
            return None, "missing"

    def _latest_macro(self) -> MacroState:
        latest = self._latest_fundamental_row()
        if latest is not None:
            event_now, event_soon = self.calendar.blackout_flags()
            return MacroState(
                dxy_trend=latest.dxy_trend,
                dxy_source="fundamentals",
                us10y_trend=latest.us10y_trend,
                real_yield_trend=latest.real_yield_trend,
                fed_bias=latest.fed_bias,
                inflation_surprise=latest.inflation_surprise,
                jobs_surprise=latest.jobs_surprise,
                high_impact_event_now=event_now,
                high_impact_event_soon=event_soon,
            )
        return MacroState()

    def _latest_fundamental_row(self) -> FundamentalRow | None:
        if self.store is not None:
            row = self.store.latest_fundamental()
            if row:
                return FundamentalRow(
                    time=datetime.fromisoformat(str(row["time"]).replace("Z", "+00:00")),
                    dxy_trend=float(row.get("dxy_trend") or 0.0),
                    us10y_trend=float(row.get("us10y_trend") or 0.0),
                    real_yield_trend=float(row.get("real_yield_trend") or 0.0),
                    fed_bias=float(row.get("fed_bias") or 0.0),
                    inflation_surprise=float(row.get("inflation_surprise") or 0.0),
                    jobs_surprise=float(row.get("jobs_surprise") or 0.0),
                )
        if not self.fundamentals_path.exists():
            return None
        rows = load_fundamental_csv(self.fundamentals_path)
        if not rows:
            return None
        return rows[-1]

    def _latest_political(self) -> PoliticalState:
        if self.store is not None:
            rows = [
                PoliticalRow(
                    time=datetime.fromisoformat(str(row["time"]).replace("Z", "+00:00")),
                    regime=PoliticalRegime(str(row.get("regime") or "NORMAL")),
                    safe_haven_pressure=float(row.get("safe_haven_pressure") or 0.0),
                    note=str(row.get("note") or ""),
                )
                for row in self.store.political_rows()
            ]
            if rows:
                return decayed_political_state(rows, now=datetime.now(timezone.utc))
        if not self.political_path.exists():
            return PoliticalState()
        rows = load_political_csv(self.political_path)
        if not rows:
            return PoliticalState()
        current = datetime.now(timezone.utc)
        return decayed_political_state(rows, now=current)


def decayed_political_state(
    rows: list[PoliticalRow],
    *,
    now: datetime | None = None,
    lookback_hours: int = 48,
    half_life_hours: float = 6.0,
) -> PoliticalState:
    current = now or datetime.now(timezone.utc)
    recent = [row for row in rows if timedelta(0) <= current - row.time <= timedelta(hours=lookback_hours)]
    if not recent:
        return PoliticalState(manual_note="political risk decayed: no fresh market-moving headline")

    best_row: PoliticalRow | None = None
    best_pressure = 0.0
    best_age_hours = 0.0
    confirming_events = 0
    for row in recent:
        age_hours = max((current - row.time).total_seconds() / 3600.0, 0.0)
        decayed_pressure = row.safe_haven_pressure * (0.5 ** (age_hours / half_life_hours))
        if age_hours <= 24 and abs(row.safe_haven_pressure) >= 0.35:
            confirming_events += 1
        if abs(decayed_pressure) > abs(best_pressure):
            best_row = row
            best_pressure = decayed_pressure
            best_age_hours = age_hours

    if best_row is None:
        return PoliticalState(manual_note="political risk decayed: no usable headline")

    if confirming_events >= 3 and abs(best_row.safe_haven_pressure) >= 0.35 and best_pressure:
        direction = 1.0 if best_pressure > 0 else -1.0
        cluster_boost = min(0.10 * (confirming_events - 1), 0.35)
        best_pressure = direction * min(abs(best_pressure) + cluster_boost, 1.0)

    pressure = round(best_pressure, 3)
    regime = _regime_from_pressure(pressure)
    if best_row.regime == PoliticalRegime.EXTREME and best_age_hours <= 2:
        regime = PoliticalRegime.EXTREME
    note = (
        f"decayed political risk age={best_age_hours:.1f}h "
        f"raw={best_row.safe_haven_pressure:.3f} confirmations_24h={confirming_events}: {best_row.note}"
    )
    return PoliticalState(regime=regime, safe_haven_pressure=pressure, manual_note=note)


def _regime_from_pressure(pressure: float) -> PoliticalRegime:
    absolute = abs(pressure)
    if absolute >= 0.7:
        return PoliticalRegime.HIGH
    if absolute >= 0.35:
        return PoliticalRegime.CAUTION
    return PoliticalRegime.NORMAL
