from __future__ import annotations

import csv
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from xauusd_system.config import AppConfig
from xauusd_system.models import Candle, PoliticalRegime, TradingHorizon
from xauusd_system.research.dataset import (
    PoliticalRow,
    load_fundamental_csv,
    load_political_csv,
    load_price_csv,
)
from xauusd_system.research.features import FeatureCache, build_feature_cache, build_feature_row


_LIVE_APP_CONFIG = AppConfig()
_LIVE_RISK_CONFIG = _LIVE_APP_CONFIG.risk


@dataclass(frozen=True)
class BacktestConfig:
    horizon: TradingHorizon = TradingHorizon.DAY
    initial_balance: float = 10_000.0
    risk_per_trade_pct: float = _LIVE_RISK_CONFIG.risk_per_trade_pct
    position_risk_budget_pcts: tuple[float, ...] = _LIVE_RISK_CONFIG.position_risk_budget_pcts
    max_total_open_risk_pct: float = _LIVE_RISK_CONFIG.max_total_open_risk_pct
    max_lot_size: float = _LIVE_RISK_CONFIG.max_lot_size
    max_trades_per_month: int = _LIVE_RISK_CONFIG.max_trades_per_month
    max_trades_per_day: int = _LIVE_RISK_CONFIG.max_trades_per_day
    max_open_positions: int = _LIVE_RISK_CONFIG.max_open_positions
    min_adx: float = 24.0
    min_ema_gap: float = 0.001
    max_political_pressure: float = 0.7
    atr_stop_multiplier: float = 1.5
    take_profit_r_multiple: float = 1.8
    min_stop: float = 1.5
    spread: float = 0.47
    news_before_minutes: int = 60
    news_after_minutes: int = 30
    cooldown_bars: int = 16

    @staticmethod
    def for_horizon(horizon: TradingHorizon) -> "BacktestConfig":
        live_risk, _ = _LIVE_APP_CONFIG.risk.for_horizon(horizon.value, _LIVE_APP_CONFIG.symbol)
        if horizon == TradingHorizon.SHORT:
            return BacktestConfig(
                horizon=horizon,
                risk_per_trade_pct=live_risk.risk_per_trade_pct,
                position_risk_budget_pcts=live_risk.position_risk_budget_pcts,
                max_total_open_risk_pct=live_risk.max_total_open_risk_pct,
                max_lot_size=live_risk.max_lot_size,
                max_trades_per_month=live_risk.max_trades_per_month,
                max_trades_per_day=live_risk.max_trades_per_day,
                max_open_positions=live_risk.max_open_positions,
                atr_stop_multiplier=live_risk.atr_stop_multiplier,
                take_profit_r_multiple=live_risk.take_profit_r_multiple,
                min_adx=28.0,
                min_ema_gap=0.0015,
                cooldown_bars=8,
            )
        if horizon == TradingHorizon.LONG:
            return BacktestConfig(
                horizon=horizon,
                risk_per_trade_pct=live_risk.risk_per_trade_pct,
                position_risk_budget_pcts=live_risk.position_risk_budget_pcts,
                max_total_open_risk_pct=live_risk.max_total_open_risk_pct,
                max_lot_size=live_risk.max_lot_size,
                max_trades_per_month=live_risk.max_trades_per_month,
                max_trades_per_day=live_risk.max_trades_per_day,
                max_open_positions=live_risk.max_open_positions,
                atr_stop_multiplier=live_risk.atr_stop_multiplier,
                take_profit_r_multiple=live_risk.take_profit_r_multiple,
                min_adx=26.0,
                min_ema_gap=0.002,
                cooldown_bars=64,
            )
        return BacktestConfig(
            horizon=horizon,
            risk_per_trade_pct=live_risk.risk_per_trade_pct,
            position_risk_budget_pcts=live_risk.position_risk_budget_pcts,
            max_total_open_risk_pct=live_risk.max_total_open_risk_pct,
            max_lot_size=live_risk.max_lot_size,
            max_trades_per_month=live_risk.max_trades_per_month,
            max_trades_per_day=live_risk.max_trades_per_day,
            max_open_positions=live_risk.max_open_positions,
            atr_stop_multiplier=live_risk.atr_stop_multiplier,
            take_profit_r_multiple=live_risk.take_profit_r_multiple,
        )


@dataclass(frozen=True)
class BacktestTrade:
    entry_time: str
    exit_time: str
    action: str
    horizon: str
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    lot_size: float
    pnl: float
    r_multiple: float
    exit_reason: str


@dataclass(frozen=True)
class BacktestReport:
    start_balance: float
    end_balance: float
    net_pnl: float
    return_pct: float
    max_drawdown_pct: float
    trade_count: int
    winning_trades: int
    losing_trades: int
    winrate_pct: float
    expectancy_r: float
    average_trades_per_month: float
    monthly_trade_counts: dict[str, int]
    horizon_trade_counts: dict[str, int]
    blocked_counts: dict[str, int]
    notes: list[str]


@dataclass
class _OpenTrade:
    entry_index: int
    action: str
    horizon: TradingHorizon
    entry_price: float
    stop_loss: float
    take_profit: float
    lot_size: float
    risk_amount: float


def run_backtest(
    *,
    price_path: str | Path,
    fundamentals_path: str | Path | None = None,
    political_path: str | Path | None = None,
    calendar_path: str | Path | None = None,
    config: BacktestConfig | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
) -> tuple[BacktestReport, list[BacktestTrade]]:
    cfg = config or BacktestConfig()
    candles = _filter_candles(load_price_csv(price_path), from_date, to_date)
    if len(candles) < 250:
        return _build_report(cfg, cfg.initial_balance, 0.0, [], {}, {}), []
    fundamentals = load_fundamental_csv(fundamentals_path) if fundamentals_path and Path(fundamentals_path).exists() else []
    politics = load_political_csv(political_path) if political_path and Path(political_path).exists() else []
    news_times = _load_high_impact_times(calendar_path) if calendar_path and Path(calendar_path).exists() else []
    cache = build_feature_cache(candles)
    politics_times = [row.time for row in politics]

    balance = cfg.initial_balance
    peak_balance = balance
    max_drawdown_pct = 0.0
    open_trade: _OpenTrade | None = None
    trades: list[BacktestTrade] = []
    monthly_counts: dict[str, int] = defaultdict(int)
    daily_counts: dict[str, int] = defaultdict(int)
    blocked: dict[str, int] = defaultdict(int)
    cooldown_until = 0

    for index in range(200, len(candles)):
        candle = candles[index]
        if open_trade is not None:
            closed = _check_exit(open_trade, candles[open_trade.entry_index], candle, cfg)
            if closed is not None:
                trade = closed
                balance += trade.pnl
                trades.append(trade)
                peak_balance = max(peak_balance, balance)
                if peak_balance:
                    max_drawdown_pct = max(max_drawdown_pct, ((peak_balance - balance) / peak_balance) * 100.0)
                open_trade = None
                cooldown_until = index + cfg.cooldown_bars
            continue

        if index < cooldown_until:
            blocked["cooldown"] += 1
            continue

        month_key = candle.time.strftime("%Y-%m")
        day_key = candle.time.strftime("%Y-%m-%d")
        if cfg.max_trades_per_month > 0 and monthly_counts[month_key] >= cfg.max_trades_per_month:
            blocked["monthly_trade_cap"] += 1
            continue
        if cfg.max_trades_per_day > 0 and daily_counts[day_key] >= cfg.max_trades_per_day:
            blocked["daily_trade_cap"] += 1
            continue
        if _in_news_blackout(candle.time, news_times, cfg):
            blocked["news_blackout"] += 1
            continue

        political = _latest_political(candle.time, politics, politics_times)
        if political and (
            political.safe_haven_pressure >= cfg.max_political_pressure
            or political.regime in {PoliticalRegime.HIGH, PoliticalRegime.EXTREME}
        ):
            blocked["political_veto"] += 1
            continue

        features = build_feature_row(candles, index, fundamentals, politics, cache)
        action, reason = _strict_signal(features, cfg)
        if action == "NO_TRADE":
            blocked[reason] += 1
            continue

        atr = cache.atr14[index]
        stop_distance = max(atr * cfg.atr_stop_multiplier, cfg.min_stop)
        lot_size, risk_amount = _size_trade(cfg, balance, stop_distance, open_positions=0)
        if lot_size <= 0:
            blocked["risk_budget_too_small"] += 1
            continue
        if action == "BUY":
            entry = candle.close + cfg.spread / 2.0
            stop = entry - stop_distance
            target = entry + stop_distance * cfg.take_profit_r_multiple
        else:
            entry = candle.close - cfg.spread / 2.0
            stop = entry + stop_distance
            target = entry - stop_distance * cfg.take_profit_r_multiple
        open_trade = _OpenTrade(
            entry_index=index,
            action=action,
            horizon=cfg.horizon,
            entry_price=entry,
            stop_loss=stop,
            take_profit=target,
            lot_size=lot_size,
            risk_amount=risk_amount,
        )
        monthly_counts[month_key] += 1
        daily_counts[day_key] += 1

    if open_trade is not None:
        final = candles[-1]
        trades.append(_force_close(open_trade, candles[open_trade.entry_index], final, cfg))
        balance += trades[-1].pnl

    report = _build_report(cfg, balance, max_drawdown_pct, trades, dict(monthly_counts), dict(blocked))
    return report, trades


def run_combined_backtest(
    *,
    price_path: str | Path,
    fundamentals_path: str | Path | None = None,
    political_path: str | Path | None = None,
    calendar_path: str | Path | None = None,
    global_max_trades_per_day: int = 5,
    global_max_trades_per_month: int = _LIVE_RISK_CONFIG.max_trades_per_month,
    initial_balance: float = 10_000.0,
    spread: float = 0.47,
    from_date: str | None = None,
    to_date: str | None = None,
    enabled_horizons: set[TradingHorizon] | None = None,
) -> tuple[BacktestReport, list[BacktestTrade]]:
    horizon_configs = [
        BacktestConfig.for_horizon(TradingHorizon.LONG),
        BacktestConfig.for_horizon(TradingHorizon.DAY),
        BacktestConfig.for_horizon(TradingHorizon.SHORT),
    ]
    if enabled_horizons:
        horizon_configs = [cfg for cfg in horizon_configs if cfg.horizon in enabled_horizons]
    if not horizon_configs:
        raise ValueError("enabled_horizons left no horizon configs to test")
    horizon_configs = [
        BacktestConfig(
            horizon=cfg.horizon,
            initial_balance=initial_balance,
            risk_per_trade_pct=cfg.risk_per_trade_pct,
            position_risk_budget_pcts=cfg.position_risk_budget_pcts,
            max_total_open_risk_pct=cfg.max_total_open_risk_pct,
            max_lot_size=cfg.max_lot_size,
            max_trades_per_month=global_max_trades_per_month,
            max_trades_per_day=cfg.max_trades_per_day,
            max_open_positions=cfg.max_open_positions,
            min_adx=cfg.min_adx,
            min_ema_gap=cfg.min_ema_gap,
            max_political_pressure=cfg.max_political_pressure,
            atr_stop_multiplier=cfg.atr_stop_multiplier,
            take_profit_r_multiple=cfg.take_profit_r_multiple,
            min_stop=cfg.min_stop,
            spread=spread,
            news_before_minutes=cfg.news_before_minutes,
            news_after_minutes=cfg.news_after_minutes,
            cooldown_bars=cfg.cooldown_bars,
        )
        for cfg in horizon_configs
    ]
    base_cfg = horizon_configs[0]
    candles = _filter_candles(load_price_csv(price_path), from_date, to_date)
    if len(candles) < 250:
        return _build_report(base_cfg, initial_balance, 0.0, [], {}, {"insufficient_data": 1}), []
    fundamentals = load_fundamental_csv(fundamentals_path) if fundamentals_path and Path(fundamentals_path).exists() else []
    politics = load_political_csv(political_path) if political_path and Path(political_path).exists() else []
    news_times = _load_high_impact_times(calendar_path) if calendar_path and Path(calendar_path).exists() else []
    cache = build_feature_cache(candles)
    politics_times = [row.time for row in politics]

    balance = initial_balance
    peak_balance = balance
    max_drawdown_pct = 0.0
    open_trade: _OpenTrade | None = None
    open_cfg: BacktestConfig | None = None
    trades: list[BacktestTrade] = []
    monthly_counts: dict[str, int] = defaultdict(int)
    daily_counts: dict[str, int] = defaultdict(int)
    horizon_daily_counts: dict[tuple[str, str], int] = defaultdict(int)
    blocked: dict[str, int] = defaultdict(int)
    cooldown_until = 0

    for index in range(200, len(candles)):
        candle = candles[index]
        if open_trade is not None and open_cfg is not None:
            closed = _check_exit(open_trade, candles[open_trade.entry_index], candle, open_cfg)
            if closed is not None:
                trade = closed
                balance += trade.pnl
                trades.append(trade)
                peak_balance = max(peak_balance, balance)
                if peak_balance:
                    max_drawdown_pct = max(max_drawdown_pct, ((peak_balance - balance) / peak_balance) * 100.0)
                open_trade = None
                cooldown_until = index + open_cfg.cooldown_bars
                open_cfg = None
            continue

        if index < cooldown_until:
            blocked["cooldown"] += 1
            continue

        month_key = candle.time.strftime("%Y-%m")
        day_key = candle.time.strftime("%Y-%m-%d")
        if global_max_trades_per_month > 0 and monthly_counts[month_key] >= global_max_trades_per_month:
            blocked["global_monthly_trade_cap"] += 1
            continue
        if global_max_trades_per_day > 0 and daily_counts[day_key] >= global_max_trades_per_day:
            blocked["global_daily_trade_cap"] += 1
            continue
        if _in_news_blackout(candle.time, news_times, base_cfg):
            blocked["news_blackout"] += 1
            continue

        political = _latest_political(candle.time, politics, politics_times)
        if political and (
            political.safe_haven_pressure >= base_cfg.max_political_pressure
            or political.regime in {PoliticalRegime.HIGH, PoliticalRegime.EXTREME}
        ):
            blocked["political_veto"] += 1
            continue

        features = build_feature_row(candles, index, fundamentals, politics, cache)
        candidates: list[tuple[float, str, BacktestConfig]] = []
        for cfg in horizon_configs:
            if cfg.max_trades_per_day > 0 and horizon_daily_counts[(cfg.horizon.value, day_key)] >= cfg.max_trades_per_day:
                blocked[f"{cfg.horizon.value.lower()}_daily_trade_cap"] += 1
                continue
            action, reason = _strict_signal(features, cfg)
            if action == "NO_TRADE":
                blocked[f"{cfg.horizon.value.lower()}_{reason}"] += 1
                continue
            candidates.append((_candidate_quality(features, cfg), action, cfg))
        if not candidates:
            blocked["no_horizon_candidate"] += 1
            continue

        _, action, selected_cfg = max(candidates, key=lambda item: item[0])
        open_trade = _build_open_trade(candles, index, action, selected_cfg, balance, cache)
        if open_trade.lot_size <= 0:
            blocked["risk_budget_too_small"] += 1
            open_trade = None
            open_cfg = None
            continue
        open_cfg = selected_cfg
        monthly_counts[month_key] += 1
        daily_counts[day_key] += 1
        horizon_daily_counts[(selected_cfg.horizon.value, day_key)] += 1

    if open_trade is not None and open_cfg is not None:
        final = candles[-1]
        trades.append(_force_close(open_trade, candles[open_trade.entry_index], final, open_cfg))
        balance += trades[-1].pnl

    report = _build_report(base_cfg, balance, max_drawdown_pct, trades, dict(monthly_counts), dict(blocked))
    return report, trades


def run_walk_forward_combined(
    *,
    price_path: str | Path,
    fundamentals_path: str | Path | None = None,
    political_path: str | Path | None = None,
    calendar_path: str | Path | None = None,
    global_max_trades_per_day: int = 5,
    global_max_trades_per_month: int = _LIVE_RISK_CONFIG.max_trades_per_month,
    spread: float = 0.47,
    enabled_horizons: set[TradingHorizon] | None = None,
) -> dict[str, BacktestReport]:
    periods = {
        "train_2021_2024": ("2021-04-27", "2024-12-31"),
        "validation_2025": ("2025-01-01", "2025-12-31"),
        "forward_2026": ("2026-01-01", "2026-04-27"),
    }
    reports: dict[str, BacktestReport] = {}
    for name, (from_date, to_date) in periods.items():
        report, _ = run_combined_backtest(
            price_path=price_path,
            fundamentals_path=fundamentals_path,
            political_path=political_path,
            calendar_path=calendar_path,
            global_max_trades_per_day=global_max_trades_per_day,
            global_max_trades_per_month=global_max_trades_per_month,
            spread=spread,
            from_date=from_date,
            to_date=to_date,
            enabled_horizons=enabled_horizons,
        )
        reports[name] = report
    return reports


def save_walk_forward_report(
    reports: dict[str, BacktestReport],
    path: str | Path = "artifacts/walk_forward_report.json",
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({name: asdict(report) for name, report in reports.items()}, indent=2), encoding="utf-8")


def save_backtest_outputs(
    report: BacktestReport,
    trades: list[BacktestTrade],
    *,
    report_path: str | Path = "artifacts/backtest_report.json",
    trades_path: str | Path = "artifacts/backtest_trades.csv",
) -> None:
    report_target = Path(report_path)
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    trades_target = Path(trades_path)
    trades_target.parent.mkdir(parents=True, exist_ok=True)
    with trades_target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "entry_time",
                "exit_time",
                "action",
                "horizon",
                "entry_price",
                "exit_price",
                "stop_loss",
                "take_profit",
                "lot_size",
                "pnl",
                "r_multiple",
                "exit_reason",
            ],
        )
        writer.writeheader()
        for trade in trades:
            writer.writerow(asdict(trade))


def _strict_signal(features: dict[str, float], cfg: BacktestConfig) -> tuple[str, str]:
    if features["adx14"] < cfg.min_adx:
        return "NO_TRADE", "weak_adx"
    if abs(features["ema50_ema200_gap"]) < cfg.min_ema_gap:
        return "NO_TRADE", "flat_ema_gap"
    if features["atr14_pct"] <= 0:
        return "NO_TRADE", "invalid_atr"
    buy_macro_ok = features["real_yield_trend"] <= 0.05 and features["dxy_trend"] <= 0.05
    sell_macro_ok = features["real_yield_trend"] >= -0.05 and features["dxy_trend"] >= -0.05
    if features["ema50_distance"] > 0 and features["ema50_ema200_gap"] > 0.001 and 45 <= features["rsi14"] <= 72 and buy_macro_ok:
        return "BUY", "strict_buy"
    if features["ema50_distance"] < 0 and features["ema50_ema200_gap"] < -0.001 and 28 <= features["rsi14"] <= 55 and sell_macro_ok:
        return "SELL", "strict_sell"
    return "NO_TRADE", "no_strict_alignment"


def _candidate_quality(features: dict[str, float], cfg: BacktestConfig) -> float:
    horizon_priority = {
        TradingHorizon.LONG: 3.0,
        TradingHorizon.DAY: 2.0,
        TradingHorizon.SHORT: 1.0,
    }[cfg.horizon]
    return (
        features["adx14"]
        + abs(features["ema50_ema200_gap"]) * 10_000.0
        + abs(features["ema50_distance"]) * 1_000.0
        + horizon_priority
    )


def _build_open_trade(
    candles: list[Candle],
    index: int,
    action: str,
    cfg: BacktestConfig,
    balance: float,
    cache: FeatureCache,
) -> _OpenTrade:
    candle = candles[index]
    atr = cache.atr14[index]
    stop_distance = max(atr * cfg.atr_stop_multiplier, cfg.min_stop)
    lot_size, risk_amount = _size_trade(cfg, balance, stop_distance, open_positions=0)
    if action == "BUY":
        entry = candle.close + cfg.spread / 2.0
        stop = entry - stop_distance
        target = entry + stop_distance * cfg.take_profit_r_multiple
    else:
        entry = candle.close - cfg.spread / 2.0
        stop = entry + stop_distance
        target = entry - stop_distance * cfg.take_profit_r_multiple
    return _OpenTrade(
        entry_index=index,
        action=action,
        horizon=cfg.horizon,
        entry_price=entry,
        stop_loss=stop,
        take_profit=target,
        lot_size=lot_size,
        risk_amount=risk_amount,
    )


def _size_trade(
    cfg: BacktestConfig,
    balance: float,
    stop_distance: float,
    *,
    open_positions: int,
) -> tuple[float, float]:
    if stop_distance <= 0:
        return 0.0, 0.0
    risk_pct = min(
        cfg.risk_per_trade_pct,
        _position_slot_risk_pct(cfg, open_positions),
        cfg.max_total_open_risk_pct,
    )
    requested_risk_amount = balance * (risk_pct / 100.0)
    money_per_lot = stop_distance * 100.0
    raw_lots = requested_risk_amount / money_per_lot if money_per_lot > 0 else 0.0
    if raw_lots < 0.01:
        return 0.0, 0.0
    lot_steps = int(raw_lots / 0.01)
    lot_size = round(lot_steps * 0.01, 2)
    lot_size = min(lot_size, cfg.max_lot_size)
    actual_risk_amount = lot_size * money_per_lot
    return lot_size, actual_risk_amount


def _position_slot_risk_pct(cfg: BacktestConfig, open_positions: int) -> float:
    budgets = cfg.position_risk_budget_pcts
    if not budgets:
        return cfg.risk_per_trade_pct
    slot = max(int(open_positions), 0)
    if slot < len(budgets):
        return budgets[slot]
    return budgets[-1]


def _check_exit(open_trade: _OpenTrade, entry_candle: Candle, candle: Candle, cfg: BacktestConfig) -> BacktestTrade | None:
    if open_trade.action == "BUY":
        if candle.low <= open_trade.stop_loss:
            return _close(open_trade, entry_candle, candle, open_trade.stop_loss, "stop_loss", cfg)
        if candle.high >= open_trade.take_profit:
            return _close(open_trade, entry_candle, candle, open_trade.take_profit, "take_profit", cfg)
    else:
        if candle.high >= open_trade.stop_loss:
            return _close(open_trade, entry_candle, candle, open_trade.stop_loss, "stop_loss", cfg)
        if candle.low <= open_trade.take_profit:
            return _close(open_trade, entry_candle, candle, open_trade.take_profit, "take_profit", cfg)
    return None


def _force_close(open_trade: _OpenTrade, entry_candle: Candle, candle: Candle, cfg: BacktestConfig) -> BacktestTrade:
    exit_price = candle.close - cfg.spread / 2.0 if open_trade.action == "BUY" else candle.close + cfg.spread / 2.0
    return _close(open_trade, entry_candle, candle, exit_price, "force_close", cfg)


def _close(open_trade: _OpenTrade, entry_candle: Candle, candle: Candle, exit_price: float, reason: str, cfg: BacktestConfig) -> BacktestTrade:
    if open_trade.action == "BUY":
        raw_distance = exit_price - open_trade.entry_price
    else:
        raw_distance = open_trade.entry_price - exit_price
    pnl = raw_distance * 100.0 * open_trade.lot_size
    r_multiple = pnl / open_trade.risk_amount if open_trade.risk_amount else 0.0
    return BacktestTrade(
        entry_time=entry_candle.time.isoformat(),
        exit_time=candle.time.isoformat(),
        action=open_trade.action,
        horizon=open_trade.horizon.value,
        entry_price=round(open_trade.entry_price, 2),
        exit_price=round(exit_price, 2),
        stop_loss=round(open_trade.stop_loss, 2),
        take_profit=round(open_trade.take_profit, 2),
        lot_size=open_trade.lot_size,
        pnl=round(pnl, 2),
        r_multiple=round(r_multiple, 3),
        exit_reason=reason,
    )


def _build_report(
    cfg: BacktestConfig,
    end_balance: float,
    max_drawdown_pct: float,
    trades: list[BacktestTrade],
    monthly_counts: dict[str, int],
    blocked_counts: dict[str, int],
) -> BacktestReport:
    wins = [trade for trade in trades if trade.pnl > 0]
    losses = [trade for trade in trades if trade.pnl <= 0]
    expectancy = sum(trade.r_multiple for trade in trades) / len(trades) if trades else 0.0
    average_monthly = sum(monthly_counts.values()) / len(monthly_counts) if monthly_counts else 0.0
    horizon_counts: dict[str, int] = defaultdict(int)
    for trade in trades:
        horizon_counts[trade.horizon] += 1
    return BacktestReport(
        start_balance=cfg.initial_balance,
        end_balance=round(end_balance, 2),
        net_pnl=round(end_balance - cfg.initial_balance, 2),
        return_pct=round(((end_balance / cfg.initial_balance) - 1.0) * 100.0, 2),
        max_drawdown_pct=round(max_drawdown_pct, 2),
        trade_count=len(trades),
        winning_trades=len(wins),
        losing_trades=len(losses),
        winrate_pct=round((len(wins) / len(trades)) * 100.0, 2) if trades else 0.0,
        expectancy_r=round(expectancy, 3),
        average_trades_per_month=round(average_monthly, 2),
        monthly_trade_counts=monthly_counts,
        horizon_trade_counts=dict(horizon_counts),
        blocked_counts=blocked_counts,
        notes=[
            "Backtest is a research approximation, not a profit guarantee.",
            "Risk sizing is synced to live RiskConfig, including horizon risk, position slots, total risk budget, and max lot cap.",
            "Execution uses candle high/low ordering simplification and fixed spread.",
            "Use this to reject weak rules before demo forward testing.",
        ],
    )


def _load_high_impact_times(path: str | Path) -> list[datetime]:
    times: list[datetime] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("currency") or "").upper() != "USD":
                continue
            if (row.get("impact") or "").upper() != "HIGH":
                continue
            try:
                times.append(datetime.fromisoformat(row["time"].replace("Z", "+00:00")))
            except (KeyError, ValueError):
                continue
    return sorted(times)


def _filter_candles(candles: list[Candle], from_date: str | None, to_date: str | None) -> list[Candle]:
    if not from_date and not to_date:
        return candles
    start = datetime.fromisoformat(from_date).replace(tzinfo=candles[0].time.tzinfo) if from_date else candles[0].time
    end = datetime.fromisoformat(to_date).replace(tzinfo=candles[0].time.tzinfo) if to_date else candles[-1].time
    return [candle for candle in candles if start <= candle.time <= end]


def _in_news_blackout(time: datetime, news_times: list[datetime], cfg: BacktestConfig) -> bool:
    if not news_times:
        return False
    start = time - timedelta(minutes=cfg.news_after_minutes)
    end = time + timedelta(minutes=cfg.news_before_minutes)
    left = bisect_right(news_times, start)
    return left < len(news_times) and news_times[left] <= end


def _latest_political(time: datetime, rows: list[PoliticalRow], times: list[datetime]) -> PoliticalRow | None:
    if not rows:
        return None
    position = bisect_right(times, time) - 1
    return rows[position] if position >= 0 else None
