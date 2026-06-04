from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from xauusd_system.config import RiskConfig, SymbolConfig
from xauusd_system.core.execution_guard import (
    ShockRecord,
    is_in_cooldown,
    load_recent_shock,
    record_shock,
    rolling_spread_baseline,
)
from xauusd_system.core.news_window import NewsWindow, default as _default_news_window
from xauusd_system.indicators import ema
from xauusd_system.models import (
    AccountState,
    CompositeSignal,
    MarketSnapshot,
    PoliticalRegime,
    RiskDecision,
    RiskLevel,
    TradeAction,
)


class RiskEngine:
    def __init__(
        self,
        symbol_config: SymbolConfig,
        risk_config: RiskConfig,
        *,
        news_window: NewsWindow | None = None,
    ) -> None:
        self.symbol_config = symbol_config
        self.risk_config = risk_config
        # Singleton-cached calendar reader; tests inject deterministic
        # NewsWindow instances via the kw-arg.
        self._news_window = news_window if news_window is not None else _default_news_window()

    def evaluate(self, signal: CompositeSignal, snapshot: MarketSnapshot, account: AccountState) -> RiskDecision:
        if signal.action == TradeAction.NO_TRADE:
            return RiskDecision(False, TradeAction.NO_TRADE, f"no trade signal: score={signal.score}")

        controls: list[str] = []
        risk_multiplier = 1.0
        stop_multiplier = 1.0

        # News gate — hard block for new entries during high-impact macro events.
        # Removed rectangle-breakout exception: a single advisor agent must NOT be able to
        # bypass FOMC/NFP/CPI safety. Rectangle setups can still inform position management
        # of already-open trades via separate logic, but never override entry-level news block.

        # First: hard ±N min window around scheduled USD release time. Calendar-driven,
        # independent of the boolean MacroState flags (which can lag the actual release
        # by several minutes due to refresh cadence). Reads economic_calendar.csv via the
        # singleton NewsWindow with mtime-cached events. Round-2 audit P0.
        if self.risk_config.block_high_impact_news:
            blackout = int(getattr(self.risk_config, "news_blackout_minutes", 0) or 0)
            if blackout > 0:
                hit = self._news_window.check_blackout(snapshot.tick.time, blackout)
                if hit is not None:
                    return RiskDecision(
                        False,
                        TradeAction.NO_TRADE,
                        (
                            f"news blackout: {hit.event.event} ({hit.event.currency} HIGH) "
                            f"in {hit.minutes_to_event:+.1f}min — window ±{blackout}min"
                        ),
                        controls=[f"news_blackout: {hit.event.event} {hit.minutes_to_event:+.1f}min"],
                    )

        # Execution circuit breaker — spread shock detection + cooldown.
        # If the current tick spread is `multiplier × rolling baseline` over
        # the last N journal decisions, record the shock and reject new
        # entries for `cooldown_seconds`. Reads/writes a small state file
        # so cooldown persists across trader_loop iterations and process
        # restarts. 0 multiplier disables.
        shock_multiplier = float(getattr(self.risk_config, "spread_shock_multiplier", 0.0) or 0.0)
        if shock_multiplier > 0:
            existing_shock = load_recent_shock()
            cooldown_s = int(getattr(self.risk_config, "spread_shock_cooldown_seconds", 0) or 0)
            in_cooldown, remaining = is_in_cooldown(existing_shock, cooldown_s)
            if in_cooldown:
                return RiskDecision(
                    False,
                    TradeAction.NO_TRADE,
                    (
                        f"spread-shock cooldown: {remaining:.0f}s remaining "
                        f"(last shock {existing_shock.observed_spread:.5f} vs baseline "
                        f"{existing_shock.baseline_spread:.5f} at "
                        f"{existing_shock.occurred_at.isoformat()})"
                    ),
                    controls=["spread_shock_cooldown"],
                )
            lookback = int(getattr(self.risk_config, "spread_shock_lookback", 100) or 100)
            baseline = rolling_spread_baseline(lookback)
            current_spread = float(snapshot.tick.spread or 0.0)
            if baseline and baseline > 0 and current_spread > shock_multiplier * baseline:
                shock = ShockRecord(
                    occurred_at=datetime.now(timezone.utc),
                    baseline_spread=baseline,
                    observed_spread=current_spread,
                    multiplier=current_spread / baseline,
                )
                record_shock(shock)
                return RiskDecision(
                    False,
                    TradeAction.NO_TRADE,
                    (
                        f"spread shock detected: current={current_spread:.5f} "
                        f"baseline={baseline:.5f} (×{current_spread / baseline:.2f}, "
                        f"trigger ×{shock_multiplier:.2f}) — cooldown {cooldown_s}s"
                    ),
                    controls=[f"spread_shock_trigger: x{current_spread / baseline:.2f}"],
                )

        if self.risk_config.block_high_impact_news and snapshot.macro.high_impact_event_now:
            return RiskDecision(
                False,
                TradeAction.NO_TRADE,
                "high-impact news active: entry blocked",
                controls=["news gate: high-impact event active"],
            )

        if self.risk_config.block_high_impact_news and snapshot.macro.high_impact_event_soon:
            return RiskDecision(
                False,
                TradeAction.NO_TRADE,
                "high-impact news soon: entry blocked",
                controls=["news gate: high-impact event soon"],
            )

        if (
            self.risk_config.block_high_political_risk
            and snapshot.political.regime in {PoliticalRegime.HIGH, PoliticalRegime.EXTREME}
        ):
            if snapshot.political.regime == PoliticalRegime.EXTREME:
                controls.append(f"extreme political risk: risk unchanged, stop x1.50 ({snapshot.political.manual_note})")
                stop_multiplier *= 1.50
            else:
                controls.append(f"high political risk: risk unchanged, stop x1.25 ({snapshot.political.manual_note})")
                stop_multiplier *= 1.25

        # Session gate — direction-aware (motivated by hour-18/21 UTC bear-overnight-SL pattern).
        # (placement: after political, before min_signal_score — order preserved)
        # Three independent block lists:
        #   - session_blocked_hours_utc: blocks BOTH directions (conservative all-direction gate)
        #   - session_blocked_sell_hours_utc: blocks SELL only (bear killer — gold gap-up traps shorts)
        #   - session_blocked_buy_hours_utc: blocks BUY only (symmetric future use)
        # Disabled by default; enabled via runtime risk_config.json.
        if self.risk_config.session_gate_enabled:
            entry_hour = snapshot.tick.time.astimezone(timezone.utc).hour
            block_reason: str | None = None
            block_tag: str | None = None
            if entry_hour in set(self.risk_config.session_blocked_hours_utc):
                block_reason = f"session gate: hour {entry_hour:02d} UTC blocked (all directions)"
                block_tag = f"session_blocked: hour_{entry_hour:02d}_utc"
            elif signal.action == TradeAction.SELL and entry_hour in set(self.risk_config.session_blocked_sell_hours_utc):
                block_reason = f"session gate: SELL blocked at hour {entry_hour:02d} UTC (bear overnight risk)"
                block_tag = f"session_blocked: sell_hour_{entry_hour:02d}_utc"
            elif signal.action == TradeAction.BUY and entry_hour in set(self.risk_config.session_blocked_buy_hours_utc):
                block_reason = f"session gate: BUY blocked at hour {entry_hour:02d} UTC"
                block_tag = f"session_blocked: buy_hour_{entry_hour:02d}_utc"
            if block_reason is not None:
                return RiskDecision(False, TradeAction.NO_TRADE, block_reason, controls=[block_tag])

        # Preferred-session active gate: outside published high-WR windows
        # (London open + NY overlap), require a higher score. Codex audit
        # P1 + round-2 research #2 (MQL5 #770149: 62-72% WR in window vs
        # 48-54% outside). When `preferred_session_hours_utc` is non-empty
        # and current hour is outside, the effective min_signal_score is
        # bumped by `outside_preferred_score_penalty`.
        effective_min_score = float(self.risk_config.min_signal_score)
        preferred_hours = tuple(self.risk_config.preferred_session_hours_utc or ())
        if preferred_hours:
            entry_hour = snapshot.tick.time.astimezone(timezone.utc).hour
            if entry_hour not in set(preferred_hours):
                penalty = float(getattr(self.risk_config, "outside_preferred_score_penalty", 0.0) or 0.0)
                if penalty > 0:
                    effective_min_score = self.risk_config.min_signal_score + penalty
                    controls.append(
                        f"outside_preferred_session hour={entry_hour:02d} UTC: "
                        f"min_score {self.risk_config.min_signal_score:.0f}->{effective_min_score:.0f}"
                    )

        if abs(signal.score) < effective_min_score:
            base_min = self.risk_config.min_signal_score
            if abs(signal.score) >= base_min:
                return RiskDecision(
                    False,
                    TradeAction.NO_TRADE,
                    (
                        f"outside-preferred-session score gate: |{signal.score}| < "
                        f"{effective_min_score} (base {base_min} + penalty)"
                    ),
                    controls=controls,
                )
            return RiskDecision(False, TradeAction.NO_TRADE, "signal score below threshold")

        # MTF D1 trend filter. BUY only when D1 close > D1 EMA(period);
        # SELL only when D1 close < D1 EMA(period). Published WR uplift on
        # COMEX gold 2010-2023: 54% → 67% with D1 alignment (MQL5 ICT
        # Golden Confluence 2025). Round-3 audit #4.
        #
        # When the gate is enabled but D1 candles are missing / too short,
        # `require_d1_candles_for_mtf_filter` controls behaviour: True
        # (default, safer) rejects the trade with an explicit reason so a
        # data-source outage cannot invisibly disable a configured filter.
        # False reproduces the legacy silent-skip for operators who want
        # best-effort filtering.
        if getattr(self.risk_config, "enable_mtf_d1_trend_filter", False):
            d1_candles = getattr(snapshot, "candles_d1", None) or []
            period = int(getattr(self.risk_config, "mtf_d1_ema_period", 200) or 200)
            if len(d1_candles) < period:
                require_d1 = bool(
                    getattr(self.risk_config, "require_d1_candles_for_mtf_filter", True)
                )
                if require_d1:
                    return RiskDecision(
                        False,
                        TradeAction.NO_TRADE,
                        (
                            f"MTF D1 filter required but only {len(d1_candles)} D1 candles "
                            f"available (need >= {period}); data source likely degraded"
                        ),
                        controls=["mtf_d1_filter_insufficient_data"],
                    )
                # silent-skip path: fall through, no D1 check applied.
            else:
                d1_closes = [c.close for c in d1_candles]
                d1_ema = ema(d1_closes, period)[-1]
                d1_close = d1_candles[-1].close
                if signal.action == TradeAction.BUY and d1_close < d1_ema:
                    return RiskDecision(
                        False,
                        TradeAction.NO_TRADE,
                        (
                            f"MTF D1 filter: BUY blocked, D1 close {d1_close:.2f} "
                            f"below D1 EMA{period} {d1_ema:.2f}"
                        ),
                        controls=["mtf_d1_filter_block_buy"],
                    )
                if signal.action == TradeAction.SELL and d1_close > d1_ema:
                    return RiskDecision(
                        False,
                        TradeAction.NO_TRADE,
                        (
                            f"MTF D1 filter: SELL blocked, D1 close {d1_close:.2f} "
                            f"above D1 EMA{period} {d1_ema:.2f}"
                        ),
                        controls=["mtf_d1_filter_block_sell"],
                    )

        # Direction ensemble override: SPOF protection (Codex audit P0 + Claude
        # audit #1). Final action must be echoed by at least N direction-emitting
        # agents (technical, gold_regime, structure_fibonacci, ai_technical). If
        # technical alone pushes the weighted score above min while the other
        # direction-agents stay NEUTRAL or disagree, that is a single-agent vote
        # masquerading as edge — reject.
        min_agreement = int(getattr(self.risk_config, "min_direction_agreement", 0) or 0)
        if min_agreement > 0 and signal.action in (TradeAction.BUY, TradeAction.SELL):
            direction_emitters = {"technical", "gold_regime", "structure_fibonacci", "ai_technical"}
            agree = 0
            disagree = 0
            for d in signal.agent_decisions or []:
                if d.agent not in direction_emitters:
                    continue
                if d.agent == "ai_technical":
                    provider = (d.metadata or {}).get("provider")
                    if provider != "openai":
                        continue
                bias_action = TradeAction.BUY if d.bias.value == "BUY" else TradeAction.SELL if d.bias.value == "SELL" else None
                if bias_action == signal.action and d.confidence > 0:
                    agree += 1
                elif bias_action is not None and bias_action != signal.action and d.confidence >= 50:
                    disagree += 1
            if agree < min_agreement:
                return RiskDecision(
                    False,
                    TradeAction.NO_TRADE,
                    (
                        f"direction ensemble veto: {agree}/{min_agreement} direction-agents agree with "
                        f"{signal.action.value} (disagreeing={disagree})"
                    ),
                )

        if account.open_positions >= self.risk_config.max_open_positions:
            return RiskDecision(False, TradeAction.NO_TRADE, "max open positions reached")

        available_lot = round(self.risk_config.max_total_open_lot_size - account.open_lot_size, 2)
        if available_lot < 0.01:
            return RiskDecision(
                False,
                TradeAction.NO_TRADE,
                (
                    "max total open lot reached: "
                    f"open_lot={account.open_lot_size:.2f} limit={self.risk_config.max_total_open_lot_size:.2f}"
                ),
            )

        if self.risk_config.require_protected_positions and account.positions_without_sl_tp > 0:
            return RiskDecision(False, TradeAction.NO_TRADE, "open position without SL/TP protection")

        pyramiding_veto = self._pyramiding_veto(signal, snapshot, account)
        if pyramiding_veto is not None:
            return RiskDecision(False, TradeAction.NO_TRADE, pyramiding_veto, controls=controls)

        max_losers = int(getattr(self.risk_config, "max_losing_positions_per_day", 0) or 0)
        if max_losers > 0 and account.losing_positions_today >= max_losers:
            return RiskDecision(
                False,
                TradeAction.NO_TRADE,
                (
                    f"daily losing positions limit reached: "
                    f"{account.losing_positions_today}/{max_losers} — cooling off until UTC midnight"
                ),
                controls=controls,
            )

        # Consecutive-loss circuit breaker. After N consecutive losers today,
        # block all entries; at N-1 next-trade lot gets reduced (variance cut
        # per Kaminski-Lo SSRN 968338). consecutive_losses_today is computed
        # in MT5AccountReader by walking back from the most recently closed
        # position. 0 disables.
        max_streak = int(getattr(self.risk_config, "max_consecutive_losses_per_day", 0) or 0)
        consecutive_streak_for_size = 0
        if max_streak > 0:
            streak = int(getattr(account, "consecutive_losses_today", 0) or 0)
            if streak >= max_streak:
                return RiskDecision(
                    False,
                    TradeAction.NO_TRADE,
                    (
                        f"consecutive-loss circuit breaker: {streak}/{max_streak} "
                        f"consecutive losers today — cool off until UTC midnight"
                    ),
                    controls=controls,
                )
            if streak >= max(1, max_streak - 1):
                consecutive_streak_for_size = streak
                controls.append(
                    f"consecutive_loss_streak={streak}/{max_streak} — next-lot reduced"
                )

        if self.risk_config.max_trades_per_day > 0 and account.trades_today >= self.risk_config.max_trades_per_day:
            return RiskDecision(False, TradeAction.NO_TRADE, "max trades per day reached")

        if self.risk_config.max_trades_per_month > 0 and account.trades_this_month >= self.risk_config.max_trades_per_month:
            return RiskDecision(False, TradeAction.NO_TRADE, "max trades per month reached")

        daily_loss_limit = account.balance * (self.risk_config.max_daily_loss_pct / 100.0)
        if account.daily_realized_pnl <= -daily_loss_limit:
            return RiskDecision(False, TradeAction.NO_TRADE, "daily loss limit reached")

        floating_loss_limit = account.balance * (self.risk_config.max_floating_loss_pct / 100.0)
        if account.floating_pnl <= -floating_loss_limit:
            return RiskDecision(False, TradeAction.NO_TRADE, "floating loss limit reached")

        atr_value = self._extract_atr(signal)
        atr_stop_distance = max(
            atr_value * self.risk_config.atr_stop_multiplier * stop_multiplier,
            self.symbol_config.min_stop_points * self.symbol_config.point,
        )
        price = snapshot.tick.ask if signal.action == TradeAction.BUY else snapshot.tick.bid
        technical_stop = self._technical_stop(signal, snapshot, price)
        if technical_stop is not None:
            technical_stop_distance = abs(price - technical_stop) * stop_multiplier
            # Sanity cap: technical structure can occasionally return absurd values (e.g.
            # support_m15 or resistance_m15 metadata bugs). Cap technical stop at max
            # of 5× ATR or 3% of price — whichever larger. This prevents negative TP
            # downstream when fallback TP = price - stop_distance × R-multiple.
            max_reasonable_stop = max(atr_value * 5.0, price * 0.03)
            if technical_stop_distance > max_reasonable_stop:
                controls.append(
                    f"technical SL clamped (was {technical_stop_distance:.2f}, "
                    f"cap {max_reasonable_stop:.2f}); falling back to ATR-based"
                )
                technical_stop = None
                technical_stop_distance = 0.0
            else:
                controls.append(f"technical SL from structure: {technical_stop:.2f}")
        else:
            technical_stop_distance = 0.0
        stop_distance = technical_stop_distance if technical_stop is not None else atr_stop_distance
        if self.risk_config.micro_balance_mode and technical_stop is None:
            micro_stop_distance = max(
                float(self.risk_config.micro_balance_stop_distance),
                self.symbol_config.min_stop_points * self.symbol_config.point,
            )
            if stop_distance > micro_stop_distance:
                controls.append(
                    f"micro balance stop cap: requested {stop_distance:.2f}, using {micro_stop_distance:.2f}"
                )
                stop_distance = micro_stop_distance
        if stop_distance <= 0:
            return RiskDecision(False, TradeAction.NO_TRADE, "invalid stop distance")

        self._slot_budget_overrun_last_slot = None
        self._slot_budget_overrun_array_len = None
        slot_risk_pct = self._position_slot_risk_pct(account.open_positions)
        base_trade_risk_pct = min(self.risk_config.risk_per_trade_pct, slot_risk_pct)
        base_risk_amount = account.equity * (base_trade_risk_pct / 100.0)
        if self.risk_config.position_risk_budget_pcts:
            controls.append(
                f"position risk slot #{account.open_positions + 1}: "
                f"{base_trade_risk_pct:.2f}% cap"
            )
            if self._slot_budget_overrun_last_slot is not None:
                # Operator configured fewer per-slot budgets than the
                # max_open_positions cap allows. Without this control note,
                # slot N+1..max would silently inherit slot N's risk budget.
                controls.append(
                    "position_slot_risk_budget_overrun: slot "
                    f"#{self._slot_budget_overrun_last_slot + 1} requested but only "
                    f"{self._slot_budget_overrun_array_len} budgets configured; "
                    "reusing last budget"
                )
        risk_amount = base_risk_amount * risk_multiplier
        total_risk_limit = account.equity * (self.risk_config.max_total_open_risk_pct / 100.0)
        available_portfolio_risk = max(total_risk_limit - account.open_risk_amount, 0.0)
        if available_portfolio_risk <= 0:
            return RiskDecision(
                False,
                TradeAction.NO_TRADE,
                f"portfolio risk budget reached: open_risk={account.open_risk_amount:.2f} limit={total_risk_limit:.2f}",
                controls=controls,
            )
        if risk_amount > available_portfolio_risk:
            controls.append(
                f"portfolio risk cap: requested {risk_amount:.2f}, available {available_portfolio_risk:.2f}"
            )
            risk_amount = available_portfolio_risk
        if signal.risk_level == RiskLevel.HIGH:
            controls.append(f"signal risk HIGH: risk x{self.risk_config.reduce_lot_on_high_political_risk:.2f}")
            risk_amount *= self.risk_config.reduce_lot_on_high_political_risk
        elif signal.risk_level == RiskLevel.EXTREME:
            controls.append("signal risk EXTREME: risk unchanged")

        raw_lot_size = self._raw_lot_size(risk_amount, stop_distance)
        min_lot_risk = 0.01 * stop_distance * self.symbol_config.contract_size
        if raw_lot_size < 0.01 and risk_amount < min_lot_risk:
            return RiskDecision(
                False,
                TradeAction.NO_TRADE,
                f"risk budget too small for 0.01 lot: available={risk_amount:.2f} required={min_lot_risk:.2f}",
                controls=controls,
            )
        lot_size = self._lot_size(risk_amount, stop_distance)
        capped_lot_size = min(lot_size, self.risk_config.max_lot_size)
        if capped_lot_size < lot_size:
            controls.append(f"max lot cap: requested {lot_size:.2f}, using {capped_lot_size:.2f}")
        lot_size = capped_lot_size
        if lot_size > available_lot:
            controls.append(f"total lot cap: requested {lot_size:.2f}, available {available_lot:.2f}")
            lot_size = available_lot
        if lot_size <= 0:
            return RiskDecision(False, TradeAction.NO_TRADE, "lot size rounded to zero")

        # Consecutive-loss size reduction (after N-1 losers, before the
        # blocking threshold). Multiplies lot by `consecutive_loss_lot_reduction`
        # so the next trade carries fractional risk — variance cut while
        # still letting the strategy attempt a recovery.
        if consecutive_streak_for_size > 0:
            reducer = float(
                getattr(self.risk_config, "consecutive_loss_lot_reduction", 1.0) or 1.0
            )
            if 0 < reducer < 1.0:
                shrunk = round(lot_size * reducer - 0.005, 2)
                if shrunk < 0.01:
                    shrunk = 0.01
                controls.append(
                    f"consecutive-loss lot reduction x{reducer:.2f}: {lot_size:.2f} -> {shrunk:.2f}"
                )
                lot_size = shrunk

        # Hard $ cap on theoretical single-position loss. Percentage-based
        # risk does not bound dollar damage on large accounts: a 3% slot
        # risk on $200k admits a $6k single-trade loss, which materialized
        # on 2026-05-18 as a -$2952 stopout. If max_single_loss_usd > 0
        # and the planned (lot * stop_distance * contract_size) exceeds it,
        # shrink lot to fit. If even the 0.01 floor breaches it, reject.
        max_single_loss = float(getattr(self.risk_config, "max_single_loss_usd", 0.0) or 0.0)
        if max_single_loss > 0:
            planned_loss = lot_size * stop_distance * self.symbol_config.contract_size
            if planned_loss > max_single_loss:
                shrunk_lots = max_single_loss / (stop_distance * self.symbol_config.contract_size)
                shrunk_lots = max(0.0, round(shrunk_lots - 0.005, 2))  # round down to 0.01 increment
                if shrunk_lots < 0.01:
                    return RiskDecision(
                        False,
                        TradeAction.NO_TRADE,
                        (
                            f"max single loss cap rejects 0.01 lot: stop={stop_distance:.2f} "
                            f"would lose {0.01 * stop_distance * self.symbol_config.contract_size:.2f} "
                            f"> cap {max_single_loss:.2f}"
                        ),
                        controls=controls,
                    )
                controls.append(
                    f"max single loss cap: lot {lot_size:.2f} -> {shrunk_lots:.2f} "
                    f"(planned loss {planned_loss:.2f} > cap {max_single_loss:.2f})"
                )
                lot_size = shrunk_lots
        actual_risk_amount = lot_size * stop_distance * self.symbol_config.contract_size

        # Regime-adaptive TP: clean-trend regimes keep the full R multiple;
        # mixed/chop regimes scale the target down because the 1.8R hit rate
        # drops to ~35%. The gold_regime agent surfaces the regime as bias +
        # confidence; NEUTRAL bias or low confidence = mixed.
        r_multiple = float(self.risk_config.take_profit_r_multiple)
        mixed_factor = float(
            getattr(self.risk_config, "tp_multiplier_mixed_regime_factor", 1.0) or 1.0
        )
        if mixed_factor != 1.0 and _is_mixed_regime(signal):
            r_multiple = r_multiple * mixed_factor
            controls.append(
                f"regime-adaptive TP: mixed regime, scaling R x{mixed_factor:.2f} -> {r_multiple:.2f}R"
            )

        if signal.action == TradeAction.BUY:
            stop_loss = price - stop_distance
            fallback_take_profit = price + (stop_distance * r_multiple)
        else:
            stop_loss = price + stop_distance
            fallback_take_profit = price - (stop_distance * r_multiple)

        technical_target = self._technical_target(signal, snapshot, price, stop_distance)
        if technical_target is not None:
            take_profit = technical_target
            controls.append(f"technical TP from structure: {technical_target:.2f}")
        else:
            take_profit = fallback_take_profit
            if technical_stop is not None:
                controls.append(f"technical TP from structure risk: {fallback_take_profit:.2f}")

        # Sanity cap on take_profit — must be positive and within reasonable range of entry.
        # Defense against bogus structure metadata or huge fallback distances that
        # produced negative TPs in some live decisions (id 14210 saw TP=-8324.54 for gold).
        # TP must be > 0 and within 50% of entry price either direction.
        if take_profit <= 0 or abs(take_profit - price) > price * 0.5:
            # Force fallback to safe R-multiple at sane stop distance.
            safe_stop = max(atr_stop_distance, self.symbol_config.min_stop_points * self.symbol_config.point)
            if signal.action == TradeAction.BUY:
                take_profit = price + safe_stop * self.risk_config.take_profit_r_multiple
            else:
                take_profit = price - safe_stop * self.risk_config.take_profit_r_multiple
            controls.append(
                f"TP sanity-clamped to {take_profit:.2f} (R-multiple from safe ATR stop)"
            )

        return RiskDecision(
            allowed=True,
            action=signal.action,
            reason="risk checks passed" if not controls else "risk controlled: " + "; ".join(controls),
            lot_size=lot_size,
            stop_loss=round(stop_loss, 2),
            take_profit=round(take_profit, 2),
            risk_amount=round(actual_risk_amount, 2),
            controls=controls,
        )

    def _lot_size(self, risk_amount: float, stop_distance: float) -> float:
        raw_lots = self._raw_lot_size(risk_amount, stop_distance)
        if raw_lots < 0.01:
            return 0.0
        lot_steps = int(raw_lots / 0.01)
        return round(lot_steps * 0.01, 2)

    def _raw_lot_size(self, risk_amount: float, stop_distance: float) -> float:
        money_per_lot = stop_distance * self.symbol_config.contract_size
        return risk_amount / money_per_lot if money_per_lot > 0 else 0.0

    def _position_slot_risk_pct(self, open_positions: int) -> float:
        budgets = self.risk_config.position_risk_budget_pcts
        if not budgets:
            return self.risk_config.risk_per_trade_pct
        slot = max(int(open_positions), 0)
        if slot < len(budgets):
            return budgets[slot]
        # Caller is past the end of the configured per-slot budget array.
        # Returning the last element preserves bounded risk but is a misconfig
        # — the operator wrote N budgets but allows >N concurrent positions.
        # We expose this through `position_slot_risk_budget_overrun` so it
        # surfaces in controls / journal, rather than silently shrinking
        # the per-position risk on the 6th, 7th, ... slot.
        self._slot_budget_overrun_last_slot = slot
        self._slot_budget_overrun_array_len = len(budgets)
        return budgets[-1]

    @staticmethod
    def _extract_atr(signal: CompositeSignal) -> float:
        for decision in signal.agent_decisions:
            if decision.agent == "technical":
                value = decision.metadata.get("atr_m15", 0.0)
                return float(value or 0.0)
        return 0.0

    def _technical_stop(
        self,
        signal: CompositeSignal,
        snapshot: MarketSnapshot,
        entry_price: float,
    ) -> float | None:
        technical = next((decision for decision in signal.agent_decisions if decision.agent == "technical"), None)
        if technical is None:
            return None
        atr_value = float(technical.metadata.get("atr_m15", 0.0) or 0.0)
        buffer_distance = max(
            atr_value * 0.25,
            self.symbol_config.min_stop_points * self.symbol_config.point * 0.25,
        )
        if signal.action == TradeAction.SELL:
            resistance = float(technical.metadata.get("resistance_m15", 0.0) or 0.0)
            if resistance <= entry_price:
                return None
            return resistance + buffer_distance
        if signal.action == TradeAction.BUY:
            support = float(technical.metadata.get("support_m15", 0.0) or 0.0)
            if support <= 0 or support >= entry_price:
                return None
            return support - buffer_distance
        return None

    def _technical_target(
        self,
        signal: CompositeSignal,
        snapshot: MarketSnapshot,
        entry_price: float,
        stop_distance: float,
    ) -> float | None:
        technical = next((decision for decision in signal.agent_decisions if decision.agent == "technical"), None)
        if technical is None:
            return None
        atr_value = float(technical.metadata.get("atr_m15", 0.0) or 0.0)
        buffer_distance = max(
            atr_value * 0.15,
            self.symbol_config.min_stop_points * self.symbol_config.point * 0.10,
        )
        min_target_distance = max(stop_distance * 0.80, self.symbol_config.min_stop_points * self.symbol_config.point)
        if signal.action == TradeAction.SELL:
            support = float(technical.metadata.get("support_m15", 0.0) or 0.0)
            if support <= 0 or support >= entry_price:
                return None
            target = min(support + buffer_distance, entry_price - min_target_distance)
            if target >= entry_price or entry_price - target < min_target_distance:
                return None
            return round(target, 2)
        if signal.action == TradeAction.BUY:
            resistance = float(technical.metadata.get("resistance_m15", 0.0) or 0.0)
            if resistance <= entry_price:
                return None
            target = max(resistance - buffer_distance, entry_price + min_target_distance)
            if target <= entry_price or target - entry_price < min_target_distance:
                return None
            return round(target, 2)
        return None

    def _pyramiding_veto(
        self,
        signal: CompositeSignal,
        snapshot: MarketSnapshot,
        account: AccountState,
    ) -> str | None:
        """Smart anti-pyramid veto — multi-criteria защита от добавления в плохую корзину.

        Checks (in order, any one blocks):
        1. Basket floating PnL must be >= 0 (no martingale into losing basket)
        2. Gold regime agreement with new signal direction (no add-on against regime)
        3. RSI extreme reversal block (oversold for SELL, overbought for BUY)
        4. Structure proximity (too close to support/resistance)

        Motivated by hour-21 killer pattern: bot pyramided 3 SELL @ 21:00-21:39 UTC into
        already-losing basket, no regime check, all stopped overnight. Smart veto would
        have blocked entries #2 and #3 because basket was already negative.
        """
        if account.open_positions <= 0:
            return None

        # Check 1: Basket floating PnL must be non-negative (avoid martingale).
        # Strict: any negative basket → no add-on. Conservative for hour-21 killer pattern.
        # (Codex 19:00 confirmed strict semantics in test_risk_engine_blocks_pyramiding_when_existing_basket_is_negative)
        if account.floating_pnl < 0:
            return (
                f"pyramiding blocked: basket floating PnL is negative "
                f"({account.floating_pnl:.2f}); avoid martingale add-on"
            )

        # Check 1b (H5 audit): block add-ons once the portfolio budget is
        # mostly spent. The hard cap (`max_total_open_risk_pct`) is the
        # absolute ceiling; firing add-ons that take open_risk to 80-100% of
        # that leaves no headroom for adverse moves on existing positions.
        # Default `pyramid_open_risk_threshold_pct=0.6` requires 40% headroom.
        threshold_fraction = getattr(self.risk_config, "pyramid_open_risk_threshold_pct", 0.6)
        if threshold_fraction is not None and 0.0 < float(threshold_fraction) < 1.0:
            total_risk_limit = account.equity * (self.risk_config.max_total_open_risk_pct / 100.0)
            threshold_amount = total_risk_limit * float(threshold_fraction)
            if total_risk_limit > 0 and account.open_risk_amount >= threshold_amount:
                pct_used = 100.0 * account.open_risk_amount / total_risk_limit
                return (
                    "pyramiding blocked: portfolio open_risk "
                    f"{account.open_risk_amount:.2f} >= "
                    f"{int(float(threshold_fraction) * 100)}% of cap "
                    f"({threshold_amount:.2f} / {total_risk_limit:.2f}); "
                    f"current_use={pct_used:.1f}%, headroom needed for live volatility"
                )

        # Check 2: Gold regime agreement (если есть gold_regime agent decision)
        gold_regime = next(
            (d for d in signal.agent_decisions if d.agent == "gold_regime"),
            None,
        )
        if gold_regime is not None and gold_regime.bias.value != "NEUTRAL":
            regime_bias_matches_signal = (
                (signal.action == TradeAction.BUY and gold_regime.bias.value == "BUY")
                or (signal.action == TradeAction.SELL and gold_regime.bias.value == "SELL")
            )
            if not regime_bias_matches_signal and gold_regime.confidence >= 60:
                return (
                    f"pyramiding blocked: gold_regime ({gold_regime.bias.value} @ "
                    f"{gold_regime.confidence}%) conflicts with add-on direction "
                    f"({signal.action.value})"
                )

        # Check 3 & 4: technical-based (existing logic preserved)
        technical = next((decision for decision in signal.agent_decisions if decision.agent == "technical"), None)
        if technical is None:
            return None

        atr_value = float(technical.metadata.get("atr_m15", 0.0) or 0.0)
        rsi_value = float(technical.metadata.get("rsi_m15", 50.0) or 50.0)
        support = float(technical.metadata.get("support_m15", 0.0) or 0.0)
        resistance = float(technical.metadata.get("resistance_m15", 0.0) or 0.0)
        structure_buffer = max(atr_value * 0.25, self.symbol_config.point * 20.0)

        if signal.action == TradeAction.SELL:
            if rsi_value <= 30.0:
                return f"pyramiding blocked: short add-on RSI oversold ({rsi_value:.1f})"
            if support > 0 and snapshot.tick.bid <= support + structure_buffer:
                return (
                    "pyramiding blocked: short add-on too close to M15 support "
                    f"price={snapshot.tick.bid:.2f} support={support:.2f}"
                )
        elif signal.action == TradeAction.BUY:
            if rsi_value >= 70.0:
                return f"pyramiding blocked: buy add-on RSI overbought ({rsi_value:.1f})"
            if resistance > 0 and snapshot.tick.ask >= resistance - structure_buffer:
                return (
                    "pyramiding blocked: buy add-on too close to M15 resistance "
                    f"price={snapshot.tick.ask:.2f} resistance={resistance:.2f}"
                )
        return None


class SpreadLimit:
    def __init__(self, *, limit: float, session: str, reason: str) -> None:
        self.limit = limit
        self.session = session
        self.reason = reason


def dynamic_spread_limit_points(*, tick_time: Any, profile_limit: float, signal_score: float) -> SpreadLimit:
    """Return a session-aware spread cap in points.

    The absolute cap is intentionally 40 points: strong signals may get room above
    the short-term 30 point profile, but not the 49-53 point spreads seen live.
    """

    session = spread_session(tick_time)
    score = abs(float(signal_score or 0.0))
    active_base = min(float(profile_limit), 40.0)

    if session in {"london", "new_york", "overlap"}:
        if score >= 90.0:
            return SpreadLimit(limit=max(active_base, 40.0), session=session, reason="active_session_super_signal")
        if score >= 85.0:
            return SpreadLimit(limit=max(active_base, 35.0), session=session, reason="active_session_strong_signal")
        return SpreadLimit(limit=active_base, session=session, reason="active_session")

    if session == "night":
        if score >= 90.0:
            return SpreadLimit(limit=min(30.0, 40.0), session=session, reason="night_super_signal")
        if score >= 85.0:
            return SpreadLimit(limit=25.0, session=session, reason="night_strong_signal")
        return SpreadLimit(limit=min(active_base, 20.0), session=session, reason="night_strict")

    if session == "rollover":
        if score >= 90.0:
            return SpreadLimit(limit=20.0, session=session, reason="rollover_super_signal")
        if score >= 85.0:
            return SpreadLimit(limit=18.0, session=session, reason="rollover_strong_signal")
        return SpreadLimit(limit=min(active_base, 15.0), session=session, reason="rollover_strict")

    if score >= 90.0:
        return SpreadLimit(limit=30.0, session=session, reason="off_session_super_signal")
    if score >= 85.0:
        return SpreadLimit(limit=28.0, session=session, reason="off_session_strong_signal")
    return SpreadLimit(limit=min(active_base, 25.0), session=session, reason="off_session")


def spread_session(tick_time: Any) -> str:
    parsed = _utc_datetime(tick_time)
    hour = parsed.hour
    if hour >= 21 or hour < 1:
        return "rollover"
    if 1 <= hour < 7:
        return "night"
    if 7 <= hour < 12:
        return "london"
    if 12 <= hour < 16:
        return "overlap"
    if 16 <= hour < 20:
        return "new_york"
    return "off_session"


def _utc_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _is_mixed_regime(signal: CompositeSignal) -> bool:
    """Detect mixed/chop gold regime from the gold_regime agent's vote.

    Used to scale the TP multiplier down. A regime is "mixed" when the
    gold_regime agent emits NEUTRAL bias OR its directional confidence is
    weak (<55). When gold_regime is absent or expired, default to mixed
    so the system fails conservative.
    """
    for decision in signal.agent_decisions or []:
        if decision.agent != "gold_regime":
            continue
        bias_val = getattr(decision.bias, "value", "NEUTRAL")
        if bias_val == "NEUTRAL":
            return True
        if int(getattr(decision, "confidence", 0) or 0) < 55:
            return True
        return False
    return True


def _critical_rectangle_breakout_allows_news(signal: CompositeSignal) -> bool:
    if signal.action == TradeAction.NO_TRADE:
        return False
    for decision in signal.agent_decisions:
        if decision.agent != "rectangle_breakout":
            continue
        if decision.bias.value != signal.action.value:
            continue
        if decision.confidence < 75:
            continue
        if bool(decision.metadata.get("news_exception_candidate")):
            return True
    return False
