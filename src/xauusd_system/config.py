from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class HorizonConfig:
    min_signal_score: float
    risk_per_trade_pct: float
    atr_stop_multiplier: float
    take_profit_r_multiple: float
    max_spread_points: float
    max_open_positions: int
    max_trades_per_day: int
    description: str


@dataclass(frozen=True)
class SymbolConfig:
    symbol_candidates: tuple[str, ...] = ("GOLD", "XAUUSD", "XAUUSD.", "GOLD#")
    point: float = 0.01
    contract_size: float = 100.0
    max_spread_points: float = 50.0
    min_stop_points: float = 150.0


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float = 4.0
    position_risk_budget_pcts: tuple[float, ...] = (4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0)
    max_total_open_risk_pct: float = 35.0
    max_total_open_lot_size: float = 0.50
    max_daily_loss_pct: float = 10.0
    max_floating_loss_pct: float = 10.0
    max_open_positions: int = 10
    max_trades_per_day: int = 0
    max_trades_per_month: int = 0
    min_signal_score: float = 60.0
    atr_stop_multiplier: float = 1.5
    take_profit_r_multiple: float = 1.8
    micro_balance_mode: bool = False
    micro_balance_stop_distance: float = 3.0
    reduce_lot_on_high_political_risk: float = 1.0
    max_lot_size: float = 0.05
    block_high_impact_news: bool = True
    block_high_political_risk: bool = True
    require_protected_positions: bool = True
    require_demo_account: bool = True
    live_trading_enabled: bool = False

    def for_horizon(self, horizon: str, symbol: SymbolConfig) -> tuple["RiskConfig", SymbolConfig]:
        profile = HORIZON_PROFILES[horizon]
        # Runtime/dashboard risk is the source of truth. Horizon profiles keep
        # execution context such as descriptive metadata and observed spread
        # bands, but they must not silently override live risk controls.
        risk = RiskConfig(
            risk_per_trade_pct=self.risk_per_trade_pct,
            position_risk_budget_pcts=self.position_risk_budget_pcts,
            max_total_open_risk_pct=self.max_total_open_risk_pct,
            max_total_open_lot_size=self.max_total_open_lot_size,
            max_daily_loss_pct=self.max_daily_loss_pct,
            max_floating_loss_pct=self.max_floating_loss_pct,
            max_open_positions=self.max_open_positions,
            max_trades_per_day=self.max_trades_per_day,
            max_trades_per_month=self.max_trades_per_month,
            min_signal_score=self.min_signal_score,
            atr_stop_multiplier=self.atr_stop_multiplier,
            take_profit_r_multiple=self.take_profit_r_multiple,
            micro_balance_mode=self.micro_balance_mode,
            micro_balance_stop_distance=self.micro_balance_stop_distance,
            reduce_lot_on_high_political_risk=self.reduce_lot_on_high_political_risk,
            max_lot_size=self.max_lot_size,
            block_high_impact_news=self.block_high_impact_news,
            block_high_political_risk=self.block_high_political_risk,
            require_protected_positions=self.require_protected_positions,
            require_demo_account=self.require_demo_account,
            live_trading_enabled=self.live_trading_enabled,
        )
        symbol_config = SymbolConfig(
            symbol_candidates=symbol.symbol_candidates,
            point=symbol.point,
            contract_size=symbol.contract_size,
            max_spread_points=profile.max_spread_points,
            min_stop_points=symbol.min_stop_points,
        )
        return risk, symbol_config


@dataclass(frozen=True)
class AgentWeights:
    technical: float = 50.0
    gold_regime: float = 25.0
    model_ranked_indicator: float = 10.0
    structure_fibonacci: float = 8.0
    rectangle_breakout: float = 12.0
    fundamental: float = 35.0
    political: float = 15.0
    ai_technical: float = 15.0
    ai_fundamental: float = 15.0
    ai_macro_political: float = 20.0


@dataclass(frozen=True)
class AppConfig:
    symbol: SymbolConfig = field(default_factory=SymbolConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    weights: AgentWeights = field(default_factory=AgentWeights)
    default_account_balance: float = 10_000.0


RUNTIME_RISK_CONFIG_PATH = Path("data/runtime/risk_config.json")
RUNTIME_RISK_FIELDS = frozenset(RiskConfig.__dataclass_fields__) - {"live_trading_enabled"}


def load_runtime_app_config(base: AppConfig | None = None, path: Path = RUNTIME_RISK_CONFIG_PATH) -> AppConfig:
    config = base or AppConfig()
    if not path.exists():
        return config
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return config
    risk_payload = payload.get("risk", payload)
    if not isinstance(risk_payload, dict):
        return config
    patch = {key: value for key, value in risk_payload.items() if key in RUNTIME_RISK_FIELDS}
    if "position_risk_budget_pcts" in patch:
        patch["position_risk_budget_pcts"] = tuple(float(value) for value in patch["position_risk_budget_pcts"])
    try:
        return replace(config, risk=replace(config.risk, **patch))
    except (TypeError, ValueError):
        return config


def save_runtime_app_config(config: AppConfig, path: Path = RUNTIME_RISK_CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    risk_payload = {key: value for key, value in asdict(config.risk).items() if key in RUNTIME_RISK_FIELDS}
    path.write_text(json.dumps({"risk": risk_payload}, indent=2), encoding="utf-8")


HORIZON_PROFILES: dict[str, HorizonConfig] = {
    "SHORT": HorizonConfig(
        min_signal_score=70.0,
        risk_per_trade_pct=4.0,
        atr_stop_multiplier=1.3,
        take_profit_r_multiple=1.5,
        max_spread_points=30.0,
        max_open_positions=10,
        max_trades_per_day=0,
        description="Intraday short-term mode: dashboard risk controls, faster exits, observed spread context.",
    ),
    "DAY": HorizonConfig(
        min_signal_score=60.0,
        risk_per_trade_pct=4.0,
        atr_stop_multiplier=1.5,
        take_profit_r_multiple=1.8,
        max_spread_points=50.0,
        max_open_positions=10,
        max_trades_per_day=0,
        description="Default day-trading mode: H1/M15 trend-following with dashboard-controlled risk.",
    ),
    "LONG": HorizonConfig(
        min_signal_score=75.0,
        risk_per_trade_pct=4.0,
        atr_stop_multiplier=2.6,
        take_profit_r_multiple=3.0,
        max_spread_points=70.0,
        max_open_positions=10,
        max_trades_per_day=0,
        description="Longer-horizon mode: structure-aware signals with dashboard-controlled risk.",
    ),
}
