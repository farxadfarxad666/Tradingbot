"""Single source of truth for the LIVE portfolio's tunable risk / capital / prop"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

CONFIG_PATH = Path("data/runtime/portfolio_config.json")

MAX_TOTAL_RISK_BUDGET = 0.20

_DEFAULT_SYMBOLS = ("GOLD", "BTCUSD", "NATGAS", "JP225")


@dataclass(frozen=True)
class PortfolioConfig:
    per_trade_risk_pct: float = 0.006
    max_concurrent: int = 18
    max_per_symbol: int = 4
    daily_stop_pct: float = 0.05
    total_stop_pct: float = 0.10
    base_capital: float = 50_000.0
    withdraw_cushion: float = 15_000.0
    bot_start_capital: float = 50_000.0
    symbols: tuple[str, ...] = _DEFAULT_SYMBOLS
    conviction_sizing: bool = False
    conviction_cap: int = 3
    model_swap: bool = True
    derisk_enabled: bool = False
    derisk_floor_pct: float = 0.06
    derisk_mult: float = 0.4
    prop_mode: bool = False
    prop_account_size: float = 100_000.0
    prop_dd_type: str = "trailing"
    prop_max_dd_pct: float = 10.0
    prop_daily_dd_pct: float = 5.0

    @property
    def total_risk_budget(self) -> float:
        """Nominal total open-risk budget = per-trade x max-concurrent."""
        return round(self.per_trade_risk_pct * self.max_concurrent, 4)

    @property
    def effective_daily_stop_pct(self) -> float:
        """Daily kill-switch limit the trader actually uses (prop overrides)."""
        return (self.prop_daily_dd_pct / 100.0) if self.prop_mode else self.daily_stop_pct

    @property
    def effective_total_stop_pct(self) -> float:
        """Total kill-switch limit the trader actually uses (prop overrides)."""
        return (self.prop_max_dd_pct / 100.0) if self.prop_mode else self.total_stop_pct



def _clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return lo
    return max(lo, min(hi, v))


def _sanitize(raw: dict) -> dict:
    """Coerce + clamp every field to a sane range. Unknown keys dropped; missing"""
    known = {f.name for f in fields(PortfolioConfig)}
    out: dict = {k: v for k, v in raw.items() if k in known}
    if "per_trade_risk_pct" in out:
        out["per_trade_risk_pct"] = _clamp(float(out["per_trade_risk_pct"]), 0.0005, 0.02)
    if "max_concurrent" in out:
        out["max_concurrent"] = int(_clamp(int(out["max_concurrent"]), 1, 50))
    if "max_per_symbol" in out:
        out["max_per_symbol"] = int(_clamp(int(out["max_per_symbol"]), 1, 20))
    if "daily_stop_pct" in out:
        out["daily_stop_pct"] = _clamp(float(out["daily_stop_pct"]), 0.005, 0.50)
    if "total_stop_pct" in out:
        out["total_stop_pct"] = _clamp(float(out["total_stop_pct"]), 0.01, 0.90)
    if "base_capital" in out:
        out["base_capital"] = _clamp(float(out["base_capital"]), 100.0, 100_000_000.0)
    if "bot_start_capital" in out:
        out["bot_start_capital"] = _clamp(float(out["bot_start_capital"]), 100.0, 100_000_000.0)
    if "withdraw_cushion" in out:
        out["withdraw_cushion"] = _clamp(float(out["withdraw_cushion"]), 0.0, 100_000_000.0)
    if "prop_account_size" in out:
        out["prop_account_size"] = _clamp(float(out["prop_account_size"]), 100.0, 100_000_000.0)
    if "prop_max_dd_pct" in out:
        out["prop_max_dd_pct"] = _clamp(float(out["prop_max_dd_pct"]), 1.0, 90.0)
    if "prop_daily_dd_pct" in out:
        out["prop_daily_dd_pct"] = _clamp(float(out["prop_daily_dd_pct"]), 0.5, 50.0)
    if "prop_dd_type" in out:
        out["prop_dd_type"] = out["prop_dd_type"] if out["prop_dd_type"] in ("trailing", "static") else "trailing"
    if "prop_mode" in out:
        out["prop_mode"] = bool(out["prop_mode"])
    if "conviction_sizing" in out:
        out["conviction_sizing"] = bool(out["conviction_sizing"])
    if "model_swap" in out:
        out["model_swap"] = bool(out["model_swap"])
    if "derisk_enabled" in out:
        out["derisk_enabled"] = bool(out["derisk_enabled"])
    if "derisk_floor_pct" in out:
        out["derisk_floor_pct"] = _clamp(float(out["derisk_floor_pct"]), 0.02, 0.09)
    if "derisk_mult" in out:
        out["derisk_mult"] = _clamp(float(out["derisk_mult"]), 0.1, 1.0)
    if "conviction_cap" in out:
        out["conviction_cap"] = int(_clamp(int(out["conviction_cap"]), 2, 4))
    if "symbols" in out:
        syms = [str(s).strip().upper() for s in out["symbols"] if str(s).strip()]
        out["symbols"] = tuple(dict.fromkeys(syms)) or _DEFAULT_SYMBOLS
    if "per_trade_risk_pct" in out and "max_concurrent" in out:
        mc = int(out["max_concurrent"]) or 1
        if out["per_trade_risk_pct"] * mc > MAX_TOTAL_RISK_BUDGET:
            out["per_trade_risk_pct"] = _clamp(MAX_TOTAL_RISK_BUDGET / mc, 0.0005, 0.02)
    return out


def load_config(path: Path = CONFIG_PATH) -> PortfolioConfig:
    """Read the runtime config, fail-safe to defaults on any problem. Always returns"""
    if not path.exists():
        return PortfolioConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return PortfolioConfig()
        if isinstance(raw.get("symbols"), list):
            raw["symbols"] = tuple(raw["symbols"])
        return PortfolioConfig(**_sanitize(raw))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return PortfolioConfig()


def save_config(cfg: PortfolioConfig, path: Path = CONFIG_PATH) -> None:
    """Atomically persist the config (validated). tmp-write + os.replace so a reader"""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = PortfolioConfig(**_sanitize(asdict(cfg)))
    payload = asdict(clean)
    payload["symbols"] = list(clean.symbols)
    serialized = json.dumps(payload, indent=2)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def apply_updates(updates: dict, path: Path = CONFIG_PATH) -> PortfolioConfig:
    """Merge a partial dict of edits onto the current config, validate, persist, and"""
    current = load_config(path)
    merged = {**asdict(current), **_sanitize(updates)}
    merged["symbols"] = tuple(merged["symbols"])
    new = PortfolioConfig(**_sanitize(merged))
    save_config(new, path)
    return new


PRESETS: dict[str, dict] = {
    "challenge": {"per_trade_risk_pct": 0.005, "max_concurrent": 16, "conviction_sizing": True,
                  "conviction_cap": 4, "derisk_enabled": True, "derisk_floor_pct": 0.05,
                  "derisk_mult": 0.4, "prop_mode": True, "prop_dd_type": "static",
                  "prop_max_dd_pct": 10.0, "prop_daily_dd_pct": 5.0},
    "income": {"per_trade_risk_pct": 0.0012, "max_concurrent": 16, "conviction_sizing": True,
               "conviction_cap": 4, "derisk_enabled": True, "derisk_floor_pct": 0.05,
               "derisk_mult": 0.4, "prop_mode": True, "prop_dd_type": "static",
               "prop_max_dd_pct": 10.0, "prop_daily_dd_pct": 5.0},
}


def apply_preset(name: str, path: Path = CONFIG_PATH) -> PortfolioConfig:
    """Apply a named risk preset onto the current config (validated, atomic)."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r} — have {sorted(PRESETS)}")
    return apply_updates(dict(PRESETS[name]), path)
