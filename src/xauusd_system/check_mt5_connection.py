from __future__ import annotations

from xauusd_system.config import AppConfig
from xauusd_system.env import load_env_file
from xauusd_system.mt5_connector import MT5Connector


def main() -> None:
    load_env_file()
    config = AppConfig()
    connector = MT5Connector(config.symbol.symbol_candidates)
    connector.connect()
    try:
        symbol = connector._require_symbol()
        tick = connector.current_tick()
        print(f"connected=true")
        print(f"symbol={symbol}")
        print(f"bid={tick.bid}")
        print(f"ask={tick.ask}")
        print(f"spread={tick.spread}")
    finally:
        connector.shutdown()


if __name__ == "__main__":
    main()
