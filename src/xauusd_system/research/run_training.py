from __future__ import annotations

import argparse

from xauusd_system.research.training import (
    build_training_examples,
    build_training_profile,
    default_profile_path,
    five_year_date_range,
    save_training_profile,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 5-year XAUUSD training profile.")
    parser.add_argument("--prices", required=True, help="CSV with time,open,high,low,close,tick_volume")
    parser.add_argument("--fundamentals", help="Optional macro/fundamental CSV")
    parser.add_argument("--politics", help="Optional political regime CSV")
    parser.add_argument("--symbol", default="GOLD")
    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=0.0025)
    parser.add_argument("--output", default=str(default_profile_path()))
    args = parser.parse_args()

    start_date, end_date = five_year_date_range()
    examples = build_training_examples(
        args.prices,
        args.fundamentals,
        args.politics,
        horizon_bars=args.horizon_bars,
        threshold=args.threshold,
    )
    profile = build_training_profile(
        examples,
        symbol=args.symbol,
        start_date=start_date,
        end_date=end_date,
    )
    save_training_profile(profile, args.output)
    print(f"saved {args.output}")
    print(f"samples={profile.sample_count}")
    print(f"labels={profile.label_counts}")


if __name__ == "__main__":
    main()

