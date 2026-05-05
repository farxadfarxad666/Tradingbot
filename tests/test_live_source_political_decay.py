from __future__ import annotations

from datetime import datetime, timedelta, timezone

from xauusd_system.data.live_source import decayed_political_state
from xauusd_system.models import PoliticalRegime
from xauusd_system.research.dataset import PoliticalRow


def test_single_old_high_headline_decays_to_caution() -> None:
    now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
    state = decayed_political_state(
        [
            PoliticalRow(
                time=now - timedelta(hours=6),
                regime=PoliticalRegime.HIGH,
                safe_haven_pressure=0.8,
                note="single headline",
            )
        ],
        now=now,
    )

    assert state.regime == PoliticalRegime.CAUTION
    assert 0.35 <= state.safe_haven_pressure <= 0.45


def test_repeated_fresh_headlines_keep_political_risk_high() -> None:
    now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
    rows = [
        PoliticalRow(
            time=now - timedelta(hours=6),
            regime=PoliticalRegime.HIGH,
            safe_haven_pressure=0.8,
            note="headline 1",
        ),
        PoliticalRow(
            time=now - timedelta(hours=5),
            regime=PoliticalRegime.CAUTION,
            safe_haven_pressure=0.4,
            note="headline 2",
        ),
        PoliticalRow(
            time=now - timedelta(hours=4),
            regime=PoliticalRegime.CAUTION,
            safe_haven_pressure=0.4,
            note="headline 3",
        ),
        PoliticalRow(
            time=now - timedelta(hours=3),
            regime=PoliticalRegime.CAUTION,
            safe_haven_pressure=0.4,
            note="headline 4",
        ),
    ]

    state = decayed_political_state(rows, now=now)

    assert state.regime == PoliticalRegime.HIGH
    assert state.safe_haven_pressure >= 0.7


def test_repeated_low_impact_headlines_do_not_become_high_risk() -> None:
    now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
    rows = [
        PoliticalRow(
            time=now - timedelta(minutes=index),
            regime=PoliticalRegime.CAUTION,
            safe_haven_pressure=0.26,
            note=f"low impact policy headline {index}",
        )
        for index in range(9)
    ]

    state = decayed_political_state(rows, now=now)

    assert state.regime == PoliticalRegime.NORMAL
    assert state.safe_haven_pressure < 0.35


def test_no_recent_headline_returns_normal() -> None:
    now = datetime(2026, 4, 27, 12, 0, tzinfo=timezone.utc)
    state = decayed_political_state(
        [
            PoliticalRow(
                time=now - timedelta(days=5),
                regime=PoliticalRegime.HIGH,
                safe_haven_pressure=0.8,
                note="stale headline",
            )
        ],
        now=now,
    )

    assert state.regime == PoliticalRegime.NORMAL
