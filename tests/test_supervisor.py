from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from xauusd_system.supervisor import ProcessSupervisor, SupervisorConfig


class FakeProcess:
    next_pid = 1000

    def __init__(self, args, cwd=None, env=None, stdout=None, stderr=None, creationflags=0):
        self.args = args
        self.cwd = cwd
        self.env = env
        self.stdout = stdout
        self.stderr = stderr
        self.creationflags = creationflags
        self.pid = FakeProcess.next_pid
        FakeProcess.next_pid += 1
        self.exit_code = None
        self.terminated = False
        CREATED.append(self)

    def poll(self):
        return self.exit_code

    def terminate(self):
        self.terminated = True
        self.exit_code = 0

    def kill(self):
        self.terminated = True
        self.exit_code = -9


CREATED: list[FakeProcess] = []


def _workspace_tmp(name: str) -> Path:
    path = Path("data/runtime/test_supervisor") / f"{name}-{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_supervisor_starts_expected_services_and_writes_status(monkeypatch) -> None:
    tmp_path = _workspace_tmp("starts")
    CREATED.clear()
    monkeypatch.setattr("xauusd_system.supervisor.subprocess.Popen", FakeProcess)

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            log_dir=str(tmp_path / "logs"),
        )
    )

    supervisor.start_all()

    assert [service.spec.name for service in supervisor.services] == [
        "api",
        "data_monitor",
        "trader_long",
        "trader_short",
    ]
    assert len(CREATED) == 4
    assert CREATED[0].env["DEMO_LIVE_TRADING"] == "false"
    assert CREATED[0].env["LIVE_TRADING"] == "false"
    assert CREATED[0].env["PYTHONUNBUFFERED"] == "1"
    payload = json.loads((tmp_path / "supervisor_status.json").read_text(encoding="utf-8"))
    assert payload["services"]["api"]["running"] is True
    assert payload["services"]["trader_short"]["running"] is True

    supervisor.stop_all()


def test_supervisor_can_start_demo_live_ai_trader_loops(monkeypatch) -> None:
    tmp_path = _workspace_tmp("demo-live")
    CREATED.clear()
    monkeypatch.setattr("xauusd_system.supervisor.subprocess.Popen", FakeProcess)

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            log_dir=str(tmp_path / "logs"),
            demo_live=True,
            enable_ai=True,
            live_order_cooldown_seconds=600,
        )
    )

    supervisor.start_all()

    assert CREATED[0].env["DEMO_LIVE_TRADING"] == "true"
    assert CREATED[0].env["LIVE_TRADING"] == "true"
    trader_args = CREATED[2].args
    assert "--live-execution" in trader_args
    assert "--enable-ai" in trader_args
    assert "--live-order-cooldown-seconds" in trader_args
    assert "600" in trader_args

    supervisor.stop_all()


def test_supervisor_restarts_dead_service(monkeypatch) -> None:
    tmp_path = _workspace_tmp("restart")
    CREATED.clear()
    monkeypatch.setattr("xauusd_system.supervisor.subprocess.Popen", FakeProcess)
    monkeypatch.setattr("xauusd_system.supervisor.time.sleep", lambda seconds: None)

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            log_dir=str(tmp_path / "logs"),
        )
    )
    supervisor.start_all()
    first_api = CREATED[0]
    first_api.exit_code = 1

    supervisor.check_once()

    assert len(CREATED) == 5
    assert supervisor.services[0].process is CREATED[-1]
    assert supervisor.services[0].last_exit_code is None
    assert supervisor.services[0].restarts == 2

    supervisor.stop_all()


def test_supervisor_heartbeat_watchdog_restarts_stale_data_monitor(monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone

    tmp_path = _workspace_tmp("heartbeat")
    CREATED.clear()
    monkeypatch.setattr("xauusd_system.supervisor.subprocess.Popen", FakeProcess)
    monkeypatch.setattr("xauusd_system.supervisor.time.sleep", lambda seconds: None)

    status_path = tmp_path / "data_monitor_status.json"

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            log_dir=str(tmp_path / "logs"),
            data_monitor_status_path=str(status_path),
            data_monitor_stale_seconds=120,
            heartbeat_grace_seconds=0,
        )
    )
    supervisor.start_all()
    data_monitor_service = next(s for s in supervisor.services if s.spec.name == "data_monitor")
    first_proc = data_monitor_service.process
    assert first_proc is not None

    stale_time = datetime.now(timezone.utc) - timedelta(seconds=600)
    status_path.write_text(
        json.dumps({"updated_at": stale_time.isoformat(), "jobs": {}}),
        encoding="utf-8",
    )

    supervisor.check_once()

    assert first_proc.terminated is True, "stale process should have been terminated"
    assert data_monitor_service.process is not first_proc, "watchdog should replace the process"
    assert data_monitor_service.process is not None, "watchdog must restart, not leave dead"
    assert data_monitor_service.restarts == 2, "restart counter should advance"

    supervisor.stop_all()


def test_supervisor_heartbeat_skips_during_grace_period(monkeypatch) -> None:
    from datetime import datetime, timedelta, timezone

    tmp_path = _workspace_tmp("heartbeat-grace")
    CREATED.clear()
    monkeypatch.setattr("xauusd_system.supervisor.subprocess.Popen", FakeProcess)
    monkeypatch.setattr("xauusd_system.supervisor.time.sleep", lambda seconds: None)

    status_path = tmp_path / "data_monitor_status.json"

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            log_dir=str(tmp_path / "logs"),
            data_monitor_status_path=str(status_path),
            data_monitor_stale_seconds=60,
            heartbeat_grace_seconds=600,
        )
    )
    supervisor.start_all()
    data_monitor_service = next(s for s in supervisor.services if s.spec.name == "data_monitor")
    first_proc = data_monitor_service.process

    stale_time = datetime.now(timezone.utc) - timedelta(seconds=600)
    status_path.write_text(
        json.dumps({"updated_at": stale_time.isoformat()}),
        encoding="utf-8",
    )

    supervisor.check_once()

    assert data_monitor_service.process is first_proc, "grace period should suppress the watchdog"
    assert first_proc.terminated is False

    supervisor.stop_all()


def test_supervisor_lock_blocks_second_live_owner(monkeypatch) -> None:
    tmp_path = _workspace_tmp("lock-blocks")
    lock_path = tmp_path / "supervisor.lock"
    lock_path.write_text(json.dumps({"pid": 12345}), encoding="utf-8")
    monkeypatch.setattr("xauusd_system.supervisor._pid_is_running", lambda pid: pid == 12345)

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            lock_path=str(lock_path),
            log_dir=str(tmp_path / "logs"),
        )
    )

    try:
        supervisor.acquire_lock()
    except RuntimeError as exc:
        assert "supervisor already running" in str(exc)
    else:
        raise AssertionError("expected supervisor lock to reject second owner")


def test_supervisor_reclaims_stale_lock(monkeypatch) -> None:
    tmp_path = _workspace_tmp("lock-reclaims")
    lock_path = tmp_path / "supervisor.lock"
    lock_path.write_text(json.dumps({"pid": 12345}), encoding="utf-8")
    monkeypatch.setattr("xauusd_system.supervisor._pid_is_running", lambda pid: False)

    supervisor = ProcessSupervisor(
        SupervisorConfig(
            status_path=str(tmp_path / "supervisor_status.json"),
            lock_path=str(lock_path),
            log_dir=str(tmp_path / "logs"),
        )
    )

    supervisor.acquire_lock()

    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    assert payload["pid"] != 12345

    supervisor.release_lock()
    assert not lock_path.exists()
