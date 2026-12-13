"""읽기 전용 SQLite 실행기 (타임아웃 포함)."""
from __future__ import annotations

import atexit
import multiprocessing as mp
import re
import sqlite3
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass


@dataclass
class ExecResult:
    ok: bool
    rows: list | None = None
    error: str | None = None
    elapsed: float = 0.0
    timeout: bool = False
    columns: list | None = None  # 결과의 컬럼 이름 (화면에 표로 보여줄 때 쓴다)

    @property
    def empty(self) -> bool:
        return self.ok and not self.rows


# 문장 앞의 공백과 주석
_LEAD_RE = re.compile(r"(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/)*", re.S)
_READ_RE = re.compile(r"(?:SELECT|WITH|VALUES)\b", re.I)


def is_read_query(sql: str) -> bool:
    """SELECT(또는 WITH, VALUES)로 시작하는 문장인가."""
    return bool(_READ_RE.match(sql, _LEAD_RE.match(sql).end()))


def execute(db_path: str, sql: str, timeout: float = 30.0, max_rows: int | None = None) -> ExecResult:
    """읽기 전용(mode=ro)으로 열어서 실행한다.

    쓰기 쿼리는 DB 수준에서 실패한다. 다만 mode=ro는 ATTACH나 VACUUM INTO처럼 다른 파일을 만드는
    문장까지는 막지 못하므로, 조회 문장이 아니면 실행하지 않는다.
    """
    start = time.time()
    if not is_read_query(sql):
        return ExecResult(ok=False, error="only a single SELECT statement is allowed")
    deadline = start + timeout
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.text_factory = lambda b: b.decode(errors="replace")
        # 일정 VM 명령마다 호출되며, 0이 아닌 값을 반환하면 실행이 중단된다.
        # 간격이 짧으면 콜백이 너무 자주 불려서, 다른 스레드가 파이썬 코드를 돌리는 동안 쿼리가 크게 느려진다.
        conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 1_000_000)
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows) if max_rows else cur.fetchall()
        columns = [d[0] for d in cur.description] if cur.description else []
        return ExecResult(ok=True, rows=rows, elapsed=time.time() - start, columns=columns)
    except sqlite3.OperationalError as e:
        timed_out = "interrupted" in str(e)
        return ExecResult(ok=False, error="timeout" if timed_out else str(e),
                          elapsed=time.time() - start, timeout=timed_out)
    except Exception as e:  # noqa: BLE001 - 어떤 오류든 문자열로 돌려준다
        return ExecResult(ok=False, error=f"{type(e).__name__}: {e}", elapsed=time.time() - start)
    finally:
        if conn is not None:
            conn.close()


# ---- 별도 프로세스에서 실행 ---------------------------------------------------
# 스레드 여러 개가 SQLite를 직접 돌리면 쿼리들이 서로를 막는다. dev 정답 SQL로 잰 결과
# 끝나지 않는 쿼리 8개가 도는 동안 정상 쿼리 400개가 1.9초가 아니라 21초 걸렸다.
# 그러면 맞는 SQL이 타임아웃으로 처리되어 수정 단계가 엉뚱하게 불린다. 그래서 요청을 스레드로
# 병렬 처리하는 실행 스크립트는 SQL만큼은 프로세스 풀에서 돌린다.
_POOL: ProcessPoolExecutor | None = None
_POOL_WORKERS = 0
_POOL_LOCK = threading.Lock()


def start_pool(workers: int = 16) -> None:
    """프로세스 풀을 만들고 작업 프로세스가 모두 뜰 때까지 기다린다 (첫 쿼리들이 기동 시간을 떠안지 않도록)."""
    global _POOL, _POOL_WORKERS
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
            _POOL_WORKERS = workers
            for f in [_POOL.submit(time.sleep, 0.3) for _ in range(workers)]:
                f.result()


def stop_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.shutdown(wait=False, cancel_futures=True)
            _POOL = None


atexit.register(stop_pool)


def _replace_broken_pool(broken: ProcessPoolExecutor) -> None:
    global _POOL
    with _POOL_LOCK:
        if _POOL is broken:  # 다른 스레드가 이미 바꿨으면 그대로 둔다
            _POOL = ProcessPoolExecutor(_POOL_WORKERS, mp_context=mp.get_context("spawn"))


def execute_in_pool(db_path: str, sql: str, timeout: float = 30.0, max_rows: int | None = None) -> ExecResult:
    """start_pool()을 불러 두었으면 별도 프로세스에서, 아니면 현재 스레드에서 실행한다."""
    pool = _POOL
    if pool is None:
        return execute(db_path, sql, timeout=timeout, max_rows=max_rows)
    try:
        return pool.submit(execute, db_path, sql, timeout, max_rows).result()
    except BrokenProcessPool:
        # 작업 프로세스가 죽은 경우(메모리 부족 등). 풀을 새로 만들고 이 쿼리는 실패로 돌려준다.
        _replace_broken_pool(pool)
        return ExecResult(ok=False, error="sql worker crashed")


def format_rows(rows: list | None, limit: int = 5, max_chars: int = 500) -> str:
    """repair 프롬프트 등에 넣을 짧은 결과 미리보기."""
    if rows is None:
        return "(no result)"
    if not rows:
        return "(empty result)"
    text = "\n".join(str(r) for r in rows[:limit])
    if len(rows) > limit:
        text += f"\n... ({len(rows)} rows total)"
    return text[:max_chars]
