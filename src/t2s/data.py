"""BIRD 데이터 로더."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Example:
    question_id: int
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    difficulty: str
    db_path: str
    extra: dict = field(default_factory=dict)


def _abs(p: str) -> str:
    return p if Path(p).is_absolute() else str(PROJECT_ROOT / p)


def load_paths(path: str | Path | None = None) -> dict:
    """데이터 위치. configs/paths.local.yaml(git에 올리지 않는 이 컴퓨터 전용 설정)이 있으면 그것을 쓴다.
    상대 경로는 프로젝트 폴더 기준이다."""
    if path is None:
        local = PROJECT_ROOT / "configs" / "paths.local.yaml"
        path = local if local.exists() else PROJECT_ROOT / "configs" / "paths.yaml"
    with open(path) as f:
        paths = yaml.safe_load(f)
    for cfg in paths.get("splits", {}).values():
        cfg["questions"] = _abs(cfg["questions"])
        cfg["db_root"] = _abs(cfg["db_root"])
    if paths.get("value_index_dir"):
        paths["value_index_dir"] = _abs(paths["value_index_dir"])
    return paths


def db_path_of(db_root: str | Path, db_id: str) -> str:
    return str(Path(db_root) / db_id / f"{db_id}.sqlite")


def load_split(split: str, paths: dict | None = None, limit: int | None = None) -> list[Example]:
    paths = paths or load_paths()
    cfg = paths["splits"][split]
    qpath = Path(cfg["questions"])
    with open(qpath) as f:
        text = f.read()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:  # jsonl (한 줄에 한 문항)
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    out = []
    for i, r in enumerate(raw):
        out.append(
            Example(
                question_id=r.get("question_id", i),
                db_id=r["db_id"],
                question=r["question"],
                evidence=r.get("evidence", "") or "",
                gold_sql=r.get("SQL") or r.get("query") or "",
                difficulty=r.get("difficulty", "unknown"),
                db_path=db_path_of(cfg["db_root"], r["db_id"]),
            )
        )
        if limit and len(out) >= limit:
            break
    return out


def read_jsonl(path: str | Path) -> list[dict]:
    """jsonl을 읽는다. 강제 종료 등으로 마지막 줄이 쓰다 만 상태면 그 줄만 건너뛴다."""
    lines = Path(path).read_text().splitlines()
    out = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"[주의] {path}: 마지막 줄이 잘려 있어 건너뜁니다")
                break
            raise ValueError(f"{path}: {i + 1}번째 줄을 읽을 수 없습니다") from None
    return out
