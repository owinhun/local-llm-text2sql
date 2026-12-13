"""동작 확인용 문항 셋을 BIRD train에서 뽑는다.

    python scripts/make_devset.py            # data/traindev_200.json 생성

왜 필요한가
- dev를 보면서 프롬프트나 코드를 고치면 최종 점수가 실제보다 좋게 나온다.
- 그래서 동작 확인과 프롬프트 수정은 이 셋으로만 하고, dev는 결과표를 낼 때만 돌린다.
- train은 dev와 DB가 겹치지 않는다 (아래에서 확인하고 겹치면 중단한다).

고르는 기준
- 정답 SQL이 제한 시간 안에 실행되고 결과가 비어 있지 않은 문항
- DB 파일이 너무 크지 않은 것 (value 인덱스를 빨리 만들 수 있도록)
- DB마다 최대 per_db 문항으로 고르게

few-shot 예시를 train에서 뽑게 되면, 이 셋에 들어간 문항은 예시 후보에서 빼야 한다.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import PROJECT_ROOT, db_path_of, load_paths  # noqa: E402
from t2s.sqlexec import execute  # noqa: E402


def _check(args):
    db_path, sql, timeout = args
    r = execute(db_path, sql, timeout=timeout, max_rows=5)
    return "ok" if (r.ok and r.rows) else ("empty" if r.ok else ("timeout" if r.timeout else "error"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--per-db", type=int, default=8)
    ap.add_argument("--max-db-mb", type=float, default=300.0)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    paths = load_paths()
    train_cfg, dev_cfg = paths["splits"]["train"], paths["splits"]["dev"]
    train = json.load(open(train_cfg["questions"]))
    dev_dbs = {d["db_id"] for d in json.load(open(dev_cfg["questions"]))}
    train_dbs = {t["db_id"] for t in train}
    overlap = dev_dbs & train_dbs
    if overlap:
        sys.exit(f"train과 dev의 DB가 겹칩니다: {sorted(overlap)}")

    size_mb = {d: Path(db_path_of(train_cfg["db_root"], d)).stat().st_size / 1e6 for d in train_dbs}
    small = {d for d, s in size_mb.items() if s <= args.max_db_mb}
    print(f"train DB {len(train_dbs)}개 중 {args.max_db_mb:.0f}MB 이하 {len(small)}개 사용 (dev와 겹치는 DB 없음)")

    order = [i for i in range(len(train)) if train[i]["db_id"] in small]
    random.Random(args.seed).shuffle(order)

    picked, per_db, status = [], Counter(), Counter()
    pos = 0
    with ProcessPoolExecutor(args.workers) as pool:
        while len(picked) < args.n and pos < len(order):
            batch = order[pos:pos + 200]
            pos += len(batch)
            jobs = [(db_path_of(train_cfg["db_root"], train[i]["db_id"]), train[i]["SQL"], args.timeout)
                    for i in batch]
            for i, st in zip(batch, pool.map(_check, jobs)):  # map은 순서를 지키므로 결과가 항상 같다
                status[st] += 1
                db = train[i]["db_id"]
                if st != "ok" or per_db[db] >= args.per_db or len(picked) >= args.n:
                    continue
                per_db[db] += 1
                r = train[i]
                picked.append({"question_id": i, "db_id": db, "question": r["question"],
                               "evidence": r.get("evidence", ""), "SQL": r["SQL"], "difficulty": "unknown"})

    out = Path(args.out) if args.out else PROJECT_ROOT / "data" / f"traindev_{args.n}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(picked, indent=1, ensure_ascii=False))
    print(f"검사한 문항의 정답 SQL 상태: {dict(status)}")
    print(f"{len(picked)}문항, DB {len(per_db)}개 -> {out}")


if __name__ == "__main__":
    main()
