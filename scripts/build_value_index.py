"""value grounding용 인덱스를 DB별로 미리 만든다 (CPU 작업).

    python scripts/build_value_index.py --split dev
    python scripts/build_value_index.py --split traindev

해당 split의 문항이 실제로 쓰는 DB만 만든다. 이미 있는 인덱스는 건너뛴다(--force로 다시 생성).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import db_path_of, load_paths, load_split  # noqa: E402
from t2s.modules.value_index import build_index, save_index  # noqa: E402


def _one(args):
    db_path, out = args
    t0 = time.time()
    idx = build_index(db_path)
    save_index(idx, out)
    return idx.db_id, len(idx.values), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    paths = load_paths()
    db_root = Path(paths["splits"][args.split]["db_root"])
    out_dir = Path(paths["value_index_dir"])
    db_ids = sorted({e.db_id for e in load_split(args.split, paths)})
    jobs = [(db_path_of(db_root, d), out_dir / f"{d}.pkl") for d in db_ids
            if args.force or not (out_dir / f"{d}.pkl").exists()]
    print(f"{args.split}: DB {len(db_ids)}개 중 {len(jobs)}개 인덱싱")
    with ProcessPoolExecutor(args.workers) as pool:
        for db_id, n, sec in pool.map(_one, jobs):
            print(f"{db_id:28s} values={n:>8d}  {sec:6.1f}s")


if __name__ == "__main__":
    main()
