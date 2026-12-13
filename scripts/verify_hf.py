"""받은 Hugging Face 파일이 원본과 같은지 검증한다 (크기 + 해시).

    python scripts/verify_hf.py Qwen/Qwen2.5-Coder-7B-Instruct models/Qwen2.5-Coder-7B-Instruct
    python scripts/verify_hf.py birdsql/bird_mini_dev data/bird/mini_dev --repo-type dataset

- LFS 파일(모델 가중치 등): sha256 비교
- 일반 파일: git blob sha1 비교
가중치가 조용히 깨져 있으면 실험 결과 전체가 틀어지므로, 실험 전에 한 번 돌린다.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi


def file_hash(path: Path, algo: str, prefix: bytes = b"") -> str:
    h = hashlib.new(algo)
    h.update(prefix)
    with open(path, "rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def check(local_dir: Path, sib) -> tuple[str, str]:
    p = local_dir / sib.rfilename
    if not p.exists():
        return sib.rfilename, "MISSING"
    size = p.stat().st_size
    if sib.size is not None and size != sib.size:
        return sib.rfilename, f"SIZE MISMATCH local={size} remote={sib.size}"
    if sib.lfs is not None:
        expected = sib.lfs["sha256"] if isinstance(sib.lfs, dict) else sib.lfs.sha256
        actual = file_hash(p, "sha256")
    else:
        expected = sib.blob_id
        actual = file_hash(p, "sha1", prefix=f"blob {size}\0".encode())
    return sib.rfilename, "OK" if actual == expected else f"HASH MISMATCH local={actual[:12]} remote={expected[:12]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("local_dir")
    ap.add_argument("--repo-type", default="model")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    info = HfApi().repo_info(args.repo, repo_type=args.repo_type, files_metadata=True)
    local = Path(args.local_dir)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda s: check(local, s), info.siblings))
    bad = [(n, r) for n, r in results if r != "OK"]
    for n, r in sorted(results):
        print(f"{r:8s} {n}" if r == "OK" else f"!! {n}: {r}")
    print(f"\n{len(results) - len(bad)}/{len(results)} files verified ({args.repo} @ {info.sha[:8]})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
