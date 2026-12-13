"""M2. Value Grounding: 질문 속 표현을 DB의 실제 값과 연결한다.

인덱스 구축(CPU)은 scripts/build_value_index.py로 미리 해둔다.
- 텍스트 컬럼의 distinct 값을 모은다 (너무 긴 값, 값이 너무 많은 컬럼은 제외)
- 토큰 역색인으로 후보를 좁힌 뒤 rapidfuzz로 질문 n-gram과의 유사도를 계산한다
"""
from __future__ import annotations

import pickle
import re
import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rapidfuzz import fuzz

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
STOPWORDS = set("""a an the of in on at to for from by with and or not is are was were be been
what which who whom whose how many much list give show find name names please among all any each
that this these those it its their there than then as do does did have has had per between""".split())


def tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class ValueIndex:
    db_id: str
    values: list[tuple[str, str, str]]          # (table, column, value)
    inverted: dict[str, list[int]]              # token -> value ids

    def search(self, text: str, top_k: int = 10, min_score: float = 85.0,
               max_values_per_column: int = 3) -> list[tuple[str, str, str, float]]:
        qtoks = [t for t in tokens(text) if t not in STOPWORDS]
        if not qtoks:
            return []
        cand_ids = set()
        for t in set(qtoks):
            ids = self.inverted.get(t)
            if ids and len(ids) < 5000:  # 너무 흔한 토큰은 후보를 폭발시키므로 건너뛴다
                cand_ids.update(ids)
        if not cand_ids:
            return []
        # 질문의 1~4 단어 n-gram과 비교
        words = tokens(text)
        grams = {" ".join(words[i:i + n]) for n in range(1, 5) for i in range(len(words) - n + 1)}
        quoted = re.findall(r"['\"]([^'\"]+)['\"]", text)
        grams.update(g.lower() for g in quoted)
        scored = []
        for vid in sorted(cand_ids):
            tab, col, val = self.values[vid]
            vl = val.lower()
            best = max((fuzz.ratio(vl, g) for g in grams if abs(len(g) - len(vl)) <= max(3, len(vl) // 2)),
                       default=0.0)
            if best >= min_score:
                scored.append((tab, col, val, best))
        # 점수가 같은 값들의 순서를 고정한다. 점수만으로 정렬하면 실행할 때마다 순서가 달라져서
        # 아래의 개수 제한에서 잘리는 값이 바뀌고, 같은 설정인데도 프롬프트가 달라진다.
        # 같은 값이 여러 컬럼에 있으면 첫 컬럼만 앞에 두고 나머지 컬럼은 뒤로 보낸다. 서로 다른 값이
        # 먼저 한 자리씩 차지하게 하려는 것이다. train 문항 1,800개로 비교했을 때 정답 SQL에 쓰인 값을
        # 찾는 비율이 이 규칙 93.9%, 가나다순 92.5%, 무작위 약 91.4%였다 (힌트 포함 기준).
        scored.sort(key=lambda x: (x[2], x[0], x[1]))
        nth: dict[str, int] = defaultdict(int)  # 같은 값이 몇 번째로 나왔는지
        keyed = []
        for x in scored:
            keyed.append(((-x[3], nth[x[2]], -len(x[2]), x[0], x[1], x[2]), x))
            nth[x[2]] += 1
        scored = [x for _, x in sorted(keyed, key=lambda k: k[0])]
        per_col = defaultdict(int)
        out = []
        for s in scored:
            key = (s[0], s[1])
            if per_col[key] >= max_values_per_column:
                continue
            per_col[key] += 1
            out.append(s)
            if len(out) >= top_k:
                break
        return out


def build_index(db_path: str, max_value_len: int = 80, max_distinct: int = 200_000) -> ValueIndex:
    db_id = Path(db_path).stem
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="replace")
    values: list[tuple[str, str, str]] = []
    inverted: dict[str, list[int]] = defaultdict(list)
    try:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        for t in tables:
            for _cid, c, ctype, *_ in conn.execute(f"PRAGMA table_info(`{t}`)"):
                if ctype and not any(k in ctype.upper() for k in ("TEXT", "CHAR", "CLOB", "VARCHAR")):
                    continue
                n = conn.execute(f"SELECT COUNT(DISTINCT `{c}`) FROM `{t}`").fetchone()[0]
                if n == 0 or n > max_distinct:
                    continue
                for (v,) in conn.execute(f"SELECT DISTINCT `{c}` FROM `{t}` WHERE `{c}` IS NOT NULL"):
                    if not isinstance(v, str) or not v.strip() or len(v) > max_value_len:
                        continue
                    vid = len(values)
                    values.append((t, c, v))
                    for tok in set(tokens(v)):
                        if tok not in STOPWORDS:
                            inverted[tok].append(vid)
    finally:
        conn.close()
    return ValueIndex(db_id=db_id, values=values, inverted=dict(inverted))


def save_index(idx: ValueIndex, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(idx, f)


_CACHE: dict[str, ValueIndex] = {}
_CACHE_LOCK = threading.Lock()


def load_index(index_dir: str | Path, db_id: str) -> ValueIndex | None:
    key = f"{index_dir}/{db_id}"
    idx = _CACHE.get(key)
    if idx is not None:
        return idx
    # 여러 스레드가 같은 인덱스를 동시에 읽지 않게 한다 (큰 인덱스는 수백 MB라 서로 느려지고 메모리도 겹쳐 쓴다)
    with _CACHE_LOCK:
        if key not in _CACHE:
            p = Path(index_dir) / f"{db_id}.pkl"
            if not p.exists():
                return None
            with open(p, "rb") as f:
                _CACHE[key] = pickle.load(f)
        return _CACHE[key]
