"""SQLite 스키마 추출과 프롬프트용 렌더링."""
from __future__ import annotations

import csv
import io
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class Column:
    name: str
    type: str
    is_pk: bool = False
    description: str = ""
    value_description: str = ""
    samples: list = field(default_factory=list)


@dataclass
class Table:
    name: str
    columns: list[Column]
    foreign_keys: list[tuple[str, str, str]] = field(default_factory=list)  # (col, ref_table, ref_col)


@dataclass
class Schema:
    db_id: str
    tables: list[Table]

    def table(self, name: str) -> Table | None:
        for t in self.tables:
            if t.name.lower() == name.lower():
                return t
        return None


@lru_cache(maxsize=None)
def _needs_quote(name: str) -> bool:
    if not name or not name.replace("_", "").isalnum() or name[0].isdigit():
        return True
    # 예약어인지는 SQLite에 직접 물어본다. order, group, index 같은 이름은 그대로 쓰면 문법 오류다.
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(f"CREATE TABLE probe ({name} INTEGER)")
        return False
    except sqlite3.Error:
        return True
    finally:
        conn.close()


def q(name: str) -> str:
    """식별자 인용. 공백이나 특수문자가 있거나 예약어면 백틱으로 감싼다."""
    return f"`{name}`" if _needs_quote(name) else name


def _read_csv(path: Path) -> list[dict]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return list(csv.DictReader(io.StringIO(text)))


def _load_descriptions(db_dir: Path) -> dict[str, dict[str, dict]]:
    """database_description/*.csv -> {table_lower: {col_lower: row}}"""
    out: dict[str, dict[str, dict]] = {}
    desc_dir = db_dir / "database_description"
    if not desc_dir.exists():
        return out
    for p in desc_dir.glob("*.csv"):
        rows = {}
        for r in _read_csv(p):
            r = {(k or "").strip(): (v or "").strip() for k, v in r.items()}
            name = r.get("original_column_name", "")
            if name:
                rows[name.lower()] = r
        out[p.stem.lower()] = rows
    return out


@lru_cache(maxsize=None)
def load_schema(db_path: str, n_samples: int = 3, sample_max_len: int = 60) -> Schema:
    db_dir = Path(db_path).parent
    descs = _load_descriptions(db_dir)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="replace")
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        tables = []
        for tname in names:
            cols = []
            tdesc = descs.get(tname.lower(), {})
            for _cid, cname, ctype, _nn, _dflt, pk in conn.execute(f"PRAGMA table_info(`{tname}`)"):
                d = tdesc.get(cname.lower(), {})
                samples = []
                if n_samples:
                    try:
                        samples = [r[0] for r in conn.execute(
                            f"SELECT DISTINCT `{cname}` FROM `{tname}` WHERE `{cname}` IS NOT NULL LIMIT {n_samples}")]
                        samples = [s if not isinstance(s, str) or len(s) <= sample_max_len
                                   else s[:sample_max_len] + "..." for s in samples]
                    except sqlite3.Error:
                        pass
                cols.append(Column(
                    name=cname, type=(ctype or "").upper(), is_pk=bool(pk),
                    description=d.get("column_description", ""),
                    value_description=d.get("value_description", ""),
                    samples=samples,
                ))
            fks = [(r[3], r[2], r[4]) for r in conn.execute(f"PRAGMA foreign_key_list(`{tname}`)")]
            tables.append(Table(name=tname, columns=cols, foreign_keys=fks))
        db_id = Path(db_path).stem
        return Schema(db_id=db_id, tables=tables)
    finally:
        conn.close()


def render_schema(
    schema: Schema,
    keep: dict[str, set[str]] | None = None,
    with_samples: bool = True,
    with_desc: bool = True,
    extra_values: dict[tuple[str, str], list[str]] | None = None,
) -> str:
    """CREATE TABLE 형태로 렌더링한다.

    keep: {table_lower: {col_lower, ...}}. None이면 전체 스키마. 주어지면 해당 테이블/컬럼만 남기되
          PK와 FK 컬럼은 join을 위해 항상 남긴다.
    extra_values: value retrieval 결과 {(table_lower, col_lower): [값, ...]}
    """
    extra_values = extra_values or {}
    blocks = []
    for t in schema.tables:
        tl = t.name.lower()
        if keep is not None and tl not in keep:
            continue
        fk_cols = {c.lower() for c, _, _ in t.foreign_keys}
        entries = []  # (정의, 주석)
        for c in t.columns:
            cl = c.name.lower()
            if keep is not None and keep[tl] and cl not in keep[tl] and not c.is_pk and cl not in fk_cols:
                continue
            comment = []
            if with_desc and c.description and c.description.lower() != c.name.lower():
                comment.append(c.description)
            if with_desc and c.value_description:
                comment.append(f"values: {c.value_description}")
            if with_samples and c.samples:
                comment.append("e.g. " + ", ".join(repr(s) for s in c.samples))
            if (tl, cl) in extra_values:
                comment.append("matched values: " + ", ".join(repr(v) for v in extra_values[(tl, cl)]))
            pk = " PRIMARY KEY" if c.is_pk else ""
            entries.append((f"  {q(c.name)} {c.type}{pk}".rstrip(),
                            " | ".join(x.replace("\n", " ") for x in comment)))
        for col, rt, rc in t.foreign_keys:
            if keep is None or rt.lower() in keep:
                ref = f"{q(rt)}({q(rc)})" if rc else q(rt)
                entries.append((f"  FOREIGN KEY ({q(col)}) REFERENCES {ref}", ""))
        lines = []
        for i, (definition, comment) in enumerate(entries):
            line = definition + ("," if i < len(entries) - 1 else "")  # 쉼표는 주석 앞에 둔다
            if comment:
                line += "  -- " + comment
            lines.append(line)
        blocks.append(f"CREATE TABLE {q(t.name)} (\n" + "\n".join(lines) + "\n);")
    return "\n\n".join(blocks)


def render_schema_names(
    schema: Schema,
    keep: dict[str, set[str]] | None = None,
    extra_values: dict[tuple[str, str], list[str]] | None = None,
) -> str:
    """테이블과 컬럼 이름만 나열한다 (타입, 키, 설명, 예시값 없음).

    가장 단순한 스키마 표현으로, 결과표의 출발점이다. 같은 형식을 쓴 공개 수치
    (arXiv 2606.29733: Qwen2.5-Coder-7B가 BIRD dev에서 42.6%)와 비교해서
    실험 장치가 제대로 동작하는지 확인하는 데에도 쓴다.
    """
    extra_values = extra_values or {}
    lines, matched = [], []
    for t in schema.tables:
        tl = t.name.lower()
        if keep is not None and tl not in keep:
            continue
        cols = [c for c in t.columns if keep is None or not keep[tl] or c.name.lower() in keep[tl]]
        lines.append(f"{q(t.name)}({', '.join(q(c.name) for c in cols)})")
        for c in t.columns:
            vals = extra_values.get((tl, c.name.lower()))
            if vals:
                matched.append(f"{q(t.name)}.{q(c.name)}: " + ", ".join(repr(v) for v in vals))
    text = "\n".join(lines)
    if matched:
        text += "\n\nMatched values:\n" + "\n".join(matched)
    return text
