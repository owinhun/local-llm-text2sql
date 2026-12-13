"""M1. Schema Linking: 질문에 필요한 테이블과 컬럼만 고른다.

전략
- none   : 전체 스키마 사용 (baseline)
- llm    : LLM에게 필요한 테이블/컬럼을 JSON으로 고르게 함
- oracle : 정답 SQL에서 쓰인 테이블/컬럼 (상한선 분석용, 실제 성능 보고에는 쓰지 않음)
"""
from __future__ import annotations

import json
import re

import sqlglot
from sqlglot import exp

from .. import prompts
from ..llm import LLMClient, UsageMeter
from ..schema import Schema, render_schema

Keep = dict[str, set[str]]


def gold_schema_items(sql: str, schema: Schema) -> Keep:
    """정답 SQL에서 실제로 쓰인 (테이블, 컬럼)을 뽑는다. 평가와 oracle 실험용."""
    keep: Keep = {}
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:  # noqa: BLE001
        return keep
    table_names = {t.name.lower() for t in schema.tables}
    alias_map = {}
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if name in table_names:
            keep.setdefault(name, set())
            alias_map[(t.alias_or_name or name).lower()] = name
    for c in tree.find_all(exp.Column):
        col = c.name.lower()
        tbl = (c.table or "").lower()
        if tbl and tbl in alias_map:
            keep[alias_map[tbl]].add(col)
            continue
        # 테이블 지정이 없으면 해당 컬럼을 가진 테이블에 붙인다
        for t in schema.tables:
            if t.name.lower() in keep and any(col == x.name.lower() for x in t.columns):
                keep[t.name.lower()].add(col)
    return keep


def _normalize(raw: dict, schema: Schema) -> Keep:
    keep: Keep = {}
    for tname, cols in raw.items():
        t = schema.table(str(tname).strip("`\" "))
        if t is None:
            continue
        valid = {c.name.lower() for c in t.columns}
        sel = {str(c).strip("`\" ").lower() for c in (cols or [])} & valid
        # 컬럼을 하나도 고르지 않았거나 모두 틀렸으면 그 테이블의 컬럼 전체를 쓴다
        keep[t.name.lower()] = sel or valid
    return keep


def llm_link(client: LLMClient, schema: Schema, question: str, evidence: str, use_evidence: bool,
             meter: UsageMeter | None = None) -> Keep | None:
    msgs = prompts.schema_link_messages(render_schema(schema), question, evidence, use_evidence)
    r = client.chat(msgs, temperature=0.0, max_tokens=512)
    if meter:
        meter.add(r)
    text = re.sub(r"<think>.*?</think>", "", r.texts[0], flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        keep = _normalize(json.loads(m.group(0)), schema)
    except (json.JSONDecodeError, AttributeError):
        return None
    return keep or None


def linking_scores(pred: Keep | None, gold: Keep) -> dict:
    """테이블/컬럼 단위 recall, precision. pred가 None이면 전체 스키마를 쓴 것으로 본다."""
    if pred is None:
        return {"table_recall": 1.0, "column_recall": 1.0, "table_precision": None, "column_precision": None}
    gt, pt = set(gold), set(pred)
    gc = {(t, c) for t, cs in gold.items() for c in cs}
    pc = {(t, c) for t, cs in pred.items() for c in cs}
    def ratio(a, b):
        return len(a & b) / len(b) if b else 1.0
    return {"table_recall": ratio(pt, gt), "column_recall": ratio(pc, gc),
            "table_precision": ratio(gt, pt), "column_precision": ratio(gc, pc)}
