"""프롬프트 템플릿. 실험 중 바꾸면 결과에 영향을 주므로 버전을 붙여 관리한다."""
from __future__ import annotations

PROMPT_VERSION = "v1"

SYSTEM = (
    "You are an expert SQLite developer. Given a database schema and a question, "
    "write one SQLite query that answers the question. "
    "Return only the SQL inside a ```sql code block."
)

GENERATE = """### Database schema
{schema}
{evidence_block}
### Question
{question}

Write the SQLite query. Use only the tables and columns in the schema. \
Select only the columns the question asks for.
"""

EVIDENCE_BLOCK = """
### External knowledge
{evidence}
"""

REPAIR = """### Database schema
{schema}
{evidence_block}
### Question
{question}

### Previous SQL
```sql
{sql}
```

### Execution feedback
{feedback}

The previous SQL is wrong or suspicious. Fix it and return the corrected SQLite query \
in a ```sql code block.
"""

SCHEMA_LINK = """### Database schema
{schema}
{evidence_block}
### Question
{question}

List the tables and columns needed to write a SQL query for the question. \
Answer in JSON only, in the form {{"table_name": ["column", ...], ...}}.
"""


def evidence_block(evidence: str, use: bool) -> str:
    return EVIDENCE_BLOCK.format(evidence=evidence) if use and evidence else ""


def generate_messages(schema: str, question: str, evidence: str, use_evidence: bool,
                      fewshot: list[dict] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot or []:
        msgs.append({"role": "user", "content": ex["user"]})
        msgs.append({"role": "assistant", "content": f"```sql\n{ex['sql']}\n```"})
    msgs.append({"role": "user", "content": GENERATE.format(
        schema=schema, question=question, evidence_block=evidence_block(evidence, use_evidence))})
    return msgs


def repair_messages(schema: str, question: str, evidence: str, use_evidence: bool,
                    sql: str, feedback: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": REPAIR.format(
            schema=schema, question=question, evidence_block=evidence_block(evidence, use_evidence),
            sql=sql, feedback=feedback)},
    ]


def schema_link_messages(schema: str, question: str, evidence: str, use_evidence: bool) -> list[dict]:
    return [
        {"role": "system", "content": "You are an expert database analyst."},
        {"role": "user", "content": SCHEMA_LINK.format(
            schema=schema, question=question, evidence_block=evidence_block(evidence, use_evidence))},
    ]
