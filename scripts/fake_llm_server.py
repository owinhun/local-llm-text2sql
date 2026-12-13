"""GPU 없이 실행 경로 전체를 점검하기 위한 가짜 LLM 서버 (OpenAI 호환 API 흉내).

    python scripts/fake_llm_server.py --split traindev --port 8999
    python scripts/fake_llm_server.py --split traindev --port 8999 --style messy

질문에 해당하는 정답 SQL을 그대로 돌려준다. 그래서 이 서버로 실험을 돌리면 EX가 100%가 나와야 하고,
그렇지 않으면 실행 스크립트, 프롬프트 구성, SQL 추출, 평가 중 어딘가에 문제가 있다는 뜻이다.
--style messy 는 정답을 실제 모델이 낼 법한 여러 형태(다른 언어 태그, 예시 출력 블록, 앞뒤 설명 등)로
감싸서 돌려준다. SQL 추출이 이런 형태를 견디는지 확인하는 용도다.
보통은 scripts/smoke_test.sh가 이 서버를 띄우고 끈다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s.data import load_split  # noqa: E402
from t2s.modules import schema_linking as sl  # noqa: E402
from t2s.schema import load_schema  # noqa: E402

EXAMPLES = []
OPTS = {"style": "plain", "name": "coder7b", "delay": 0.0}

# 실제 모델이 낼 법한 응답 형태들. {sql} 자리에 정답이 들어간다.
MESSY = [
    "Here is the query.\n```sql\n{sql}\n```",
    "```sqlite\n{sql}\n```",
    "```\n{sql};\n```",
    "```sql\n{sql}\n```\nThis query returns something like:\n```\nname | value\n-----|------\nA    | 1\n```",
    "First attempt:\n```sql\nSELECT 1\n```\nThat is not right. Corrected query:\n```sql\n{sql}\n```",
    "```sql\n-- final answer\n{sql}\n```",
    "<think>\nI should SELECT something.\n</think>\n```SQL\n{sql}\n```",
]


def wrap(sql: str, question: str) -> str:
    if OPTS["style"] != "messy":
        return f"Here is the query.\n```sql\n{sql}\n```"
    return MESSY[sum(question.encode()) % len(MESSY)].format(sql=sql)


def answer(messages: list[dict]) -> str:
    user = messages[-1]["content"]
    # 긴 질문부터 맞춰 본다 (한 질문이 다른 질문의 일부인 경우를 피하려고)
    for e in EXAMPLES:
        if e.question in user:
            if "List the tables and columns" in user:
                gold = sl.gold_schema_items(e.gold_sql, load_schema(e.db_path))
                return json.dumps({k: sorted(v) for k, v in gold.items()})
            return wrap(e.gold_sql, e.question)
    return "```sql\nSELECT 1\n```"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 요청마다 로그를 찍지 않는다
        pass

    def _send(self, obj: dict):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": OPTS["name"], "object": "model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if OPTS["delay"]:
            time.sleep(OPTS["delay"])
        text = answer(req["messages"])
        n = int(req.get("n") or 1)
        ptok = sum(len(m["content"]) for m in req["messages"]) // 4
        self._send({
            "id": "fake", "object": "chat.completion", "model": req.get("model", "fake"),
            "choices": [{"index": i, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}} for i in range(n)],
            "usage": {"prompt_tokens": ptok, "completion_tokens": n * (len(text) // 4),
                      "total_tokens": ptok + n * (len(text) // 4)},
        })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="traindev")
    ap.add_argument("--port", type=int, default=8999)
    ap.add_argument("--style", default="plain", choices=["plain", "messy"])
    ap.add_argument("--name", default="coder7b", help="/v1/models 에서 알려줄 모델 이름")
    ap.add_argument("--delay", type=float, default=0.0, help="요청마다 기다리는 시간(초). 중단과 재개 시험용")
    args = ap.parse_args()
    OPTS.update(style=args.style, name=args.name, delay=args.delay)
    EXAMPLES.extend(sorted(load_split(args.split), key=lambda e: -len(e.question)))
    print(f"[fake-llm] {len(EXAMPLES)} questions from {args.split}, port {args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
