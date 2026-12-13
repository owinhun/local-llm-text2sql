"""few-shot 예시 검색: 지금 질문과 비슷한 train 문항 몇 개를 골라 프롬프트에 예시로 넣는다.

**아직 구현하지 않은 확장이다. select_examples()가 비어 있다.** 나머지 연결은 되어 있다.
  - 설정: configs/todo/opt_fewshot.yaml (pipeline.fewshot_k 가 1 이상이면 켜진다)
  - 호출: Pipeline.run() 이 select_examples(ex, pool, k) 를 부르고, 받은 예시를 prompts.generate_messages() 의
    fewshot 인자로 넘긴다. 예시는 질문 앞에 "user: 예시 질문 / assistant: 예시 SQL" 대화로 들어간다
  - 예시 후보(pool): load_pool() 이 train 문항을 읽어 준다 (dev 문항은 들어 있지 않다. 정답이 새면 안 된다)
  - 테스트: tests/test_fewshot.py (연결만 확인한다. 고르는 방법의 테스트는 구현할 때 더한다)

구현할 때 정할 것:
  1. 무엇으로 "비슷하다"를 잴 것인가: 겹치는 단어 수, BM25, 문장 임베딩의 코사인 유사도 등
  2. 예시에 무엇을 보여줄 것인가: 질문과 SQL만, 또는 그 예시의 스키마까지 (스키마는 수천 토큰이라 길어진다)
  3. 몇 개를 넣을 것인가 (k), 같은 DB의 예시만 쓸 것인가 (dev의 DB는 train에 없으므로 여기서는 늘 다른 DB다)
  4. 매번 9,428문항을 다시 계산하지 않도록 무엇을 미리 계산해 둘 것인가

구현한 뒤: configs/todo/opt_fewshot.yaml 을 configs/exp/ 로 옮기고, 결과표의 5번 줄과 비교한다.
"""
from __future__ import annotations

from functools import lru_cache

from ..data import Example, load_split


@lru_cache(maxsize=2)
def load_pool(split: str = "train") -> tuple[Example, ...]:
    """예시 후보. 한 번만 읽는다."""
    return tuple(load_split(split))


def as_shot(ex: Example) -> dict:
    """후보 문항 하나를 프롬프트에 넣을 형태로 바꾼다 (prompts.generate_messages 의 fewshot 항목)."""
    return {"user": f"### Question\n{ex.question}", "sql": ex.gold_sql}


def select_examples(ex: Example, pool: tuple[Example, ...], k: int) -> list[dict]:
    """질문 ex 와 비슷한 후보 k개를 골라 as_shot() 형태의 목록으로 돌려준다.

    지켜야 할 것: 돌려주는 개수는 k 이하, ex 자신(같은 질문)은 고르지 않는다.
    """
    raise NotImplementedError("few-shot 예시 검색은 아직 구현하지 않았습니다 (src/t2s/modules/fewshot.py 의 select_examples())")
