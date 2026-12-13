"""실험 실행: config에 따라 파이프라인을 돌리고 예측을 jsonl로 저장한다.

예시:
    python scripts/run.py --model coder7b --config configs/exp/r1_names.yaml --split traindev --limit 50
    python scripts/run.py --model coder7b --config configs/exp/r1_names.yaml --split dev

- 같은 출력 파일이 있으면 이미 끝난 문항은 건너뛴다 (중단 후 같은 명령으로 재개).
- 설정이나 코드가 바뀐 뒤에는 이전 결과에 이어 쓰지 않는다. --overwrite로 처음부터 다시 돌린다.
- Ctrl-C를 한 번 누르면 진행 중인 요청만 마무리해서 저장하고 끝낸다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2s import sqlexec  # noqa: E402
from t2s.data import PROJECT_ROOT, load_paths, load_split, read_jsonl  # noqa: E402
from t2s.llm import FIXED_SAMPLING, make_client  # noqa: E402
from t2s.modules.value_index import load_index  # noqa: E402
from t2s.pipeline import Pipeline, PipelineConfig, trace_to_dict  # noqa: E402
from t2s.prompts import PROMPT_VERSION  # noqa: E402
from t2s.schema import load_schema  # noqa: E402


def code_hash() -> str:
    """파이프라인 코드(src/t2s)의 지문. 프롬프트나 추출 방식을 고치면 값이 바뀐다."""
    h = hashlib.sha256()
    for p in sorted((PROJECT_ROOT / "src" / "t2s").rglob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def run_signature(pcfg: PipelineConfig, llm_cfg: dict, split: str) -> dict:
    """결과에 영향을 주는 것들. 출력 파일 하나에 서로 다른 조건의 결과가 섞이지 않게 하는 데 쓴다."""
    return {
        "pipeline": dict(sorted(vars(pcfg).items())),
        "model": llm_cfg.get("model"),
        "extra_body": llm_cfg.get("extra_body") or {},
        "sampling": FIXED_SAMPLING,
        "prompt_version": PROMPT_VERSION,
        "code": code_hash(),
        "split": split,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="configs/models/<model>.yaml")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--every", type=int, default=1,
                    help="N번째 문항마다 하나씩만 돌린다. dev는 DB별로 정렬되어 있어서 --limit 은 한 DB에 몰린다. "
                         "모든 DB에 고르게 퍼진 표본이 필요할 때 쓴다 (응답 시간 측정)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=32, help="동시 요청 수 (vLLM이 배치 처리)")
    ap.add_argument("--sql-procs", type=int, default=16, help="SQL을 실행하는 프로세스 수 (수정 단계가 있을 때만 쓰임)")
    ap.add_argument("--base-url", default=None, help="config의 llm.base_url 덮어쓰기")
    ap.add_argument("--seed-tag", default="", help="같은 설정 반복 실행 시 출력 파일 구분용")
    ap.add_argument("--overwrite", action="store_true", help="이전 결과를 지우고 처음부터 다시 돌린다")
    ap.add_argument("--resume-anyway", action="store_true", help="설정이나 코드가 바뀌었어도 이전 결과에 이어서 돌린다")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    paths = load_paths()
    pcfg = PipelineConfig(**cfg.get("pipeline", {}))
    pcfg.value_index_dir = pcfg.value_index_dir or paths["value_index_dir"]
    llm_cfg = yaml.safe_load(open(PROJECT_ROOT / "configs" / "models" / f"{args.model}.yaml"))
    if args.base_url:
        llm_cfg["base_url"] = args.base_url

    name = Path(args.config).stem + (f"_{args.seed_tag}" if args.seed_tag else "")
    out = Path(args.out) if args.out else PROJECT_ROOT / "results" / llm_cfg["tag"] / args.split / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = out.with_suffix(".config.yaml")
    sig = run_signature(pcfg, llm_cfg, args.split)

    # ---- 이전 결과 처리 -------------------------------------------------------
    if args.overwrite:
        for p in (out, cfg_path, Path(f"{out.with_suffix('')}.eval.json"),
                  Path(f"{out.with_suffix('')}.eval_items.jsonl")):
            if p.exists():
                p.unlink()
    if out.exists() and out.stat().st_size > 0:
        old = (yaml.safe_load(cfg_path.read_text()) or {}).get("signature") if cfg_path.exists() else None
        if old != sig and not args.resume_anyway:
            changed = sorted(k for k in sig if (old or {}).get(k) != sig[k])
            sys.exit(f"[run] {out} 에 이전 결과가 있는데 조건이 다릅니다 (달라진 항목: {', '.join(changed)}).\n"
                     "      처음부터 다시 돌리려면 --overwrite, 그래도 이어서 돌리려면 --resume-anyway 를 붙이세요.")
        text = out.read_text()
        if not text.endswith("\n"):  # 쓰다 만 마지막 줄 (강제 종료, 디스크 가득 참 등)
            out.write_text(text[: text.rfind("\n") + 1])
            print("[run] 이전 결과의 마지막 줄이 잘려 있어 그 줄을 버렸습니다")
    done = {r["question_id"] for r in read_jsonl(out) if not r.get("error")} if out.exists() else set()
    selected = load_split(args.split, paths, args.limit)[:: max(1, args.every)]
    examples = [e for e in selected if e.question_id not in done]

    # ---- 시작 전 점검 ---------------------------------------------------------
    client = make_client(llm_cfg)
    try:
        served = client.served_models()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"[run] LLM 서버({llm_cfg['base_url']})에 연결할 수 없습니다: {type(e).__name__}: {e}")
    if llm_cfg["model"] not in served:
        sys.exit(f"[run] {llm_cfg['base_url']} 에 모델 '{llm_cfg['model']}'이 없습니다 (서버에 있는 모델: {served}).\n"
                 "      다른 서버에 붙은 것일 수 있습니다. 포트를 확인하세요.")
    # 스키마와 인덱스는 스레드를 시작하기 전에 미리 읽어 둔다. 여러 스레드가 같은 것을 동시에 읽으면
    # 서로 느려지고, 그 시간이 문항별 응답 시간에 섞인다.
    for db_path in sorted({e.db_path for e in examples}):
        load_schema(db_path)
    if pcfg.value_retrieval:
        missing = [d for d in sorted({e.db_id for e in examples}) if load_index(pcfg.value_index_dir, d) is None]
        if missing:
            sys.exit(f"[run] value 인덱스가 없는 DB가 있습니다: {missing[:5]}\n"
                     f"      python scripts/build_value_index.py --split {args.split} 를 먼저 실행하세요.")
    if pcfg.repair_rounds > 0 or pcfg.n_candidates > 1:
        sqlexec.start_pool(args.sql_procs)

    cfg_path.write_text(yaml.safe_dump(
        {"config": cfg, "llm": llm_cfg, "resolved_pipeline": vars(pcfg), "split": args.split,
         "limit": args.limit, "every": args.every, "workers": args.workers, "signature": sig},
        allow_unicode=True))
    print(f"[run] {name} split={args.split} todo={len(examples)} done={len(done)} -> {out}")

    # ---- 실행 -----------------------------------------------------------------
    pipe = Pipeline(client, pcfg)
    pool = ThreadPoolExecutor(args.workers)
    futs = [pool.submit(pipe.run, e) for e in examples]
    written, n_err, interrupted = set(), 0, False
    with open(out, "a") as f:
        def save(fut):
            nonlocal n_err
            t = fut.result()
            n_err += bool(t.error)
            f.write(json.dumps(trace_to_dict(t), ensure_ascii=False) + "\n")
            f.flush()
            written.add(fut)

        try:
            for fut in tqdm(as_completed(futs), total=len(futs)):
                save(fut)
        except KeyboardInterrupt:
            interrupted = True
            pool.shutdown(wait=False, cancel_futures=True)  # 아직 시작하지 않은 문항은 취소
            rest = [x for x in futs if not x.cancelled() and x not in written]
            print(f"\n[run] 중단 요청을 받았습니다. 진행 중인 {sum(not x.done() for x in rest)}개만 마치고 끝냅니다 "
                  "(바로 끝내려면 Ctrl-C를 한 번 더).")
            for fut in as_completed(rest):
                save(fut)
    pool.shutdown()
    sqlexec.stop_pool()
    if interrupted:
        print(f"[run] 중단됨. 저장 {len(written)}개, 남은 문항 {len(futs) - len(written)}개. 같은 명령으로 이어서 돌릴 수 있습니다.")
        sys.exit(130)
    print(f"[run] finished. errors={n_err}")
    if n_err:
        print(f"[run] [주의] 오류가 난 문항이 {n_err}개 있습니다. 같은 명령을 다시 실행하면 그 문항만 다시 시도합니다.")


if __name__ == "__main__":
    main()
