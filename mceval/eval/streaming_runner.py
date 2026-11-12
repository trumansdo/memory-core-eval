"""连续对话召回评测（streaming recall）。

与 ``runner.py`` 的区别——这是**另一个基准**，不是它的变体：

==================  ==========================  ==========================
                    runner.py（现有）           streaming_runner.py（本文件）
==================  ==========================  ==========================
库的粒度            每题一个 namespace          一个对话一个 namespace
灌入方式            全部灌完                    按时间顺序逐条灌
提问时机            灌完之后问一次              灌到某条证据时当场问
时钟                真实墙钟                    跟着对话时间走（假时钟）
能测什么            检索质量                    检索质量 + 记忆演化
==================  ==========================  ==========================

## 为什么必须这样

``runner.py`` 的流程是「reset → 全灌 → 问一次 → reset」。在这个流程里，
强化、衰减、归档、联想一次都不会发生——每题都是全新的库，灌完就扔。
它测的是「给一段文本能不能检索到答案」，和 RAG 没有区别。

真实记忆系统不是这样：库在长，问题在重复问，答案的可得性随时间和访问
历史变化。本文件把 LoCoMo / LongMemEval 的对话按它们自己的时间轴重放，
在证据刚被说出来之后提问，于是：

* **即时召回**：灌到证据所在 session 时问，能不能想起来
* **延迟召回**：全部灌完后再问，能不能想起来
* **衰减曲线**：召回率 vs 距证据的天数
* **联想贡献**：注入里「扩散球」与「起始球」各自的命中率
* **强化曲线**：同一问题被重复问时，召回率是否上升

## 前提

服务端必须用假时钟（``DAYU_TEST_CLOCK=1``），否则时间不会跟着对话走。
其他 adapter 没有假时钟也没关系：它们的 ``store`` 会忽略 ``timestamp``，
此时退化成「全灌完再问」，指标里即时/延迟两栏相同。

用法::

    mceval streaming --adapter dayu --dataset locomo --top-k 10
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Optional

from mceval.adapters.base import Memory, MemoryAdapter, Turn
from mceval.datasets.longmemeval import (
    evidence_session_ids,
    is_abstention,
    iter_turns,
    parse_longmemeval_date,
)

from .scorer import score


@dataclass
class AskResult:
    """一次提问的结果 + 诊断"""

    question_id: str
    question: str
    asked_after_session: int          # 灌到第几个 session 时问的
    asked_at: Optional[datetime]
    evidence_session: str
    days_since_evidence: Optional[float]
    hit: dict[int, bool]              # top_k → 是否命中
    n_retrieved: int
    # 机制诊断（只有支持诊断字段的 adapter 才有值）
    n_start: int = 0
    n_diffused: int = 0
    mean_hop: Optional[float] = None
    mean_size: Optional[float] = None
    hit_by_start: bool = False        # 命中是否来自起始球
    hit_by_diffusion: bool = False    # 命中是否来自扩散球
    elapsed_s: float = 0.0


@dataclass
class StreamResult:
    conversation: str
    n_turns: int
    n_questions: int
    asks: list[AskResult] = field(default_factory=list)


def _conversation_id(item: dict) -> str:
    """同一对话的多个问题共享一个库。

    LoCoMo 转换后的 ``question_id`` 形如 ``conv-26:q41``；LongMemEval 原生
    数据每题自带 haystack，没有「同一对话」的概念，此时每个 question 自成一库。
    """
    qid = str(item.get("question_id", ""))
    return qid.split(":", 1)[0] if ":" in qid else qid


def _evidence_dates(item: dict) -> dict[str, datetime]:
    """session_id → 该 session 的日期（用于算「距证据多少天」）"""
    out: dict[str, datetime] = {}
    for sid, _s_idx, _t_idx, _role, _content, sdate in iter_turns(item):
        if sdate is not None and sid not in out:
            out[sid] = sdate
    return out


def _ask(
    adapter: MemoryAdapter,
    ns: str,
    item: dict,
    after_session: int,
    ev_dates: dict[str, datetime],
    top_k_values: list[int],
    now: Optional[datetime] = None,
) -> AskResult:
    qid = item["question_id"]
    question = item["question"]
    # LoCoMo 没有 question_date：用「此刻灌到的时间」当提问时间，
    # 否则 days_since_evidence 全是 None，衰减曲线整段为空。
    qdate = parse_longmemeval_date(item.get("question_date")) or now
    ev_sids = evidence_session_ids(item)
    ev_sid = sorted(ev_sids)[0] if ev_sids else ""
    ev_date = ev_dates.get(ev_sid) or qdate

    t0 = time.perf_counter()
    got: list[Memory] = adapter.search(ns, question, top_k=max(top_k_values), as_of_date=qdate)

    # 命中判定沿用现有 scorer 的口径：按 session 匹配
    res = score(
        question_id=qid,
        question_type=item.get("question_type", "unknown"),
        abstention=is_abstention(item),
        evidence_sessions=ev_sids,
        retrieved=got,
        n_indexed=0,
        top_k_values=top_k_values,
        elapsed_s=0.0,
    )

    # 诊断字段：只有返回 metadata 的 adapter 才有
    tiers = [m.metadata.get("is_start") for m in got if m.metadata]
    n_start = sum(1 for v in tiers if v is True)
    n_diffused = len(got) - n_start if tiers else 0
    hops = [m.metadata.get("hop") for m in got if m.metadata and m.metadata.get("hop") is not None]
    sizes = [m.metadata.get("size") for m in got if m.metadata and m.metadata.get("size") is not None]

    # 命中的那个 memory 是不是起始球
    hit_by_start = False
    hit_by_diffusion = False
    for m in got:
        if m.session_id in ev_sids:
            if m.metadata.get("is_start") is True:
                hit_by_start = True
            elif m.metadata:
                hit_by_diffusion = True

    days = None
    if ev_date is not None and qdate is not None:
        days = max(0.0, (qdate - ev_date).total_seconds() / 86400.0)

    return AskResult(
        question_id=qid,
        question=question,
        asked_after_session=after_session,
        asked_at=qdate,
        evidence_session=ev_sid,
        days_since_evidence=days,
        hit={k: bool(res.recall.get(k, False)) for k in top_k_values},
        n_retrieved=len(got),
        n_start=n_start,
        n_diffused=n_diffused,
        mean_hop=(sum(hops) / len(hops)) if hops else None,
        mean_size=(sum(sizes) / len(sizes)) if sizes else None,
        hit_by_start=hit_by_start,
        hit_by_diffusion=hit_by_diffusion,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


def run_conversation(
    adapter: MemoryAdapter,
    items: list[dict],
    top_k_values: Optional[list[int]] = None,
    repeat_at_end: bool = True,
    cleanup: bool = True,
) -> StreamResult:
    """把一组同对话的问题按时间轴重放

    ``repeat_at_end``：全部灌完后把每个问题再问一遍，用来对比「当时能不能
    想起来」和「事后能不能检索到」。两者的差就是「记忆」与「检索」的差。
    """
    if not items:
        raise ValueError("items 为空")
    top_k_values = top_k_values or [1, 5, 10]

    conv = _conversation_id(items[0])
    ns = f"stream-{conv}"
    adapter.reset(ns)

    # 同一对话的所有问题共享同一份 haystack；取第一个 item 的即可
    base = items[0]
    ev_dates = _evidence_dates(base)

    # 每个问题：它能在「灌完哪个 session 之后」被问
    # 没有 question_date 时（LoCoMo），用证据 session 的位置
    due: dict[int, list[dict]] = {}
    for it in items:
        ev = sorted(evidence_session_ids(it))
        s_idx = 0
        if ev:
            for sid, s_i, *_ in iter_turns(it):
                if sid == ev[0]:
                    s_idx = s_i
                    break
        due.setdefault(s_idx, []).append(it)

    asks: list[AskResult] = []
    n_turns = 0
    cur_session = -1
    cur_date: Optional[datetime] = None

    for sid, s_idx, t_idx, role, content, sdate in iter_turns(base):
        if s_idx != cur_session:
            cur_session = s_idx
            # 进入新 session 前，先把「上一个 session 结束后该问的」问掉。
            # 此时 cur_date 还是上一个 session 的时间——提问就发生在那一刻。
            for it in due.get(cur_session - 1, []):
                asks.append(
                    _ask(adapter, ns, it, cur_session - 1, ev_dates, top_k_values, now=cur_date)
                )
        if sdate is not None:
            cur_date = sdate

        adapter.store(
            ns,
            Turn(
                content=content,
                role=role,
                session_id=sid,
                turn_idx=t_idx,
                session_idx=s_idx,
                timestamp=sdate,
            ),
        )
        n_turns += 1

    # 最后一个 session 之后到期的
    for it in due.get(cur_session, []):
        asks.append(_ask(adapter, ns, it, cur_session, ev_dates, top_k_values, now=cur_date))

    # 全部灌完后重问一遍：同一批问题，此刻的召回率
    if repeat_at_end:
        for it in items:
            asks.append(_ask(adapter, ns, it, -1, ev_dates, top_k_values, now=cur_date))

    if cleanup:
        adapter.reset(ns)
    return StreamResult(conversation=conv, n_turns=n_turns, n_questions=len(items), asks=asks)


def summarize(results: Iterable[StreamResult], top_k_values: Optional[list[int]] = None) -> dict[str, Any]:
    """把逐次提问汇总成「机制报告」

    分四组，每组回答一个关于「记忆」的问题：

    * ``即时 vs 延迟``——记忆刚形成时能不能想起来
    * ``衰减曲线``——时间过去多久之后忘掉
    * ``联想贡献``——扩散球和起始球各自的命中率
    * ``强化曲线``——同一问题被重复问时是否更稳
    """
    top_k_values = top_k_values or [1, 5, 10]
    k_main = max(top_k_values)
    rs = list(results)
    all_asks = [a for r in rs for a in r.asks]
    if not all_asks:
        return {"error": "no asks"}

    def rate(asks: list[AskResult], k: int) -> float:
        if not asks:
            return 0.0
        return sum(1 for a in asks if a.hit.get(k)) / len(asks)

    immediate = [a for a in all_asks if a.asked_after_session >= 0]
    delayed = [a for a in all_asks if a.asked_after_session < 0]

    # 衰减分桶
    buckets = [(0, 7), (7, 30), (30, 90), (90, 3650)]
    decay = []
    for lo, hi in buckets:
        sel = [a for a in immediate if a.days_since_evidence is not None and lo <= a.days_since_evidence < hi]
        decay.append(
            {
                "range": f"{lo}-{hi}d",
                "n": len(sel),
                f"recall@{k_main}": round(rate(sel, k_main), 3),
            }
        )

    # 联想贡献
    with_diag = [a for a in all_asks if a.n_start or a.n_diffused]
    diffusion = {
        "n": len(with_diag),
        "mean_start": round(sum(a.n_start for a in with_diag) / len(with_diag), 2) if with_diag else None,
        "mean_diffused": round(sum(a.n_diffused for a in with_diag) / len(with_diag), 2) if with_diag else None,
        "diffusion_share": round(
            sum(a.n_diffused for a in with_diag) / max(1, sum(a.n_start + a.n_diffused for a in with_diag)), 3
        )
        if with_diag
        else None,
        "hit_by_start": round(sum(1 for a in with_diag if a.hit_by_start) / max(1, len(with_diag)), 3),
        "hit_by_diffusion": round(sum(1 for a in with_diag if a.hit_by_diffusion) / max(1, len(with_diag)), 3),
        "mean_hop": round(
            sum(a.mean_hop for a in with_diag if a.mean_hop is not None)
            / max(1, sum(1 for a in with_diag if a.mean_hop is not None)),
            2,
        )
        if with_diag
        else None,
    }

    return {
        "conversations": len(rs),
        "turns_indexed": sum(r.n_turns for r in rs),
        "questions": sum(r.n_questions for r in rs),
        "asks": len(all_asks),
        "即时 vs 延迟": {
            "即时召回率": round(rate(immediate, k_main), 3),
            "延迟召回率": round(rate(delayed, k_main), 3),
            "差值": round(rate(delayed, k_main) - rate(immediate, k_main), 3),
        },
        "衰减曲线": decay,
        "联想贡献": diffusion,
        "per_k": {f"recall@{k}": round(rate(immediate, k), 3) for k in top_k_values},
    }
