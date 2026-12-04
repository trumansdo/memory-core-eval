"""Dayu (大禹) adapter — 通过 HTTP 连接本地 ``dayu-serve`` 实例。

设计约束来自 ``MemoryAdapter`` 协议：

* ``reset`` 必须幂等。dayu-serve 里一个 profile 对应一个独立 TriviumDB 文件，
  reset = 从注册表摘除并删文件，天然幂等。
* ``search`` 必须回填 ``session_id`` / ``turn_idx``。dayu-serve 把它们编码进
  ``Content.source`` 随球落库，检索时解回，因此重启后依然可读。
* 排序由 adapter 负责——这里直接透传 dayu 的注入顺序，harness 不会重排。

**批量写入**：runner 对每道题按顺序逐条 ``store``，随后一次 ``search``。
逐条 POST 会让 dayu 的 fsync 成为瓶颈（实测 ~37ms/球，一题几百上千球）。
因此这里做 per-profile 缓冲，在 ``search`` / ``reset`` 之前一次性
``POST /store_batch``，dayu 侧整批一个事务。

用法::

    # 先起服务
    dayu-serve --config test/config/http.toml --listen 127.0.0.1:18080

    # 再评测
    mceval run --adapter dayu --dataset locomo --sample 100 --stratified --seed 0

服务地址默认 ``http://127.0.0.1:18080``，可用 ``DAYU_SERVE_URL`` 或
``--base-url`` 覆盖。
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from datetime import datetime
from typing import Optional

import httpx

from .base import Memory, Turn

DEFAULT_URL = "http://127.0.0.1:18080"

# 单次 /store_batch 的回合上限。太大会让单次请求的嵌入耗时失去可控性，
# 太小则退化成逐条提交。
BATCH_SIZE = int(os.getenv("DAYU_BATCH_SIZE", "512"))


class DayuAdapter:
    name = "dayu"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,  # 未使用，仅为与其他 adapter 工厂签名对齐
        timeout: float = float(os.getenv("MCEVAL_HTTP_TIMEOUT", "600")),
    ) -> None:
        del api_key
        self.base_url = base_url or os.getenv("DAYU_SERVE_URL") or DEFAULT_URL
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

        # 服务没起来必须立刻失败：否则每题静默 0 分，跑完几千题才发现白跑
        try:
            r = self._client.get("/admin/health")
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - 需要把原始异常带出去
            raise RuntimeError(
                f"连不上 dayu-serve（{self.base_url}）：{exc}\n"
                f"先启动：dayu-serve --config <toml> --listen 127.0.0.1:18080"
            ) from exc

        self._buffers: dict[str, list[dict]] = defaultdict(list)
        self._lock = threading.Lock()

    # ---------- MemoryAdapter ----------

    def reset(self, namespace: str) -> None:
        # 先丢弃缓冲：reset 之后不该再把旧回合刷回去
        with self._lock:
            self._buffers.pop(namespace, None)
        r = self._client.post("/admin/reset", json={"profile": namespace})
        r.raise_for_status()

    def store(self, namespace: str, turn: Turn) -> str:
        payload = {
            "content": turn.content,
            "role": turn.role,
            "session_id": turn.session_id,
            "turn_idx": turn.turn_idx,
            "session_idx": turn.session_idx,
        }
        if isinstance(turn.timestamp, datetime):
            payload["timestamp"] = turn.timestamp.isoformat()

        with self._lock:
            buf = self._buffers[namespace]
            buf.append(payload)
            full = len(buf) >= BATCH_SIZE
        if full:
            self._flush(namespace)

        # 缓冲路径拿不到真实 id；harness 只用 session_id/turn_idx 计分
        return ""

    def search(
        self,
        namespace: str,
        query: str,
        top_k: int,
        as_of_date: datetime | None = None,
    ) -> list[Memory]:
        # 读前先写：缓冲必须落盘才能检索到本题的回合
        self._flush(namespace)

        body: dict[str, object] = {
            "profile": namespace,
            "query": query,
            "top_k": top_k,
        }
        if isinstance(as_of_date, datetime):
            body["as_of_date"] = as_of_date.isoformat()

        r = self._client.post("/mem/recall", json=body)
        r.raise_for_status()

        out: list[Memory] = []
        for m in r.json().get("memories", []):
            recall = m.get("recall") or {}
            ball = m.get("ball") or {}
            out.append(
                Memory(
                    id=str(m.get("memory_id", "")),
                    content=m.get("content", ""),
                    score=float(recall.get("score", 0.0)),
                    session_id=m.get("session_id"),
                    turn_idx=m.get("turn_idx"),
                    session_idx=m.get("session_idx"),
                    # 诊断字段透传。评测要区分「直接想起来」与「联想浮上来」、
                    # 要画出衰减曲线，就必须知道每个命中是怎么来的。
                    # 其他 adapter 没有这些字段，report 侧用 .get() 容错。
                    metadata={
                        "tier": recall.get("tier"),
                        "is_start": recall.get("is_start"),
                        "hop": recall.get("hop"),
                        "semantic_sim": recall.get("semantic_sim"),
                        "size": ball.get("size"),
                        "size_effective": ball.get("size_effective"),
                        "lit_count": ball.get("lit_count"),
                    },
                )
            )
        return out

    def close(self) -> None:
        self._client.close()

    # ---------- 内部 ----------

    def _flush(self, namespace: str) -> None:
        with self._lock:
            pending = self._buffers.pop(namespace, [])
        if not pending:
            return
        for i in range(0, len(pending), BATCH_SIZE):
            chunk = pending[i : i + BATCH_SIZE]
            r = self._client.post(
                "/mem/archive_batch",
                json={"profile": namespace, "turns": chunk},
            )
            r.raise_for_status()
