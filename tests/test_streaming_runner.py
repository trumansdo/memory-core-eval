"""streaming_runner 的逻辑自测（不依赖 dayu-serve）。

验的是「时间轴重放」这件事本身：提问时机、顺序、汇总口径。
真实检索质量要靠 LoCoMo + dayu-serve 跑，那是另一回事。
"""
from __future__ import annotations

import unittest

from mceval.adapters.base import Memory
from mceval.eval.streaming_runner import _conversation_id, run_conversation, summarize


class FakeAdapter:
    """按写入顺序原样返回最后 N 条，session_id 保留——足以验时序"""

    name = "fake"

    def __init__(self) -> None:
        self.dbs: dict[str, list] = {}
        self.write_log: list[tuple[str, int, object]] = []

    def reset(self, namespace: str) -> None:
        self.dbs[namespace] = []
        # write_log 是历史记录，reset 不该抹掉——否则测不出写序

    def store(self, namespace, turn) -> str:
        self.dbs.setdefault(namespace, []).append(turn)
        self.write_log.append((turn.session_id, turn.turn_idx, turn.timestamp))
        return ""

    def search(self, namespace, query, top_k, as_of_date=None):
        turns = self.dbs.get(namespace, [])
        return [
            Memory(
                id=str(i),
                content=t.content,
                score=1.0,
                session_id=t.session_id,
                turn_idx=t.turn_idx,
                metadata={"is_start": i == 0, "hop": i, "size": 1.0},
            )
            for i, t in enumerate(reversed(turns[-top_k:]))
        ]

    def close(self) -> None:
        pass


def _item(qid: str, ev_sid: str, qdate: str = "2023/05/11 (Thu) 10:00") -> dict:
    return {
        "question_id": qid,
        "question": f"关于 {ev_sid} 的问题",
        "question_type": "single-session-user",
        "question_date": qdate,
        "haystack_session_ids": ["s1", "s2", "s3"],
        "haystack_dates": ["2023/05/01 (Mon) 10:00", "2023/05/10 (Wed) 10:00", "2023/05/20 (Sat) 10:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "s1 内容"}],
            [{"role": "user", "content": "s2 内容"}],
            [{"role": "user", "content": "s3 内容"}],
        ],
        "answer_session_ids": [ev_sid],
    }


class TestStreaming(unittest.TestCase):
    def test_conversation_id(self):
        self.assertEqual(_conversation_id({"question_id": "conv-26:q41"}), "conv-26")
        self.assertEqual(_conversation_id({"question_id": "solo"}), "solo")

    def test_turns_written_in_time_order(self):
        ad = FakeAdapter()
        items = [_item("c1:q1", "s2")]
        run_conversation(ad, items, top_k_values=[1, 5], repeat_at_end=False)

        # 写序必须是 s1 → s2 → s3，且每条带自己的 session 日期
        self.assertEqual([w[0] for w in ad.write_log], ["s1", "s2", "s3"])
        self.assertEqual(ad.write_log[0][2].day, 1)
        self.assertEqual(ad.write_log[2][2].day, 20)

    def test_question_asked_after_evidence_session(self):
        ad = FakeAdapter()
        # 证据在 s2（idx=1），所以应在「灌完 s2、进入 s3 之前」提问
        items = [_item("c1:q1", "s2")]
        r = run_conversation(ad, items, top_k_values=[1, 5], repeat_at_end=False)

        self.assertEqual(len(r.asks), 1)
        self.assertEqual(r.asks[0].asked_after_session, 1)
        self.assertTrue(r.asks[0].hit[5], "假 adapter 返回全部，必然命中")

    def test_repeat_at_end_marks_delayed(self):
        ad = FakeAdapter()
        items = [_item("c1:q1", "s2")]
        r = run_conversation(ad, items, top_k_values=[1, 5], repeat_at_end=True)

        self.assertEqual(len(r.asks), 2)
        immediate = [a for a in r.asks if a.asked_after_session >= 0]
        delayed = [a for a in r.asks if a.asked_after_session < 0]
        self.assertEqual(len(immediate), 1)
        self.assertEqual(len(delayed), 1)

    def test_summary_shape(self):
        ad = FakeAdapter()
        items = [_item("c1:q1", "s2")]
        r = run_conversation(ad, items, top_k_values=[1, 5], repeat_at_end=True)
        s = summarize([r], [1, 5])

        self.assertIn("即时 vs 延迟", s)
        self.assertIn("衰减曲线", s)
        self.assertIn("联想贡献", s)
        self.assertEqual(s["conversations"], 1)
        self.assertEqual(s["asks"], 2)
        # 假 adapter 每条都带诊断字段，diffusion_share 应可算
        self.assertIsNotNone(s["联想贡献"]["diffusion_share"])

    def test_empty_items_rejected(self):
        with self.assertRaises(ValueError):
            run_conversation(FakeAdapter(), [])


if __name__ == "__main__":
    unittest.main()
