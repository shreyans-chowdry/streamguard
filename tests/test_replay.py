from unittest import TestCase
from unittest.mock import Mock

from services.replay import events, publish


def row(t):
    return {"Time": t, "Amount": 10, "Class": 1, **{f"V{i}": i for i in range(1, 29)}}


class TestReplay(TestCase):
    def test_pacing_and_privacy(self):
        for options, expected in [({"rate": 4}, 0.25), ({"speedup": 2}, 2)]:
            sleep = Mock()
            items = list(events([row(10), row(14)], **options, clock=lambda: 0, sleep=sleep))
            sleep.assert_called_once_with(expected)
            self.assertEqual(items[1].txn_id, 1)
            self.assertNotIn("Class", items[1].model_dump())
            self.assertEqual(items[1].v, list(range(1, 29)))

    def test_validation(self):
        for rows in [[row(2), row(1)], [row(float("nan"))], [row(-1)]]:
            with self.assertRaises(ValueError):
                list(events(rows, rate=1))
        with self.assertRaises(ValueError):
            list(events([], speedup=0))

    def test_delivery(self):
        producer = Mock()
        producer.flush.return_value = 0
        producer.produce.side_effect = [BufferError(), None]
        self.assertEqual(publish(events([row(0)], rate=1), producer), 1)
        self.assertEqual(producer.produce.call_args.kwargs["key"], "0")
        producer.flush.return_value = 1
        with self.assertRaises(RuntimeError):
            publish([], producer)

    def test_async_errors(self):
        producer = Mock()
        producer.flush.return_value = 0
        producer.produce.side_effect = lambda *a, **kw: kw["on_delivery"]("failed", None)
        with self.assertRaises(RuntimeError):
            publish(events([row(0)], rate=1), producer)
