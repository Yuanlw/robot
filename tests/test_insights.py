"""洞察页 API 测试：留痕统计、规范化列表、周期过滤、调参建议。"""
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

_test_data = tempfile.TemporaryDirectory(prefix='robot-insights-')
os.environ.setdefault('ROBOT_DATA_DIR', _test_data.name)
os.environ.setdefault('ROBOT_LLM_API_KEY', '')
from fastapi.testclient import TestClient
from app.main import app
from app.db import init_db, record_event, connection


class InsightsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='robot-insights-case-')
        self.addCleanup(self.tmp.cleanup)
        p = patch('app.db.DB_PATH', Path(self.tmp.name) / 'robot.db')
        p.start()
        self.addCleanup(p.stop)
        init_db()
        from app import agent_store
        agent_store.init_agent_db()
        self.client = TestClient(app, headers={'X-Robot-Client': 'test'})

    def _person(self, name):
        with connection() as c:
            c.execute("INSERT INTO people(name,created_at) VALUES(?,?)",
                      (name, datetime.now().astimezone().isoformat()))
            return c.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()['id']

    def test_summary_log_and_by_person(self):
        pid = self._person('袁玥')
        record_event('study_offtopic', {'person_id': pid, 'session_id': 9, 'text': '给我讲个故事'})
        record_event('study_offtopic', {'person_id': pid, 'session_id': 9, 'text': '陪我玩'})
        record_event('interjection_ignored', {'speaker': '妈妈', 'text': '晚上吃什么'})
        record_event('interjection_joined', {'speaker': '爸爸', 'text': '先写完作业'})
        record_event('reply_interrupted', {'heard': '第一句', 'not_heard_chars': 12,
                                           'total_chars': 20, 'trigger': 'natural'})
        record_event('barge_rejected', {'reason': 'not_family'})
        record_event('reminder_delivered', {'reminder_id': 1, 'text': '非留痕类型'})
        d = self.client.get('/api/insights?days=7').json()
        counts = {s['type']: s['count'] for s in d['summary']}
        self.assertEqual(counts, {'study_offtopic': 2, 'interjection_ignored': 1,
                                  'interjection_joined': 1, 'reply_interrupted': 1, 'barge_rejected': 1})
        self.assertEqual(len(d['log']), 6)  # 非留痕类型（reminder_delivered）不进列表
        interrupted = next(x for x in d['log'] if x['type'] == 'reply_interrupted')
        self.assertIn('没播出', interrupted['text'])
        self.assertIn('natural', interrupted['text'])
        joined = next(x for x in d['log'] if x['type'] == 'interjection_joined')
        self.assertEqual(joined['who'], '爸爸')
        self.assertEqual(joined['label'], '家人插话加入')
        self.assertEqual(d['by_person'], [{'name': '袁玥', 'count': 2}])

    def test_days_filter(self):
        old = (datetime.now().astimezone() - timedelta(days=10)).isoformat()
        with connection() as c:
            c.execute("INSERT INTO events(event_type,payload,created_at) VALUES('study_offtopic','{}',?)", (old,))
        record_event('study_offtopic', {'person_id': 1, 'text': '新'})
        week = {s['type']: s['count'] for s in self.client.get('/api/insights?days=7').json()['summary']}
        month = {s['type']: s['count'] for s in self.client.get('/api/insights?days=30').json()['summary']}
        self.assertEqual(week['study_offtopic'], 1)
        self.assertEqual(month['study_offtopic'], 2)

    def test_suggestions_are_heuristic_signals(self):
        for _ in range(3):
            record_event('barge_rejected', {'reason': 'not_family'})
        d = self.client.get('/api/insights?days=7').json()
        self.assertTrue(any('声纹' in s for s in d['suggestions']))
        for _ in range(10):
            record_event('study_offtopic', {'person_id': 1, 'text': '玩'})
        d = self.client.get('/api/insights?days=7').json()
        self.assertTrue(any('学习原则' in s or 'STUDY_MODE_PRINCIPLE' in s for s in d['suggestions']))

    def test_empty_period(self):
        d = self.client.get('/api/insights?days=7').json()
        self.assertEqual(d['log'], [])
        self.assertTrue(all(s['count'] == 0 for s in d['summary']))
        self.assertTrue(any('暂无' in s for s in d['suggestions']))


if __name__ == '__main__':
    unittest.main()
