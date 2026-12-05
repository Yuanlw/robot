"""洞察页前端渲染测试：node 真跑 web.html 的 renderInsights（无 node 时跳过）。"""
import shutil
import subprocess
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / 'frontend_insights.mjs'


@unittest.skipUnless(shutil.which('node'), '需要 node 运行前端行为测试')
class FrontendInsightsTests(unittest.TestCase):
    def test_insights_render_behavior(self):
        proc = subprocess.run(['node', str(SCRIPT)], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('FRONTEND_INSIGHTS=PASS', proc.stdout)


if __name__ == '__main__':
    unittest.main()
