// 洞察页渲染逻辑测试（node 真跑 web.html 的 renderInsights，不依赖真实服务）。
// 用法：node tests/frontend_insights.mjs （由 tests/test_frontend_insights.py 接入 unittest）
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const html = fs.readFileSync(path.join(root, 'app', 'web.html'), 'utf8');
function extract(name) {
  const start = html.indexOf('function ' + name);
  if (start < 0) throw new Error('找不到函数 ' + name);
  return html.slice(start, html.indexOf('\n}', start) + 2);
}
const src = extract('renderInsights');

let failed = 0;
function check(name, cond, detail) {
  console.log((cond ? 'PASS: ' : 'FAIL: ') + name + (cond ? '' : ' —— ' + detail));
  if (!cond) failed++;
}

function makeEnv() {
  const nodes = {};
  globalThis.$ = (id) => nodes[id] ||= {
    children: [], textContent: '', className: '',
    replaceChildren() { this.children = []; },
    append(...c) { this.children.push(...c); },
  };
  globalThis.document = {
    createElement: (tag) => ({ tag, className: '', textContent: '', children: [], append(...c) { this.children.push(...c); } }),
  };
  const fns = eval(src + '\n({renderInsights})');
  return { nodes, ...fns };
}

// 1) 统计卡片 + 按人分心 + 调参建议
{
  const env = makeEnv();
  env.renderInsights({
    summary: [{ type: 'study_offtopic', label: '学习分心', count: 3 }, { type: 'barge_rejected', label: '打断被声纹否决', count: 0 }],
    by_person: [{ name: '袁玥', count: 3 }],
    suggestions: ['声纹否决偏多：重录声纹或略降阈值'],
    log: [],
  });
  check('统计卡片数量', env.nodes.insightsSummary.children.length === 2, JSON.stringify(env.nodes.insightsSummary.children.length));
  check('卡片数字与标签', env.nodes.insightsSummary.children[0].children[0].textContent === 3 && env.nodes.insightsSummary.children[0].children[1].textContent === '学习分心', '');
  check('按人分心展示', env.nodes.insightsByPerson.children.some(c => c.textContent.includes('袁玥') && c.textContent.includes('3')), '');
  check('调参建议展示', env.nodes.insightsSuggestions.children.some(c => c.textContent.includes('声纹')), '');
  check('空留痕提示', env.nodes.insightsLog.children.some(c => c.textContent.includes('还没有留痕')), '');
}
// 2) 留痕行：时间+类型+说话人+内容
{
  const env = makeEnv();
  env.renderInsights({
    summary: [], by_person: [], suggestions: [],
    log: [
      { id: 1, type: 'interjection_joined', label: '家人插话加入', at: '2026-12-05T15:00:00+08:00', who: '妈妈', text: '先写完作业' },
      { id: 2, type: 'reply_interrupted', label: '回答被打断', at: '2026-12-05T15:01:00+08:00', who: '', text: '只听到「第一句」，还有 12 字没播出（来源：natural）' },
    ],
  });
  const rows = env.nodes.insightsLog.children;
  check('留痕行数', rows.length === 2, 'rows=' + rows.length);
  const t0 = rows[0].children[0].textContent;
  check('留痕行含类型/说话人/内容', t0.includes('家人插话加入') && t0.includes('妈妈') && t0.includes('先写完作业'), t0);
  const t1 = rows[1].children[0].textContent;
  check('打断留痕透传播出详情', t1.includes('没播出') && t1.includes('natural'), t1);
}

console.log(failed === 0 ? 'FRONTEND_INSIGHTS=PASS' : 'FRONTEND_INSIGHTS=FAIL(' + failed + ')');
process.exit(failed === 0 ? 0 : 1);
