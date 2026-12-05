// 学习模式纯语音对话前端逻辑测试（node 真跑 web.html 的语音函数，不依赖真实麦克风/WS）。
// 契约（句子级流水线 + 听到才算数）：
//   reply_audio 告知总句数 → 二进制 WAV 排队顺序播 → 全部播完发 playback_done(played_chunks=N)；
//   barge_in/退出 → 立即停播清队列，发 playback_done 带实际进度（played_chunks/partial_seconds）；
//   打断后迟到的音频包必须丢弃。
// 用法：node tests/frontend_voice.mjs （由 tests/test_frontend_voice.py 接入 unittest）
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
const src = ['handleVoiceMsg', 'bargeInVoice', 'sendVoiceProgress', 'playVoiceAudio', 'drainVoiceQueue', 'stopVoiceMode'].map(extract).join('\n');

let failed = 0;
function check(name, cond, detail) {
  console.log((cond ? 'PASS: ' : 'FAIL: ') + name + (cond ? '' : ' —— ' + detail));
  if (!cond) failed++;
}

function makeEnv(opts = {}) {
  const calls = { state: [], msgs: [], sent: [], btnText: [], status: [] };
  const audios = [];
  globalThis.$ = (id) => ({
    set textContent(v) { if (id === 'voiceModeBtn') calls.btnText.push(v); if (id === 'voiceModeStatus') calls.status.push(v); },
    get textContent() { return ''; },
    set disabled(v) {}, get disabled() { return false; },
  });
  globalThis.setRobotState = (s) => calls.state.push(s);
  globalThis.addMsg = (t, who) => calls.msgs.push([t, who]);
  globalThis.confirmation = () => {};
  globalThis.lastReply = '';
  globalThis.robotState = 'listening';
  globalThis.micMode = 'worklet';
  globalThis.voiceMode = true;
  globalThis.voiceWs = { readyState: 1, send: (m) => calls.sent.push(m), close: () => {} };
  globalThis.voiceAudio = null;
  globalThis.voiceQueue = [];
  globalThis.voiceChunksTotal = 0;
  globalThis.voicePlayed = 0;
  globalThis.voiceAcceptAudio = false;
  globalThis.voiceDucked = false;
  globalThis.DUCK_VOLUME = 0.25;
  globalThis.URL.createObjectURL = () => 'blob:x';
  globalThis.URL.revokeObjectURL = () => {};
  globalThis.Audio = class {
    constructor() { this.onended = null; this.currentTime = 0; this.paused = false; this.volume = 1; audios.push(this); }
    play() { return opts.blockPlay ? Promise.reject(new Error('blocked')) : Promise.resolve(); }
    pause() { this.paused = true; }
  };
  const fns = eval(src + '\n({handleVoiceMsg, bargeInVoice, sendVoiceProgress, playVoiceAudio, drainVoiceQueue, stopVoiceMode})');
  const progress = () => calls.sent.map(m => JSON.parse(m)).filter(m => m.type === 'playback_done');
  return { calls, audios, progress, ...fns };
}
const tick = () => new Promise(r => setImmediate(r));

// 1) 状态消息映射
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'state', state: 'thinking' });
  env.handleVoiceMsg({ type: 'state', state: 'speaking' });
  check('thinking/speaking 状态映射', env.calls.state.includes('thinking') && env.calls.state.includes('speaking'), JSON.stringify(env.calls.state));
}
// 2) 转录与回答进气泡
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'transcript', text: '你好' });
  env.handleVoiceMsg({ type: 'reply', text: '你好呀', drafts: [] });
  check('转录显示为用户气泡', env.calls.msgs.some(m => m[0] === '你好' && m[1] === 'user'), JSON.stringify(env.calls.msgs));
  check('回答显示为机器人气泡', env.calls.msgs.some(m => m[0] === '你好呀' && m[1] === 'bot'), JSON.stringify(env.calls.msgs));
}
// 3) 句子级排队：两句顺序播，全部播完才发一次 playback_done(played_chunks=2)
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'reply_audio', chunks: 2 });
  env.playVoiceAudio({}); env.playVoiceAudio({});
  check('第二句排队不抢播', env.audios.length === 1, 'audios=' + env.audios.length);
  env.audios[0].onended();
  check('第一句播完接着播第二句', env.audios.length === 2, 'audios=' + env.audios.length);
  check('未播完不发 playback_done', env.progress().length === 0, JSON.stringify(env.calls.sent));
  env.audios[1].onended();
  const p = env.progress();
  check('全部播完发一次 playback_done', p.length === 1 && p[0].played_chunks === 2 && p[0].partial_seconds === 0, JSON.stringify(p));
}
// 4) barge_in 打断：立即停播清队列，按实际进度上报（听到才算数）
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'reply_audio', chunks: 2 });
  env.playVoiceAudio({}); env.playVoiceAudio({});
  env.audios[0].currentTime = 0.4;
  env.handleVoiceMsg({ type: 'barge_in' });
  check('barge_in 立即停播', env.audios[0].paused === true, JSON.stringify(env.audios[0]));
  check('barge_in 清队列不再播第二句', env.audios.length === 1, 'audios=' + env.audios.length);
  const p = env.progress();
  check('barge_in 上报实际进度', p.length === 1 && p[0].played_chunks === 0 && p[0].partial_seconds === 0.4, JSON.stringify(p));
  check('barge_in 转倾听', env.calls.state.includes('listening'), JSON.stringify(env.calls.state));
  env.playVoiceAudio({});
  check('打断后迟到的音频包被丢弃', env.audios.length === 1, 'audios=' + env.audios.length);
}
// 5) 自动播放被阻：必须上报进度（不静默挂起），并给出可见提示
{
  const env = makeEnv({ blockPlay: true });
  env.handleVoiceMsg({ type: 'reply_audio', chunks: 1 });
  env.playVoiceAudio({});
  await tick();
  check('播放被阻也发进度回执', env.progress().length === 1, JSON.stringify(env.calls.sent));
  check('播放被阻有可见提示', env.calls.status.some(t => t.includes('阻止了播放')), JSON.stringify(env.calls.status));
}
// 6) 退出复位： mid-playback 退出先上报进度再关连接
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'reply_audio', chunks: 2 });
  env.playVoiceAudio({});
  env.audios[0].currentTime = 0.7;
  env.stopVoiceMode();
  const p = env.progress();
  check('退出前上报播放进度', p.length === 1 && p[0].partial_seconds === 0.7, JSON.stringify(p));
  check('退出后按钮文案复位', env.calls.btnText.some(t => t.includes('开启纯语音对话')), JSON.stringify(env.calls.btnText));
  check('退出后状态归 idle', env.calls.state.includes('idle'), JSON.stringify(env.calls.state));
}
// 7) duck/unduck：有人开口立刻压低音量，恢复时回到 1；duck 期间新句也压低
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'reply_audio', chunks: 2 });
  env.playVoiceAudio({}); env.playVoiceAudio({});
  env.handleVoiceMsg({ type: 'duck' });
  check('duck 压低当前音量', env.audios[0].volume === 0.25, 'volume=' + env.audios[0].volume);
  env.audios[0].onended();
  check('duck 期间新句也压低', env.audios[1].volume === 0.25, 'volume=' + env.audios[1].volume);
  env.handleVoiceMsg({ type: 'unduck' });
  check('unduck 恢复音量', env.audios[1].volume === 1, 'volume=' + env.audios[1].volume);
  env.handleVoiceMsg({ type: 'barge_in' });
  check('打断后 duck 复位', globalThis.voiceDucked === false, 'voiceDucked=' + globalThis.voiceDucked);
}
// 8) ignored：可见提示、不出声（话题无关的家人插话 / 非家人声音）
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'ignored', reason: 'off_topic', speaker: '妈妈' });
  check('off_topic 提示含说话人', env.calls.status.some(t => t.includes('妈妈') && t.includes('不回应')), JSON.stringify(env.calls.status));
  env.handleVoiceMsg({ type: 'ignored', reason: 'not_me' });
  check('not_me 提示', env.calls.status.some(t => t.includes('不是已录入家人')), JSON.stringify(env.calls.status));
}
// 9) 长对话参与态：免唤醒提示 + 退出提示
{
  const env = makeEnv();
  env.handleVoiceMsg({ type: 'state', state: 'engaged_listening', engaged: true });
  check('参与态提示免唤醒', env.calls.status.some(t => t.includes('免唤醒')), JSON.stringify(env.calls.status));
  env.handleVoiceMsg({ type: 'disengaged' });
  check('退出提示重新唤醒', env.calls.status.some(t => t.includes('重新开始')), JSON.stringify(env.calls.status));
}

console.log(failed === 0 ? 'FRONTEND_VOICE=PASS' : 'FRONTEND_VOICE=FAIL(' + failed + ')');
process.exit(failed === 0 ? 0 : 1);
