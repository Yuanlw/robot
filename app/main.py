from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal
from contextlib import asynccontextmanager
import asyncio
import io
import json
import time
import threading
import tempfile
import wave

import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from .db import init_db, list_events, record_event, get_conversation_memory, save_conversation_memory, delete_conversation_memory, record_turn, list_turns, delete_turns, list_audit_events, count_audit_events
from .commands import parse_reminder
from .face import FaceService
from .reminders import cancel, create, due_now, list_active, mark_delivered, update
from .voice import VoiceService, split_sentences
from .llm import LLMService
from .config import settings
from .harness import agent
from . import agent_store, bailian, identity, study, study_profiler
from . import study_report
from . import vision as vision_mod
from . import speech
from . import realtime
from . import speaker
from .speaker import voiceprint
from .csrf import CSRFMiddleware

faces = FaceService()
voice = VoiceService()
llm = LLMService()
vision = vision_mod.VisionService()
realtime_voice = realtime.RealtimeVoiceService()
speech_channel = speech.SpeechChannel(
    lambda text: voice.speak(text),
    quiet_start=settings.quiet_start_hour, quiet_end=settings.quiet_end_hour,
    on_event=lambda ev: record_event(ev.pop('type'), ev))
conversation_histories: dict[str, dict[str, object]] = {}
conversation_lock = threading.Lock()
RECENT_CONVERSATION_MESSAGES = 8
MAX_CONVERSATION_MESSAGES = 20

# 交互留痕类型（洞察页）：这些记录是"数据→调参"循环的审计材料——
# 显笨时查"哪条规则管了内容"，显不安全时查"哪条边界没守住"。
AUDIT_TYPES = {
    "study_offtopic": "学习分心",
    "interjection_ignored": "插话未回应",
    "interjection_joined": "家人插话加入",
    "reply_interrupted": "回答被打断",
    "barge_rejected": "打断被声纹否决",
}

# 播放位置截断（"你听到的才算数"）：语音回答被打断时，记下用户实际听到/没听到的部分，
# 下一轮（无论语音还是文字）注入 app_state，让模型记忆与用户听觉对齐。
interrupted_notes: dict[str, dict] = {}


def interrupted_extra(session_id: str) -> dict | None:
    note = interrupted_notes.pop(session_id, None)
    return {"interrupted_last_reply": note} if note else None


def heard_text(turn: dict | None, played_chunks, partial_seconds) -> str:
    """把播放进度映射成"用户实际听到的文本"：已播完的句子 + 当前句按播放时长比例折算。

    句边界是精确的；句内按字符比例折算是近似（无词级时间戳），宁可少记不多记。
    """
    if not turn:
        return ""
    sentences = turn["sentences"]
    durations = turn.get("durations") or []
    try:
        k = int(played_chunks or 0)
    except (TypeError, ValueError):
        k = 0
    k = max(0, min(k, len(sentences)))
    heard = "".join(sentences[:k])
    if k < len(sentences) and k < len(durations) and durations[k] > 0:
        try:
            seconds = float(partial_seconds or 0)
        except (TypeError, ValueError):
            seconds = 0.0
        ratio = max(0.0, min(seconds / durations[k], 1.0))
        heard += sentences[k][: int(len(sentences[k]) * ratio)]
    return heard


# 家人插话的话题闸门：只有"第三方家人插话"才触发一次轻量判定（当前成员本人说话不判，
# 本人随时可以换话题）。判定失败/超时/未配置时保守接收——无视家人比答非所问更伤信任。
INTERJECTION_JUDGE_SECONDS = 8.0


async def interjection_relevant(scope_key: str, text: str) -> bool:
    if not llm.enabled:
        return True
    turns = list_turns(scope_key, 6)
    context = "\n".join(f"{'用户' if t['role'] == 'user' else '机器人'}: {t['text']}" for t in turns) or "（此前没有对话）"
    messages = [
        {"role": "system", "content": "你是家庭机器人的话题相关性判定器。判断家人的插话与正在进行的讨论是否相关：同一话题、补充、纠正、追问、直接相关的安排都算相关；完全不相干的闲聊、对别人说的话算不相关。只回答两个字：相关 或 不相关。"},
        {"role": "user", "content": f"正在进行的讨论：\n{context}\n\n家人插话：{text}\n\n相关还是不相关？"},
    ]
    try:
        verdict = await asyncio.wait_for(
            asyncio.to_thread(lambda: "".join(llm.stream_messages(messages))),
            timeout=INTERJECTION_JUDGE_SECONDS)
    except Exception:
        return True  # fail-open：判定不可用时接收插话
    return "不相关" not in verdict


# ===== 学习模式：原则进提示词，模型自己督促；判定器只在后台记分心 =====
# 设计判据（2026-12-05 Chris 拍板）：规则守边界（隐私/确认/时序），原则管内容。
# 罐头督促话术接不住情绪（孩子说"我好累"回"先专心"= 只讲规则不讲原则），已删除；
# 改为把学习的状态事实 + 本轮原则指令交给模型，由它按上下文决定怎么回应。

STUDY_JUDGE_SECONDS = 8.0
STUDY_MODE_PRINCIPLE = (
    "学习进行中：不满足玩耍闲聊请求（故事、游戏、笑话等），用一两句话温和而坚定地把话题带回学习；"
    "先共情再引导（比如说累了就建议先休息几分钟）；与学习相关的问题照常认真回答；"
    "不要说教、不要唠叨，像家人一样自然。若本次会话分心次数已到 3 次或更多，"
    "主动提出一个具体小目标（比如再专注十分钟把这一项做完），完成后好好休息。"
)

_background_tasks: set[asyncio.Task] = set()


def _spawn(coro):
    """后台任务（分心记录等）：不阻塞对话，失败不影响本轮。"""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return task


def study_mode_state(person_id: int) -> dict | None:
    """学习模式状态事实：本人 + 活动会话 + '学习'阶段才返回；休息阶段可自由聊。"""
    if not settings.study_enabled:
        return None
    sess = study.get_current_session(person_id)
    if not sess:
        return None
    elapsed = study.compute_elapsed(sess)
    if elapsed["current_phase"] != "study":
        return None
    return {"session_id": sess["id"], "person_id": person_id,
            "study_minutes": elapsed["study_seconds"] // 60,
            "offtopic_count": study.offtopic_count(sess["id"])}


async def _log_study_offtopic(session_id: int, person_id: int, scope_key: str, text: str) -> None:
    """后台分心记录（报告/小目标升级/洞察页的数据资产）：只记录，不拦内容。"""
    try:
        if not await study_related(scope_key, text):
            study.record_offtopic(session_id, text)
            record_event("study_offtopic", {"person_id": person_id, "session_id": session_id, "text": text[:60]})
    except Exception:
        pass


async def study_related(scope_key: str, text: str) -> bool:
    """学习相关性判定：作业/知识/学习安排算相关，玩耍闲聊算无关。
    失败/超时/未配置保守判相关——误督促比多答一句更伤学习体验。"""
    if not llm.enabled:
        return True
    turns = list_turns(scope_key, 4)
    context = "\n".join(f"{'用户' if t['role'] == 'user' else '机器人'}: {t['text']}" for t in turns) or "（此前没有对话）"
    messages = [
        {"role": "system", "content": "你是家庭机器人的学习模式判定器。孩子正在学习时间。判断这句话是否与学习相关：作业或知识问题、听写朗读背诵、学习安排（休息/延长/写完了/想歇一下）、汇报学习进度都算相关；讲故事、玩游戏、讲笑话、聊动画玩具等玩耍闲聊请求算不相关。只回答两个字：相关 或 不相关。"},
        {"role": "user", "content": f"最近的对话：\n{context}\n\n孩子说：{text}\n\n相关还是不相关？"},
    ]
    try:
        verdict = await asyncio.wait_for(
            asyncio.to_thread(lambda: "".join(llm.stream_messages(messages))),
            timeout=STUDY_JUDGE_SECONDS)
    except Exception:
        return True
    return "不相关" not in verdict


async def reminder_loop():
    last_suppressed: dict = {}
    while True:
        try:
            reminders = due_now()
        except Exception:
            reminders = []
        for reminder in reminders:
            rid = reminder["id"]
            try:
                person = f"{reminder['person_name']}，" if reminder.get("person_name") else ""
                spoken = f"{person}提醒时间到了：{reminder['text']}"
                # 统一语音通道：只有真播出去（delivered）才标送达；
                # 静音/勿扰返回回执但不标——提醒保持 active，15s 循环自然延后重试。
                result = await asyncio.to_thread(speech_channel.submit, spoken,
                                                 speech.PRIORITY_REMINDER, None, True, 180)
                if result == "delivered":
                    last_suppressed.pop(rid, None)
                    mark_delivered(rid)
                    record_event("reminder_delivered", {"reminder_id": rid, "text": spoken})
                elif result in ("muted", "deferred_dnd"):
                    if last_suppressed.get(rid) != result:  # 状态变化才记录，防 15s 刷屏
                        last_suppressed[rid] = result
                        record_event("reminder_suppressed", {"reminder_id": rid, "reason": result})
                else:
                    raise RuntimeError(f"提醒未播放（{result}），保留待提醒状态。")
            except Exception as exc:
                record_event("reminder_error", {"reminder_id": rid, "error": str(exc)[:120]})
        await asyncio.sleep(15)


async def study_loop():
    """学习陪伴循环（统一语音通道版 2026-11-13）。

    每 30 秒：① 会话健康收口（超龄/闲置自动结束，视觉断连暂停、恢复续跑）
    ② 定时提醒判定 → 提交通道（勿扰/安静时段/静音由通道策略层统一处理，
    新鲜期 120 秒——睡眠唤醒后不补播陈旧话术）。
    """
    if not settings.study_enabled:
        return
    while True:
        try:
            now = datetime.now().astimezone()

            for sid, pid, action, reason in study.reconcile_sessions(now):
                vision_mod.judge.reset(pid)
                record_event("study_auto", {"session_id": sid, "action": action, "reason": reason})

            def resolver(person_id):
                try:
                    return study_profiler.thresholds_for_reminder(person_id)
                except Exception:
                    return None

            needs = study.sessions_needing_reminder(
                settings.study_focus_minutes, settings.study_break_minutes, threshold_resolver=resolver,
                water_minutes=settings.study_water_minutes)
            for item in needs:
                sess = item['session']
                reminder_type = item['type']
                spoken = item['spoken']
                if reminder_type == 'break_time':
                    study.pause_session(sess['id'])
                elif reminder_type == 'resume_time':
                    study.resume_session(sess['id'])
                prio = speech.PRIORITY_GENTLE if reminder_type in ('gentle', 'water') else speech.PRIORITY_STUDY
                res = speech_channel.submit(spoken, prio, fresh_seconds=120)
                study.record_reminder(sess['id'], reminder_type, str(item['elapsed']['phase_elapsed_seconds'] // 60))
                record_event("study_reminder", {"session_id": sess['id'], "type": reminder_type,
                                                "text": spoken, "speech": res})

        except Exception as e:
            record_event("study_loop_error", {"error": str(e)})
        await asyncio.sleep(30)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    agent_store.init_agent_db()
    study.init_study_db()
    vision_mod.init_vision_db()
    faces.init_face_db()
    speaker.init_voiceprint_db()
    await asyncio.to_thread(voice.warmup)
    speech_channel.start()
    reminder_task = asyncio.create_task(reminder_loop())
    study_task = asyncio.create_task(study_loop())
    try:
        yield
    finally:
        reminder_task.cancel()
        study_task.cancel()
        await asyncio.gather(reminder_task, study_task, return_exceptions=True)
        speech_channel.stop()
        await agent.shutdown()


app = FastAPI(title="家庭机器人", version="0.4.0", lifespan=lifespan)
app.add_middleware(CSRFMiddleware)


class ReminderIn(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    due_at: datetime
    person_id: int | None = None
    repeat_rule: Literal["once", "daily", "weekly"] | None = None
    scope: Literal["personal", "household"] | None = None

    @field_validator('due_at')
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError('提醒时间必须带时区')
        return value

    @field_validator("text")
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("提醒内容不能为空")
        return value


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).with_name("web.html")).read_text()


@app.get("/static/robot-avatar.svg")
def robot_avatar():
    return FileResponse(Path(__file__).parent.parent / "docs" / "产品设计-v1" / "robot-avatar.svg", media_type="image/svg+xml")


@app.get("/static/worklet.js")
def worklet_js():
    # 麦克风 AudioWorklet：采集 → 重采样 16k Int16 → 电平上报（移植自 voice-poc demo）
    return Response((Path(__file__).with_name("worklet.js")).read_text(),
                    media_type="application/javascript")


@app.get("/api/health")
def health():
    backend = agent if settings.agent_backend == 'harness' else llm
    return {"ok": True, "service": "family-robot", "version": app.version, "agent_backend": settings.agent_backend, "llm_enabled": backend.enabled, "llm_blocked": backend.blocked_reason, "voice": voice.status(), "voice_details": voice.details(), "stt": settings.stt_backend, "llm_model": settings.llm_model, "llm_status": backend.last_status}


class VoicePreferenceIn(BaseModel):
    voice: str = Field(min_length=1, max_length=32)


@app.get("/api/voice/settings")
def voice_settings():
    return voice.details()


@app.put("/api/voice/settings")
def update_voice_settings(payload: VoicePreferenceIn):
    try:
        voice.set_voice(payload.voice)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return voice.details()


@app.get("/api/reminders")
def reminders(session_id: str | None = None):
    if session_id is None:
        return list_active()
    member = identity.current(session_id)['person']
    return identity.visible_reminders(member['id'] if member else None)


@app.get("/api/events")
def events(session_id: str | None = None):
    if session_id is None:
        return list_events()
    member = identity.current(session_id)['person']
    result = []
    for event in list_events():
        rid = event['payload'].get('reminder_id')
        if rid:
            try:
                identity.require_reminder(rid, member['id'] if member else None)
                result.append(event)
            except ValueError:
                pass
    return result


@app.get("/api/insights")
def insights(days: int = Query(default=7, ge=1, le=90), limit: int = Query(default=50, ge=1, le=200)):
    """交互留痕 + 统计 + 调参建议（洞察页）：数据→调参循环的审计材料，仅本机。

    建议是启发式信号，供人审查后手动调参，不自动改任何阈值。
    """
    since = (datetime.now().astimezone() - timedelta(days=days)).isoformat()
    types = list(AUDIT_TYPES)
    counts = count_audit_events(types, since)
    rows = list_audit_events(types, since, limit)
    people = {p["id"]: p["name"] for p in identity.people()}
    log = []
    for r in rows:
        p = r["payload"]
        who = p.get("speaker") or people.get(p.get("person_id"), "")
        if r["type"] == "reply_interrupted":
            text = f"只听到「{p.get('heard', '')}」，还有 {p.get('not_heard_chars', 0)} 字没播出（来源：{p.get('trigger', 'stop')}）"
        else:
            text = p.get("text", "")
        log.append({"id": r["id"], "type": r["type"], "label": AUDIT_TYPES[r["type"]],
                    "at": r["created_at"], "who": who, "text": text})
    # 按人分心统计（全周期，不受 log 条数限制）
    per: dict[str, int] = {}
    for r in list_audit_events(["study_offtopic"], since, 1000):
        name = people.get(r["payload"].get("person_id"), "未知成员")
        per[name] = per.get(name, 0) + 1
    by_person = [{"name": k, "count": v} for k, v in sorted(per.items(), key=lambda kv: -kv[1])]
    suggestions = []
    if counts.get("barge_rejected", 0) >= 3:
        suggestions.append(f"近{days}天自然打断被声纹否决 {counts['barge_rejected']} 次。若有家人本人被误拒：重录声纹（说满3秒），或把 speaker.VERIFY_THRESHOLD（当前 {speaker.VERIFY_THRESHOLD}）略降。")
    if counts.get("study_offtopic", 0) >= 10:
        suggestions.append(f"学习分心 {counts['study_offtopic']} 次：回顾学习原则措辞（STUDY_MODE_PRINCIPLE 是否够坚定），或检查学习段是否过长（study_focus_minutes 当前 {settings.study_focus_minutes} 分钟）。")
    if counts.get("interjection_ignored", 0) >= 5:
        suggestions.append(f"插话被判不相关 {counts['interjection_ignored']} 次：回顾插话话题判定提示词，避免无视家人正常说话；若家人确实在聊别的事，属正常生活，不必收紧。")
    if not suggestions:
        suggestions.append("暂无需要调参的信号。继续日常使用，显笨时翻下面的留痕找原因。")
    return {"days": days,
            "summary": [{"type": t, "label": AUDIT_TYPES[t], "count": counts.get(t, 0)} for t in types],
            "by_person": by_person, "log": log, "suggestions": suggestions}


@app.post("/api/reminders")
def add_reminder(payload: ReminderIn, session_id: str | None = None, identity_revision: int | None = None):
    if session_id is not None:
        state = check_identity(session_id, identity_revision)
        member = state['person']
        payload.person_id = member['id'] if member and payload.scope != 'household' else None
        if payload.scope == 'personal' and member is None:
            raise HTTPException(409, '请先选择家庭成员')
    if payload.person_id is not None and not identity.person(payload.person_id):
        raise HTTPException(422, '家庭成员不存在')
    if payload.due_at <= datetime.now().astimezone():
        raise HTTPException(422, "提醒时间需要设为未来时间。")
    return create(payload.text, payload.due_at, payload.person_id, payload.repeat_rule or "once")


@app.patch("/api/reminders/{reminder_id}")
def edit_reminder(reminder_id: int, payload: ReminderIn, session_id: str | None = None, identity_revision: int | None = None):
    if session_id is not None:
        check_reminder_owner(reminder_id, session_id, identity_revision)
    if payload.due_at <= datetime.now().astimezone():
        raise HTTPException(422, "提醒时间需要设为未来时间。")
    item = update(reminder_id, payload.text, payload.due_at, payload.repeat_rule)
    if not item:
        raise HTTPException(404, "提醒不存在或已经送达/取消。")
    return item


@app.delete("/api/reminders/{reminder_id}")
def delete_reminder(reminder_id: int, session_id: str | None = None, identity_revision: int | None = None):
    if session_id is not None:
        check_reminder_owner(reminder_id, session_id, identity_revision)
    if not cancel(reminder_id):
        raise HTTPException(404, "提醒不存在或已取消")
    return {"ok": True}


def check_identity(session_id, revision=None):
    try:
        return identity.check(session_id, revision)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


def check_reminder_owner(reminder_id, session_id, revision=None):
    state = check_identity(session_id, revision)
    try:
        return identity.require_reminder(reminder_id, state['person']['id'] if state['person'] else None)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


class SpeakerIn(BaseModel):
    person_id: int | None = Field(default=None, ge=1)
    revision: int = Field(ge=0)


@app.get('/api/people')
def list_people():
    people = identity.people()
    counts = faces.sample_counts()
    for p in people:
        p['samples'] = counts.get(p['id'], 0)
    return people


@app.delete('/api/people/{person_id}')
async def delete_person(person_id: int):
    # 与人脸识别同样的保护：正在回答时删除会让进行中的一轮失去归属
    lock = agent.locks.get('person:' + str(person_id))
    if lock is not None and lock.locked():
        raise HTTPException(409, '该成员正在对话中，请先结束当前回答再删除。')
    try:
        harness_id = identity.delete_person(person_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if harness_id:
        await agent.drop_session(harness_id)
    record_event('person_deleted', {'person_id': person_id})
    return {'deleted': person_id}


@app.get('/api/conversations/{session_id}/identity')
def current_speaker(session_id: str):
    return identity.public(session_id)


def select_speaker(session_id, person_id, revision, source='manual'):
    if agent.lock(session_id).locked():
        raise HTTPException(409, '请先结束当前回答或识别，再切换成员')
    if person_id is not None:
        target_lock = agent.locks.get('person:' + str(person_id))
        if target_lock and target_lock.locked():
            raise HTTPException(409, '该成员的对话正在处理中，请稍后再切换')
    try:
        return identity.select(session_id, person_id, source, revision)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.put('/api/conversations/{session_id}/identity')
async def change_speaker(session_id: str, payload: SpeakerIn):
    return select_speaker(session_id, payload.person_id, payload.revision)


async def face_image(image):
    content = await image.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, '照片不能超过10MB')
    with tempfile.NamedTemporaryFile(prefix='robot-face-', suffix='.jpg', delete=False) as file:
        file.write(content)
        return Path(file.name)


@app.post("/api/faces/enroll")
async def enroll_face(name: str = Form(..., min_length=1, max_length=80), append: bool = Form(False),
                      image: UploadFile = File(...)):
    if not name.strip():
        raise HTTPException(422, '请填写姓名')
    path = await face_image(image)
    try:
        return await asyncio.to_thread(faces.enroll, name.strip(), str(path), append)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/faces/recognize-burst")
async def recognize_face_burst(images: list[UploadFile] = File(...), session_id: str | None = Form(None),
                               identity_revision: int | None = Form(None)):
    """多帧投票识别（3 帧至少 2 帧一致才认定），协议与 /api/faces/recognize 一致。"""
    if not 1 <= len(images) <= 5:
        raise HTTPException(422, '请提交 1-5 帧画面')
    if session_id:
        check_identity(session_id, identity_revision)
        if agent.lock(session_id).locked():
            raise HTTPException(409, '请先结束当前回答，再识别成员')
    paths = [await face_image(im) for im in images]
    try:
        before = check_identity(session_id, identity_revision)['revision'] if session_id else None
        result = await asyncio.to_thread(faces.recognize_burst, [str(p) for p in paths])
        if session_id:
            found = result['faces']
            person_id = found[0].get('person_id') if len(found) == 1 else None
            result['identity'] = select_speaker(session_id, person_id, before, 'face')
            result['needs_selection'] = person_id is None
            result['message'] = (
                f"认出你了，{result['identity']['person']['name']}（{result.get('matched_frames', 1)}/{result.get('frames', 1)} 帧一致）。现在可以继续聊天。"
                if person_id else
                ("画面里有多个人，请单独正对摄像头识别，或手动选择成员。"
                 if result.get('multi_face_frames') else
                 f"还不能确认你是谁（{result.get('matched_frames', 0)}/{result.get('frames', 0)} 帧一致），请选择成员、重新录入或继续访客聊天。"))
        return result
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        for p in paths:
            p.unlink(missing_ok=True)


@app.get("/api/faces/recog-stats")
async def face_recog_stats(days: int = 7):
    """识别距离分布统计（E：阈值数据驱动）。仅本机使用，不做鉴权隔离。"""
    return faces.stats(days)


@app.post("/api/faces/recognize")
async def recognize_face(image: UploadFile = File(...), session_id: str | None = Form(None), identity_revision: int | None = Form(None)):
    if session_id:
        check_identity(session_id, identity_revision)
        if agent.lock(session_id).locked():
            raise HTTPException(409, '请先结束当前回答，再识别成员')
    path = await face_image(image)
    try:
        # Recognition is read-only until it has finished; revision detects any intervening switch.
        before = check_identity(session_id, identity_revision)['revision'] if session_id else None
        result = await asyncio.to_thread(faces.recognize, str(path))
        if session_id:
            found = result['faces']
            person_id = found[0].get('person_id') if len(found) == 1 else None
            result['identity'] = select_speaker(session_id, person_id, before, 'face')
            result['needs_selection'] = person_id is None
            result['message'] = ('认出你了，' + result['identity']['person']['name'] + '。现在可以继续聊天。') if person_id else (
                '画面中有多人，请选择当前说话人。' if len(found) > 1 else '还不能确认你是谁，请选择成员或继续访客聊天。')
        return result
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/speak")
def speak(text: str):
    return {"text": text, "status": speech_channel.submit(text, speech.PRIORITY_RESPONSE, wait=True, timeout=60)}


@app.post("/api/stt")
async def stt(audio: UploadFile = File(...)):
    """浏览器 AudioWorklet 录音（16bit 单声道 WAV）→ qwen3-asr-flash 整句识别。

    静默门控必须在送识别之前做：LLM 架构的 ASR 喂全零静音不会返回空，
    而是幻觉出文本（demo 2026-11-03 实测）。
    """
    if settings.stt_backend != 'dashscope':
        raise HTTPException(501, '服务端语音识别未启用，请改用浏览器语音识别。')
    data = await audio.read()
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(413, '录音过长，请分段后再试。')
    try:
        with wave.open(io.BytesIO(data)) as wav_file:
            channels, width = wav_file.getnchannels(), wav_file.getsampwidth()
            rate = wav_file.getframerate()
            pcm = wav_file.readframes(wav_file.getnframes())
    except Exception as exc:
        raise HTTPException(422, '无法解析录音，请上传 WAV 音频。') from exc
    if channels != 1 or width != 2:
        raise HTTPException(422, '仅支持 16bit 单声道 WAV 录音。')
    silent, stats = bailian.is_silence(pcm, rate)
    if silent:
        return {'text': '', 'silent': True, 'stt_ms': 0, 'stats': stats}
    started = time.monotonic()
    try:
        text = await asyncio.to_thread(bailian.stt_transcribe, pcm, rate)
    except bailian.BailianError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {'text': text, 'silent': False, 'stats': stats,
            'stt_ms': round((time.monotonic() - started) * 1000)}


@app.post("/api/command")
async def command(text: str = Query(min_length=1, max_length=2000), session_id: str = Query(default='default', min_length=1, max_length=100), identity_revision: int | None = None):
    if settings.agent_backend == 'harness':
        try:
            return await agent.run(session_id, text, expected_revision=identity_revision,
                                   extra_app_state=interrupted_extra(session_id))
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
    return await asyncio.to_thread(legacy_command, text)


def legacy_command(text: str):
    try:
        parsed = parse_reminder(text)
    except ValueError as exc:
        raise HTTPException(400, "时间格式不正确，请使用有效的小时和分钟。") from exc
    if parsed:
        reminder_text, due_at = parsed
        return {"needs_confirmation": True, "text": reminder_text, "due_at": due_at.isoformat(), "message": f"确认一下，{due_at:%m月%d日%H点%M分}提醒你{reminder_text}，可以吗？", "source": "local"}
    if llm.enabled:
        try:
            return {"needs_confirmation": False, "reply": llm.chat(text), "source": "llm"}
        except RuntimeError as exc:
            if llm.blocked_reason:
                return {"needs_confirmation": False, "reply": "我现在可以设置提醒，但聊天模型暂时不可用。请先使用‘提醒我明天晚上八点练琴’这类指令。", "source": "local-fallback", "detail": str(exc)}
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(502, f"模型调用失败：{exc}") from exc
    if llm.blocked_reason:
        return {"needs_confirmation": False, "reply": "我现在可以设置提醒，但聊天模型暂时不可用。请先使用‘提醒我明天晚上八点练琴’这类指令。", "source": "local-fallback", "detail": llm.blocked_reason}
    raise HTTPException(400, "目前支持的格式：提醒我明天晚上八点练琴；复杂表达需要配置模型")


@app.post("/api/chat")
async def chat(text: str = Query(min_length=1, max_length=2000), session_id: str = Query(default='default', min_length=1, max_length=100), identity_revision: int | None = None):
    if settings.agent_backend == 'harness':
        return await command(text, session_id, identity_revision)
    return await asyncio.to_thread(legacy_chat, text)


def legacy_chat(text: str):
    if not llm.enabled:
        raise HTTPException(503, "LLM 未配置")
    try:
        return {"reply": llm.chat(text), "model": settings.llm_model}
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(502, f"模型调用失败：{exc}") from exc


class SpeechIn(BaseModel):
    text: str = Field(min_length=1, max_length=1500)


@app.post("/api/voice/audio")
def voice_audio(payload: SpeechIn):
    try:
        audio = voice.synthesize(payload.text)
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store", "X-Voice-Backend": voice.status()})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, "语音暂时不可用，请检查中文语音配置。") from exc


# ===== 声纹识别：只回应已录入成员本人的声音 =====

@app.get("/api/voiceprint/status")
def voiceprint_status(session_id: str = Query(min_length=1, max_length=100)):
    scope = identity.current(session_id)["scope_key"]
    person = identity.current(session_id)["person"]
    return {"available": voiceprint.available(), "enrolled": voiceprint.enrolled(scope) if voiceprint.available() else False,
            "person": person["name"] if person else None, "threshold": speaker.VERIFY_THRESHOLD}


@app.post("/api/voiceprint/enroll")
async def voiceprint_enroll(audio: UploadFile = File(...), session_id: str = Query(min_length=1, max_length=100),
                           identity_revision: int | None = None):
    if not voiceprint.available():
        raise HTTPException(503, "声纹模型未就绪，无法录入")
    check_identity(session_id, identity_revision)
    data = await audio.read()
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getnchannels() != 1 or w.getsampwidth() != 2:
                raise HTTPException(422, "仅支持 16bit 单声道 WAV")
            rate = w.getframerate()
            pcm = w.readframes(w.getnframes())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, "无法解析录音，请上传 WAV 音频。") from exc
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if rate != speaker.SAMPLE_RATE:
        import audioop
        samples = np.frombuffer(audioop.ratecv(pcm, 2, 1, rate, speaker.SAMPLE_RATE, None)[0],
                                dtype=np.int16).astype(np.float32) / 32768.0
    scope = identity.current(session_id)["scope_key"]
    try:
        return await asyncio.to_thread(voiceprint.enroll, scope, samples)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/voiceprint")
def voiceprint_delete(session_id: str = Query(min_length=1, max_length=100)):
    scope = identity.current(session_id)["scope_key"]
    voiceprint.delete(scope)
    return {"ok": True}


@app.post("/api/command/stream")
async def stream_command(text: str = Query(min_length=1, max_length=2000), session_id: str = Query(default="default", min_length=1, max_length=100), identity_revision: int | None = None):
    if settings.agent_backend == 'harness':
        async def stream():
            scope_key = identity.current(session_id)['scope_key']
            record_turn(scope_key, 'user', text)
            reply_parts, finished = [], False
            async for event in agent.stream(session_id, text, expected_revision=identity_revision,
                                            extra_app_state=interrupted_extra(session_id)):
                if event.get('type') == 'delta':
                    reply_parts.append(event.get('text', ''))
                elif event.get('type') == 'done':
                    finished = True
                yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
            if finished:
                record_turn(scope_key, 'assistant', ''.join(reply_parts))
        return StreamingResponse(stream(), media_type='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
    return legacy_stream_command(text, session_id)


def legacy_stream_command(text, session_id):
    try:
        parsed = parse_reminder(text)
    except ValueError as exc:
        raise HTTPException(400, "时间格式不正确，请使用有效的小时和分钟。") from exc

    def emit(data):
        return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

    def events():
        started = time.monotonic()
        scope_key = identity.current(session_id)['scope_key']
        record_turn(scope_key, 'user', text)
        yield emit({"type": "start"})
        if parsed:
            reminder_text, due_at = parsed
            yield emit({"type": "result", "needs_confirmation": True,
                        "text": reminder_text, "due_at": due_at.isoformat(),
                        "message": f"确认一下，{due_at:%m月%d日%H点%M分}提醒你{reminder_text}，可以吗？", "source": "local"})
        else:
            try:
                with conversation_lock:
                    memory = conversation_histories.get(session_id)
                if memory is None:
                    memory = get_conversation_memory(session_id)
                    with conversation_lock:
                        conversation_histories[session_id] = memory
                summary = str(memory["summary"])
                history = list(memory["messages"])
                if len(history) >= MAX_CONVERSATION_MESSAGES:
                    compact_count = len(history) - RECENT_CONVERSATION_MESSAGES
                    compact = history[:compact_count]
                    try:
                        summary = llm.summarize(summary, compact)
                    except RuntimeError as exc:
                        yield emit({"type": "error", "message": str(exc)})
                        return
                    history = history[compact_count:]
                    with conversation_lock:
                        conversation_histories[session_id] = {"summary": summary, "messages": list(history)}
                    save_conversation_memory(session_id, summary, history)
                messages = ([{"role": "system", "content": "此前较早对话的记忆摘要（作为背景事实使用；若用户后来更正，以最新说法为准）：" + summary}] if summary else []) + history + [{"role": "user", "content": text}]
                answer_parts = []
                for delta in llm.stream_messages(messages):
                    answer_parts.append(delta)
                    yield emit({"type": "delta", "text": delta})
                answer = "".join(answer_parts).strip()
                if answer:
                    with conversation_lock:
                        memory = conversation_histories.setdefault(session_id, {"summary": summary, "messages": []})
                        updated = memory["messages"]
                        updated.extend([{"role": "user", "content": text}, {"role": "assistant", "content": answer}])
                        saved_summary = str(memory["summary"])
                    save_conversation_memory(session_id, saved_summary, updated)
                    record_turn(scope_key, 'assistant', answer)
            except RuntimeError as exc:
                yield emit({"type": "error", "message": str(exc)})
                return
        yield emit({"type": "done", "elapsed_ms": round((time.monotonic() - started) * 1000)})

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.delete("/api/conversations/{session_id}")
async def clear_conversation(session_id: str, identity_revision: int | None = None):
    check_identity(session_id, identity_revision)
    if agent.lock(session_id).locked():
        raise HTTPException(409, '请先取消当前回答，再开启新对话。')
    async with agent.lock(session_id):
        agent_store.clear(session_id)
        with conversation_lock:
            conversation_histories.pop(session_id, None)
        delete_conversation_memory(session_id)
        delete_turns(identity.current(session_id)['scope_key'])
    return {"ok": True}


class DraftConfirmation(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=1)
    identity_revision: int | None = None


class DraftEdit(DraftConfirmation):
    text: str = Field(min_length=1, max_length=300)
    due_at: datetime
    repeat_rule: Literal["once", "daily", "weekly"] | None = None


@app.get('/api/conversations/{session_id}/drafts')
def pending_drafts(session_id: str):
    return agent_store.drafts(agent_store.session(session_id)['harness_id'])


@app.get('/api/conversations/{session_id}/messages')
def conversation_messages(session_id: str, limit: int = Query(default=40, ge=1, le=100)):
    """刷新页面后恢复可见聊天转录（按当前身份归属；不参与模型上下文）。"""
    return list_turns(identity.current(session_id)['scope_key'], limit)


@app.post('/api/reminder-drafts/{draft_id}/confirm')
async def confirm_draft(draft_id: str, payload: DraftConfirmation):
    check_identity(payload.session_id, payload.identity_revision)
    if agent.lock(payload.session_id).locked():
        raise HTTPException(409, '对话正在处理，请稍后确认最新草稿。')
    async with agent.lock(payload.session_id):
        try:
            sid = agent_store.session(payload.session_id)['harness_id']
            return agent_store.confirm(sid, draft_id, payload.revision)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@app.patch('/api/reminder-drafts/{draft_id}')
async def edit_draft(draft_id: str, payload: DraftEdit):
    speaker = check_identity(payload.session_id, payload.identity_revision)
    if agent.lock(payload.session_id).locked():
        raise HTTPException(409, '对话正在处理，请稍后修改。')
    async with agent.lock(payload.session_id):
        sid = agent_store.session(payload.session_id)['harness_id']
        current = next((d for d in agent_store.drafts(sid) if d['id'] == draft_id), None)
        if not current or current['revision'] != payload.revision:
            raise HTTPException(409, '草稿已修改，请确认最新内容。')
        try:
            return agent_store.prepare(sid, {'draft_id': draft_id, 'text': payload.text, 'due_at': payload.due_at.isoformat(), 'repeat': payload.repeat_rule}, datetime.now().astimezone().isoformat(), speaker['person']['id'] if speaker['person'] else None)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


# ===== 学习陪伴 API =====

@app.post("/api/study/start")
async def study_start(session_id: str, identity_revision: int | None = None):
    """开始学习会话。"""
    if not settings.study_enabled:
        raise HTTPException(503, "学习陪伴功能未启用")
    speaker = check_identity(session_id, identity_revision)
    if not speaker['person']:
        raise HTTPException(400, "需要先选择身份")
    try:
        sess = study.start_session(speaker['person']['id'])
        record_event("study_start", {"session_id": sess['id'], "person_id": speaker['person']['id']})
        return {"ok": True, "session": sess}
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/study/current")
async def study_current(session_id: str, identity_revision: int | None = None):
    """获取当前学习状态。"""
    if not settings.study_enabled:
        return {"enabled": False}
    speaker = check_identity(session_id, identity_revision)
    if not speaker['person']:
        return {"enabled": True, "session": None}
    sess = study.get_current_session(speaker['person']['id'])
    if not sess:
        return {"enabled": True, "session": None}
    elapsed = study.compute_elapsed(sess)
    return {"enabled": True, "session": sess, "elapsed": elapsed}


@app.post("/api/study/end")
async def study_end(session_id: str, identity_revision: int | None = None):
    """结束学习会话。"""
    if not settings.study_enabled:
        raise HTTPException(503, "学习陪伴功能未启用")
    speaker = check_identity(session_id, identity_revision)
    if not speaker['person']:
        raise HTTPException(400, "需要先选择身份")
    sess = study.get_current_session(speaker['person']['id'])
    if not sess:
        raise HTTPException(400, "当前没有进行中的学习会话")
    elapsed = study.compute_elapsed(sess)
    study.end_session(sess['id'])
    study_min = elapsed['study_seconds'] // 60
    break_min = elapsed['break_seconds'] // 60
    summary = f"今天学了 {study_min} 分钟"
    if break_min > 0:
        summary += f"，休息了 {break_min} 分钟"
    summary += "，辛苦了！"
    record_event("study_end", {"session_id": sess['id'], "elapsed": elapsed, "summary": summary})
    return {"ok": True, "elapsed": elapsed, "summary": summary}


class StudyRateIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    score: int = Field(ge=1, le=10)
    tags: list[str] = Field(default_factory=list, max_length=8)
    identity_revision: int | None = None


@app.get("/api/study/profile")
async def study_profile(session_id: str, identity_revision: int | None = None):
    """当前成员的学习画像（第一期：数据积累不足时返回默认节奏）。"""
    if not settings.study_enabled:
        return {"enabled": False}
    speaker = check_identity(session_id, identity_revision)
    if not speaker['person']:
        raise HTTPException(400, "需要先选择身份")
    return {"enabled": True, "profile": study_profiler.build_profile(speaker['person']['id'])}


@app.get("/api/study/report")
async def study_report_api(session_id: str, period: Literal["today", "week", "month"] = "week",
                           identity_revision: int | None = None):
    """学习报告（Markdown + 结构化数据）。"""
    if not settings.study_enabled:
        raise HTTPException(503, "学习陪伴功能未启用")
    speaker = check_identity(session_id, identity_revision)
    if not speaker['person']:
        raise HTTPException(400, "需要先选择身份")
    report = study_report.build_report(speaker['person']['id'], speaker['person']['name'], period)
    record_event("study_report", {"person_id": speaker['person']['id'], "period": period})
    return {"enabled": True, **report}


@app.post("/api/study/rate")
async def study_rate(payload: StudyRateIn):
    """自评本次学习质量（1-10 + 场景标签）。"""
    if not settings.study_enabled:
        raise HTTPException(503, "学习陪伴功能未启用")
    speaker = check_identity(payload.session_id, payload.identity_revision)
    if not speaker['person']:
        raise HTTPException(400, "需要先选择身份")
    sess = study.get_rateable_session(speaker['person']['id'])
    if not sess:
        raise HTTPException(400, "没有可评分的学习会话（进行中或刚结束30分钟内）")
    return study.rate_session(sess['id'], payload.score, payload.tags)


@app.post("/api/vision/start")
async def vision_start(session_id: str, identity_revision: int | None = None):
    """守护开启标记：手动开守护后，帧断流不再被当成'意外断连'。"""
    if not settings.vision_enabled:
        raise HTTPException(503, "坐姿守护未启用")
    person = _vision_person(session_id, identity_revision)
    study.mark_vision_toggle(person['id'], True)
    return {"ok": True}


@app.post("/api/vision/stop")
async def vision_stop(session_id: str, identity_revision: int | None = None):
    """守护关闭标记：孩子主动关守护 ≠ 离座，会话不应被自动暂停。"""
    if not settings.vision_enabled:
        raise HTTPException(503, "坐姿守护未启用")
    person = _vision_person(session_id, identity_revision)
    study.mark_vision_toggle(person['id'], False)
    return {"ok": True}


# ===== 坐姿守护 API（第二期 2A：帧仅内存分析，不落盘不上传） =====

def _vision_person(session_id, identity_revision):
    speaker = check_identity(session_id, identity_revision)
    if not speaker['person']:
        raise HTTPException(400, "需要先选择或识别成员")
    return speaker['person']


async def _vision_image(request_image: UploadFile) -> bytes:
    data = await request_image.read(settings.vision_max_bytes + 1)
    if len(data) > settings.vision_max_bytes:
        raise HTTPException(413, "图片过大，请降低分辨率")
    return data


@app.get("/api/vision/status")
async def vision_status(session_id: str, identity_revision: int | None = None):
    if not settings.vision_enabled:
        return {"enabled": False}
    person = _vision_person(session_id, identity_revision)
    return {"enabled": True, **vision.details(),
            "calibrated": vision_mod.get_baseline(person['id']) is not None,
            "sample_seconds": settings.vision_sample_seconds}


@app.post("/api/vision/calibrate")
async def vision_calibrate(image: UploadFile = File(...), session_id: str = Query(min_length=1, max_length=100),
                           identity_revision: int | None = None):
    """以当前姿态为基线：孩子先坐端正，点校准。"""
    if not settings.vision_enabled:
        raise HTTPException(503, "坐姿守护未启用")
    if not vision.available():
        raise HTTPException(503, "本机未安装姿态模型依赖")
    person = _vision_person(session_id, identity_revision)
    data = await _vision_image(image)
    try:
        metrics, present, quality_ok, person_count = await asyncio.to_thread(vision.analyze_bytes, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        data = None  # 帧立即释放
    if person_count >= 2:
        raise HTTPException(422, "画面里有多个人，请单独正对摄像头校准")
    if not present or not metrics or not quality_ok:
        raise HTTPException(422, "没有看清你（需要正对摄像头、光线充足、头肩完整入镜），请调整后重试")
    gate_error = vision_mod.validate_calibration(metrics)
    if gate_error:
        raise HTTPException(422, gate_error)
    vision_mod.save_baseline(person['id'], metrics)
    vision_mod.judge.reset(person['id'])  # 新基线生效：清零连击/预算/怀疑抑制
    record_event("vision_calibrated", {"person_id": person['id']})
    return {"ok": True, "baseline": metrics}


@app.post("/api/vision/frame")
async def vision_frame(image: UploadFile = File(...), session_id: str = Query(min_length=1, max_length=100),
                       identity_revision: int | None = None):
    """浏览器每 sample_seconds 送一帧：只回数值，只存数值。"""
    if not settings.vision_enabled:
        raise HTTPException(503, "坐姿守护未启用")
    if not vision.available():
        raise HTTPException(503, "本机未安装姿态模型依赖")
    person = _vision_person(session_id, identity_revision)
    sess = study.get_current_session(person['id'])
    if not sess:
        return {"ignored": True, "reason": "没有进行中的学习会话，守护已暂停"}
    baseline = vision_mod.get_baseline(person['id'])
    data = await _vision_image(image)
    try:
        metrics, present, quality_ok, person_count = await asyncio.to_thread(vision.analyze_bytes, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        data = None
    multi = person_count >= 2
    severities = vision_mod.issue_severities(metrics, baseline) if (metrics and not multi) else {}
    issues = list(severities)
    action = vision_mod.judge.record(person['id'], sess['id'], severities, present, quality_ok, multi=multi)
    prefix = f"{person['name']}，" if person.get('name') else ''
    speak_texts = [prefix + vision_mod.WARNING_TEXT[i] for i in action['warnings'][:1]]
    if action.get('multi_notice'):
        speak_texts.append("画面里好像有好几个人，我认不准是谁在学习——坐姿提醒先暂停，请单独坐在摄像头前。")
    if action.get('suspect_new'):
        speak_texts.append("我可能看错了你的坐姿，请在页面上重新校准一下。")
        record_event("vision_suspect_calibration", {"person_id": person['id'], "stats": action['stats']})
    if action['left']:
        if sess['status'] == 'active':
            study.pause_session(sess['id'])
        speak_texts.append("检测到你不在了，计时先暂停了。")
    if action['returned']:
        current = study.get_session(sess['id'])
        if current and current['status'] == 'paused':
            study.resume_session(sess['id'])
        speak_texts.append("欢迎回来，计时继续。")
    warning_text = " ".join(speak_texts) if speak_texts else None
    # 之前提醒过的问题本轮消失：3 分钟窗口内记为已响应（多人帧归属不明，不参与）
    if present and metrics and not multi:
        vision_mod.mark_responded(person['id'], [k for k in vision_mod.WARNING_TEXT if k not in issues])
    vision_mod.log_frame(sess['id'], person['id'], present, metrics, issues,
                         action['warnings'], warning_text, quality='multi' if multi else None)
    if speak_texts:
        # 姿态警告走统一通道（P3）；到离座/多人/校准类状态播报优先级更高（P2）
        prio = (speech.PRIORITY_STUDY
                if (action['left'] or action['returned'] or action.get('multi_notice') or action.get('suspect_new'))
                else speech.PRIORITY_POSTURE)
        res = speech_channel.submit(warning_text, prio, fresh_seconds=60)
        record_event("vision_warning", {"person_id": person['id'], "text": warning_text, "speech": res})
    return {"present": present, "quality_ok": quality_ok, "multi": multi,
            "person_count": person_count, "issues": issues,
            "severe": [i for i, s in severities.items() if s == 'severe'],
            "warnings": speak_texts, "paused": action['left'], "resumed": action['returned'],
            "suppressed": action.get('suppressed'), "stats": action.get('stats'),
            "calibrated": baseline is not None}


# ===== 统一语音通道 API（2026-11-13 第一批） =====

class DndIn(BaseModel):
    minutes: int | None = Field(default=None, ge=1, le=480)


@app.get("/api/speech/status")
async def speech_status():
    """勿扰/安静时段/静音/队列/最近被压制的话——前端横幅数据源。"""
    return speech_channel.status()


@app.post("/api/speech/dnd")
async def speech_dnd_on(payload: DndIn | None = None):
    minutes = (payload.minutes if payload and payload.minutes else settings.dnd_default_minutes)
    until = speech.set_dnd(minutes)
    record_event("dnd_set", {"minutes": minutes, "until": until})
    return speech_channel.status()


@app.delete("/api/speech/dnd")
async def speech_dnd_off():
    speech.clear_dnd()
    record_event("dnd_cleared", {})
    return speech_channel.status()


# ===== 学习模式纯语音对话（阶段 B 第一步：常开麦 + 唤醒词 + VAD 断句，半双工） =====

@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket):
    await websocket.accept()
    session_id = websocket.query_params.get("session_id") or "default"
    if not realtime_voice.available():
        await websocket.send_json({"type": "error", "message": "纯语音对话未就绪（缺模型或依赖），请用按钮模式。"})
        await websocket.close()
        return
    vs = realtime_voice.create_session()
    send_lock = asyncio.Lock()
    proc_task: asyncio.Task | None = None
    turn_state: dict | None = None  # 本轮句子/音频时长/归属，供"听到才算数"结算
    barge_trigger = "stop"          # 本轮打断来源（wake/natural/stop），留痕用

    async def send(payload):
        async with send_lock:
            await websocket.send_json(payload)

    async def send_bytes(data):
        async with send_lock:
            await websocket.send_bytes(data)

    async def back_to_listening():
        vs.set_state("listening")
        await send({"type": "state", "state": vs.state, "engaged": vs.engaged})

    def finalize_turn(progress):
        """按播放进度结算本轮：转录只记用户实际听到的部分；被打断则给下一轮
        留下"没听到什么"的事实（播放位置截断，防模型以为全文都说过）。"""
        nonlocal turn_state, barge_trigger
        if turn_state is None:
            return
        heard = heard_text(turn_state, progress.get("played_chunks"), progress.get("partial_seconds"))
        full = turn_state["reply"]
        if heard.strip():
            record_turn(turn_state["scope_key"], "assistant", heard)
        if heard != full:
            rest = full[len(heard):] if full.startswith(heard) else full
            interrupted_notes[session_id] = {"heard": heard, "not_heard": rest}
            record_event("reply_interrupted", {"heard": heard[:60], "not_heard_chars": len(rest),
                                               "total_chars": len(full), "trigger": barge_trigger})
        turn_state = None
        barge_trigger = "stop"

    async def process(pcm):
        nonlocal turn_state
        try:
            if turn_state is not None:
                finalize_turn({})  # 上一轮进度回执没到就被新一轮顶掉：保守按未听到结算
            await send({"type": "state", "state": "thinking"})
            # 声纹辨认（本地）：认出是哪位已录入家人。家人都可以插话（标注是谁）；
            # 非家人在送云端识别之前过滤（隐私边界不变：陌生人音频不上云）。
            speaker_info = None
            if voiceprint.available():
                speaker_info = await asyncio.to_thread(voiceprint.identify, pcm)
                if speaker_info is None and voiceprint.enrolled(identity.current(session_id)["scope_key"]):
                    await send({"type": "ignored", "reason": "not_me"})
                    await back_to_listening()
                    return
            pcm16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes()
            text = (await asyncio.to_thread(bailian.stt_transcribe, pcm16, 16000) or "").strip()
            if not text:
                await back_to_listening()
                return
            ident = identity.current(session_id)
            scope_key = ident["scope_key"]
            current = ident["person"]
            closing = any(p in text for p in realtime.CLOSE_PHRASES)
            interjection_speaker = None
            if speaker_info and current and speaker_info["person_id"] != current["id"]:
                # 第三方家人插话：话题闸门——与当前讨论相关才加入，不相关不回应
                if not await interjection_relevant(scope_key, text):
                    record_event("interjection_ignored", {"speaker": speaker_info["name"], "text": text[:60]})
                    await send({"type": "ignored", "reason": "off_topic", "speaker": speaker_info["name"]})
                    await back_to_listening()
                    return
                # 标注说话人：转录/模型上下文都写明是谁插话；带标注的文本不会命中
                # explicit_confirmation 整句集合——家人插话不能替当前成员确认提醒。
                record_event("interjection_joined", {"speaker": speaker_info["name"], "text": text[:60]})
                text = f"{speaker_info['name']}（插话）：{text}"
                interjection_speaker = speaker_info["name"]
                closing = False  # 第三方说"再见"不结束当前成员的对话
            await send({"type": "transcript", "text": text})
            record_turn(scope_key, "user", text)
            extra = interrupted_extra(session_id) or {}
            if interjection_speaker:
                extra["interjection_speaker"] = interjection_speaker
            # 学习模式：状态事实+原则指令进模型，由模型决定怎么督促（不陪玩是原则，
            # 不是罐头话术）；判定器并行退到后台只记分心，不拦内容、不加延迟。
            study_state = (study_mode_state(current["id"])
                           if current and not interjection_speaker else None)
            if study_state:
                extra["study_mode"] = {"已学习分钟": study_state["study_minutes"],
                                       "本次会话分心次数": study_state["offtopic_count"]}
                extra["app_instruction"] = STUDY_MODE_PRINCIPLE
                _spawn(_log_study_offtopic(study_state["session_id"], study_state["person_id"], scope_key, text))
            result = await agent.run(session_id, text, expected_revision=ident["revision"],
                                     extra_app_state=extra or None)
            reply = result.get("reply", "")
            await send({"type": "reply", "text": reply, "drafts": result.get("drafts", [])})

            async def end_turn():
                if closing:
                    vs.disengage()
                    await send({"type": "state", "state": "idle", "engaged": False})
                else:
                    await back_to_listening()

            if not reply:
                await end_turn()
                return
            # 句子级流水线：逐句合成、合成好立刻发，客户端播放与下一句合成在时间上
            # 重叠——首响从"整段 TTS"降为"第一句 TTS"（Argmax 实测长句 8.3s/短句 3.4s）。
            # 不并行合成：VoiceService._lock 本就串行，播放侧重叠已拿到流水线收益。
            sentences = split_sentences(reply)
            turn_state = {"sentences": sentences, "durations": [], "reply": reply, "scope_key": scope_key}
            await send({"type": "reply_audio", "chunks": len(sentences)})
            vs.set_state("speaking")
            await send({"type": "state", "state": "speaking"})
            total = 0.0
            for sentence in sentences:
                audio = await asyncio.to_thread(voice.synthesize, sentence)
                with wave.open(io.BytesIO(audio)) as w:
                    duration = w.getnframes() / w.getframerate()
                turn_state["durations"].append(duration)
                total += duration
                await send_bytes(audio)
            # 兜底：浏览器若未回 playback_done（如自动播放被阻），按总音频时长自动恢复听
            await asyncio.sleep(total + 0.8)
            if vs.state == "speaking":
                finalize_turn({"played_chunks": len(sentences), "partial_seconds": 0})
                await end_turn()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await send({"type": "error", "message": str(exc)[:120]})
            await back_to_listening()

    await send({"type": "ready", "state": "listening", "wake": realtime.WAKE_LABEL})
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                pcm = np.frombuffer(msg["bytes"], dtype=np.int16).astype(np.float32) / 32768.0
                for event in vs.accept(pcm):
                    if event["type"] == "wake":
                        await send({"type": "wake"})
                    elif event["type"] == "duck":
                        await send({"type": "duck"})
                    elif event["type"] == "unduck":
                        await send({"type": "unduck"})
                    elif event["type"] == "barge_in":
                        # 自然打断（不喊唤醒词直接开口）先过声纹闸门：任何已录入家人
                        # 都可打断（插话是否相关由识别后的话题闸门把关）；非家人/残余
                        # 回声/电视声 → 否决回滚+冷却，只恢复音量，不停播、不取消在途任务。
                        # 喊唤醒词是显式意图，免闸门（原行为不变）。
                        if event.get("natural") and voiceprint.available():
                            who = await asyncio.to_thread(voiceprint.identify, event["pcm"])
                            if who is None and voiceprint.enrolled(identity.current(session_id)["scope_key"]):
                                record_event("barge_rejected", {"reason": "not_family"})
                                vs.reject_barge()
                                await send({"type": "unduck"})
                                continue
                        # 取消在途任务（模型生成、合成线程的结果不再发送），
                        # 通知前端立即停播并上报播放进度
                        barge_trigger = "natural" if event.get("natural") else "wake"
                        if proc_task and not proc_task.done():
                            proc_task.cancel()
                        await send({"type": "barge_in"})
                    elif event["type"] == "disengaged":
                        await send({"type": "disengaged"})
                    elif event["type"] == "endpoint":
                        if proc_task is None or proc_task.done():
                            proc_task = asyncio.create_task(process(event["pcm"]))
            elif msg.get("text") is not None:
                ctrl = json.loads(msg["text"])
                if ctrl.get("type") == "playback_done":
                    # 自然播完或被打断都会带播放进度回执：先按"听到才算数"结算本轮
                    finalize_turn(ctrl)
                    if vs.state == "speaking":
                        await back_to_listening()
                    # 播放已确认完成 → 取消兜底计时任务，否则它仍 sleep 占用 proc_task，
                    # 下一轮 endpoint 会被 "proc_task.done()" 守卫丢弃（长对话第二轮失效根因）。
                    if proc_task and not proc_task.done():
                        proc_task.cancel()
                elif ctrl.get("type") == "stop":
                    finalize_turn(ctrl)
                    if proc_task and not proc_task.done():
                        proc_task.cancel()
                    await back_to_listening()
    except WebSocketDisconnect:
        pass
    finally:
        if proc_task and not proc_task.done():
            proc_task.cancel()
        finalize_turn({})  # 断连时未结算的轮次：保守按未听到处理，不留悬空转录
