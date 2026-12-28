"""Opt-in progress communication; reminders ride existing model requests, never start their own."""

# ====================================================================================================================
# 模块导读：progress.py —— 零额外调用的长任务进度播报与静默预算状态机
# ====================================================================================================================
# 1. 模块定位与调用关系：
#    仅在配置显式开启 `progress_updates: true` 时由 `agent.py` 启用：
#      - 构造系统提示词时追加 `PROMPT`；
#      - 每次进入 `run_turn()` 新建一个 `Reminder()` 实例；
#      - 每次发起模型调用前查询 `progress.note()`，若返回提醒文本则作为 `[harness]` 便签附加到本轮请求；
#      - 每次收到模型回复后把面向用户的纯文本传给 `progress.observe(reply)`。
#
# 2. 核心设计思想（“搭便车”而非独立 summarizer）：
#    绝不另起一次 LLM 调用去总结进度（那样既增加延迟/费用，又容易与主会话上下文割裂），而是：
#      (a) 用系统指令教会模型在发出 tool call 的同一条响应里顺手写一句简短进展；
#      (b) 当模型长时间只调用工具不说话时，把 `REMINDER` 搭在“下一次本来就要发的请求”上推给模型。
#
# 3. 一个极易踩坑的 Agent 协议约束（见 PROMPT 与 REMINDER 尾部强调）：
#    在 `agent.py` 的回合循环中，模型一旦输出**不带任何 tool call** 的回复，整个 turn 就会立刻终止！
#    如果模型只说一句“我接下来去跑测试”却忘了附带工具调用，Agent 会当场停工空转。因此文案反复明确要求：
#    “只要还有活没干完，进度更新必须与下一次 tool call 放在同一条消息里。”
# ====================================================================================================================
from __future__ import annotations

import time
from typing import Callable

# 附加到系统提示词末尾的行为规范：约束“报什么（发现/转向/阻塞）”与“不报什么（内部思考/逐条复读工具名）”，
# 并强调多步操作合并播报与同消息附带 tool call 的回合协议。
PROMPT = """
## Progress updates
Before your first tool call, state in one sentence what you are about to do. While working, give short updates at
key moments: when you find something, change direction, or hit a blocker. Brief is good; silent is not. One sentence
per update is almost always enough. Use the person's language.
Share useful findings, decisions and next steps, not your internal deliberation. Group related operations into one
update rather than narrating each tool call. Do not invent progress or repeat an update when nothing has changed.
Before a lengthy operation, briefly say what you are doing and why. If work remains, include your update with the
next tool call in the same response: a reply without a tool call ends your turn. Finish with the result, not a promise
to keep working.
"""
# 静默超标时通过 `agent.append_note()` 注入的 harness 提醒；前缀 `[harness]` 沿用内核统一的系统注记约定。
REMINDER = ("[harness] The user hasn't heard from you in a while. As you continue, keep them updated when there's "
            "something to tell: a finding, a change of plan, or a blocker. One short sentence is enough; don't "
            "narrate internal deliberation or invent progress. If work remains, include the update with your next "
            "tool call in the same response.")
# 双维度静默阈值与防刷屏上限（魔改调参入口）：
# - SILENT_RESPONSES=5：快速连续调工具 5 次一言不发即提醒；
# - SILENT_SECONDS=60 ：即便只调了 1-2 次工具，但因编译/测试耗时超过 60 秒无可见文本，也触发提醒；
# - MAX_REMINDERS=3   ：同一段静默期内最多提醒 3 次，避免模型顽固沉默时把 transcript 塞满重复提醒。
SILENT_RESPONSES = 5
SILENT_SECONDS = 60
MAX_REMINDERS = 3


class Reminder:
    """One user turn's silence budget. Tool output and reasoning are not user-facing progress reports."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        # 使用单调时钟 `time.monotonic` 免疫系统时间跳变/NTP 回拨；允许注入自定义 clock 便于单测无等待验证。
        self.clock = clock or time.monotonic
        self.since = self.clock()
        self.silent = 0
        self.sent = 0

    def observe(self, text: str) -> None:
        # 只统计面向用户的正文 `text`（不含 tool output 与思维链 reasoning）。
        # 只要模型输出了任何非空白文本，就视为“已向用户交代进展”，同时把静默计数和已提醒次数全部清零，
        # 让后续阶段重新获得完整的提醒额度。
        if text.strip():
            self.since = self.clock()
            self.silent = self.sent = 0
        else:
            self.silent += 1

    def note(self) -> str | None:
        # 守卫 1：`not self.silent` 既防止回合第一枪（尚无静默回复）就误发提醒，也防止刚提醒完后在模型还没
        # 产生下一次静默回复前重复触发；`self.sent >= MAX_REMINDERS` 给静默提醒设置硬上限。
        if not self.silent or self.sent >= MAX_REMINDERS:
            return None
        # 守卫 2：双阈值取 OR——既未达到连续静默次数，也未超过静默墙钟时长，则继续容忍。
        if self.silent < SILENT_RESPONSES and self.clock() - self.since < SILENT_SECONDS:
            return None
        self.sent += 1
        # Re-arm from this reminder, not from the original update, so time-based reminders cannot pile up.
        # 关键防堆积逻辑：同时归零 `silent` 并把 `since` 刷新到当前时刻。如果不刷新 `since`，那么在超 60 秒
        # 触发第 1 次提醒后，下一轮哪怕只再静默 1 次，`clock() - since >= 60` 仍立刻为真，会造成连续 3 轮
        # 密集连发提醒。
        self.silent = 0
        self.since = self.clock()
        return REMINDER
