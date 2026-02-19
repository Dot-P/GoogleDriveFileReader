from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List

import chainlit as cl
from agents import Runner
from agents.items import ItemHelpers
from agents.stream_events import RunItemStreamEvent

from app.tools.csv_exporter import pop_pending_csv_files

CSV_BLOCK_PATTERN = re.compile(r"```csv\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)


@dataclass(slots=True)
class AgentRunResult:
    content: str
    elements: List[cl.File]


class AgentRunService:
    """Encapsulate the logic required to execute an agent and stream updates."""

    def __init__(self, *, max_turns: int = 30, stream_char_limit: int = 160) -> None:
        self._max_turns = max_turns
        self._stream_char_limit = stream_char_limit

    async def run(self, agent: Any, user_input: str, conversation_id: str | None) -> AgentRunResult:
        step_logs: list[str] = []
        step_count = 0
        async with cl.Step(name="エージェント実行", type="thinking") as agent_step:
            streaming_result = Runner.run_streamed(
                agent,
                user_input,
                conversation_id=conversation_id,
                max_turns=self._max_turns,
            )
            try:
                async for event in streaming_result.stream_events():
                    description = self._format_run_item_stream_event(event)
                    if not description:
                        continue
                    step_count += 1
                    line = f"Step {step_count}: {description}"
                    step_logs.append(line)
                    await agent_step.stream_token(f"{line}\n")
            except Exception:
                agent_step.output = "エージェント実行中にエラーが発生しました。"
                raise
            else:
                if step_logs:
                    summary = "\n".join(step_logs)
                    agent_step.output = f"{summary}\n\n完了: {step_count} ステップ"
                else:
                    agent_step.output = "完了: ステップは発生しませんでした"

        response_text = streaming_result.final_output
        if not isinstance(response_text, str):
            response_text = str(response_text)

        message_body, csv_blocks = self._extract_csv_blocks(response_text)
        tool_files = pop_pending_csv_files()
        elements: list[cl.File] = [
            cl.File(name=name, content=data, mime="text/csv") for name, data in tool_files
        ]
        elements.extend(
            cl.File(name=name, content=csv_text.encode("utf-8"), mime="text/csv")
            for name, csv_text in csv_blocks
        )

        return AgentRunResult(content=message_body, elements=elements)

    def _format_run_item_stream_event(self, event: RunItemStreamEvent) -> str | None:
        item = getattr(event, "item", None)
        if item is None:
            return None

        item_type = getattr(item, "type", "")

        if item_type == "message_output_item":
            text = ItemHelpers.text_message_output(item)
            if text:
                return self._truncate_stream_text(text)
            return "応答メッセージを生成しました。"

        if item_type == "tool_call_item":
            tool_name = self._safe_attr(item.raw_item, "name") or self._safe_attr(
                item.raw_item, "type"
            )
            if tool_name:
                return f"ツール `{tool_name}` を呼び出し中です。"
            return "ツールを呼び出し中です。"

        if item_type == "tool_call_output_item":
            output_text = self._truncate_stream_text(
                self._stringify_value(getattr(item, "output", ""))
            )
            if output_text:
                return f"ツールの結果: {output_text}"
            return "ツールの結果を受け取りました。"

        if item_type == "reasoning_item":
            summary_entries = getattr(item.raw_item, "summary", None) or []
            summary_text = " ".join(
                text
                for text in (self._safe_attr(entry, "text") for entry in summary_entries)
                if text
            )
            if summary_text:
                return f"思考中: {summary_text}"
            return "思考過程を更新しました。"

        if item_type == "handoff_call_item":
            target_name = self._safe_attr(item.raw_item, "name")
            if target_name:
                return f"`{target_name}` へのハンドオフを要求しました。"
            return "別エージェントへのハンドオフを要求しました。"

        if item_type == "handoff_output_item":
            target_agent = getattr(getattr(item, "target_agent", None), "name", None)
            if target_agent:
                return f"`{target_agent}` にハンドオフしました。"
            return "ハンドオフが完了しました。"

        if item_type == "mcp_list_tools_item":
            server_name = self._safe_attr(item.raw_item, "server_name")
            if server_name:
                return f"MCP `{server_name}` のツール一覧を取得しています。"
            return "MCP のツール一覧を取得しています。"

        if item_type == "mcp_approval_request_item":
            detail = self._safe_attr(item.raw_item, "description") or self._safe_attr(
                item.raw_item, "server_name"
            )
            if detail:
                return f"MCP 承認をリクエスト: {detail}"
            return "MCP 承認をリクエストしました。"

        if item_type == "mcp_approval_response_item":
            decision = self._safe_attr(item.raw_item, "decision") or self._safe_attr(
                item.raw_item, "status"
            )
            if decision:
                return f"MCP 承認への応答: {decision}"
            return "MCP 承認への応答を受信しました。"

        return event.name.replace("_", " ")

    def _extract_csv_blocks(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        csv_blocks: list[tuple[str, str]] = []

        def _replace(match: re.Match[str]) -> str:
            csv_text = match.group(1).strip()
            if not csv_text:
                return ""
            name = f"result-{len(csv_blocks) + 1}.csv"
            csv_blocks.append((name, csv_text))
            return ""

        cleaned_text = CSV_BLOCK_PATTERN.sub(_replace, text).strip()
        if csv_blocks:
            placeholders = "\n".join(f"[CSV {name} を添付しました]" for name, _ in csv_blocks)
            cleaned_text = f"{cleaned_text}\n\n{placeholders}" if cleaned_text else placeholders

        return cleaned_text or "CSVファイルを添付しました。", csv_blocks

    def _truncate_stream_text(self, text: str) -> str:
        compact = " ".join(text.split())
        if len(compact) <= self._stream_char_limit:
            return compact
        return compact[: self._stream_char_limit - 3] + "..."

    @staticmethod
    def _stringify_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore")
        return str(value)

    @staticmethod
    def _safe_attr(obj: Any, attr: str) -> str | None:
        if obj is None:
            return None
        if isinstance(obj, dict):
            value = obj.get(attr)
        else:
            value = getattr(obj, attr, None)

        if value is None:
            return None

        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore")

        return str(value)


__all__ = ["AgentRunResult", "AgentRunService"]
