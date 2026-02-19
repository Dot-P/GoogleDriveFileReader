from __future__ import annotations

from typing import Mapping, Sequence

from agents import Agent, ModelSettings
from agents.mcp import MCPServerStdio

from app.tools.csv_exporter import csv_export_tool
from app.tools.google_drive_search import google_drive_search_tool
from app.tools.chat_memory_search import chat_memory_search_tool


def _build_instructions(base: str, guidance: str | None) -> str:
    if guidance:
        return f"{base}\n\nユーザーからの追加指示:\n{guidance}"
    return base


def build_slack_agent(model: str, server: MCPServerStdio, guidance: str | None = None) -> Agent:
    instructions = _build_instructions("Slackの参照/投稿が必要なら Slack MCP ツールを使ってください。read権限はありますが、write権限はないのでread権限でできる範囲のことをしてください。", guidance)
    return Agent(
        name="slack",
        model=model,
        instructions=instructions,
        mcp_servers=[server],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_aws_agent(model: str, servers: Sequence[MCPServerStdio], guidance: str | None = None) -> Agent:
    instructions = _build_instructions("AWSの参照が必要なら AWS MCP ツールを使ってください。", guidance)
    return Agent(
        name="aws",
        model=model,
        instructions=instructions,
        mcp_servers=list(servers),
        model_settings=ModelSettings(tool_choice="auto"),
    )

def build_llama_agent(model: str, server: MCPServerStdio, guidance: str | None = None) -> Agent:
    instructions = _build_instructions("GoogleDriveの知識データベースの参照が必要なら Llama MCP ツールを使ってください。検索ワードはできるだけ短い方がいいです。", guidance)
    return Agent(
        name="google drive",
        model=model,
        instructions=instructions,
        mcp_servers=[server],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_db_agent(model: str, server: MCPServerStdio, guidance: str | None = None) -> Agent:
    instructions = _build_instructions("データベースに関する質問がある場合は DB MCP ツールを使ってください。", guidance)
    return Agent(
        name="db",
        model=model,
        instructions=instructions,
        mcp_servers=[server],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_bitbucket_agent(model: str, server: MCPServerStdio, guidance: str | None = None) -> Agent:
    instructions = _build_instructions("Bitbucketの参照が必要なら Bitbucket MCP ツールを使ってください。", guidance)
    return Agent(
        name="bitbucket",
        model=model,
        instructions=instructions,
        mcp_servers=[server],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_csv_agent(model: str) -> Agent:
    instructions = (
        "ユーザーがデータをCSVで欲しいときは export_csv ツールを使って構造化データをファイルにしてください。"
        " rows には各行の辞書を渡し、必要に応じて filename や columns を指定します。"
    )
    return Agent(
        name="csv_exporter",
        model=model,
        instructions=instructions,
        tools=[csv_export_tool],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_google_drive_agent(model: str, guidance: str | None = None) -> Agent:
    instructions = _build_instructions(
        "GoogleDriveのドキュメント参照が必要なら google_drive_search ツールで検索してください。"
        "回答は検索結果の内容に基づいて具体的に説明してください。"
        "Google系ドキュメントを除いたファイルは https://drive.google.com/drive/u/0/folders/<folder id> "
        "または https://drive.google.com/file/d/<file id>/view のリンクで閲覧できます。",
        guidance,
    )
    return Agent(
        name="google_drive",
        model=model,
        instructions=instructions,
        tools=[google_drive_search_tool],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_chat_memory_agent(model: str, guidance: str | None = None) -> Agent:
    instructions = _build_instructions(
        "このチャットの履歴（他ユーザーのアクティビティ含む）を参照する必要がある場合は "
        "chat_memory_search ツールを使ってください。"
        "ユーザー名や日時は日本時間(JST)として解釈し、必要なら自然言語から推定してください。"
        "ユーザー名が指定されていない場合は user_name を空で呼び出し、"
        "返ってきた候補から選択して再度検索してください。",
        guidance,
    )
    return Agent(
        name="chat_memory",
        model=model,
        instructions=instructions,
        tools=[chat_memory_search_tool],
        model_settings=ModelSettings(tool_choice="required"),
    )


def build_router_agent(
    model: str,
    slack_server: MCPServerStdio | None,
    aws_servers: Sequence[MCPServerStdio],
    llama_server: MCPServerStdio | None,
    db_server: MCPServerStdio | None,
    bitbucket_server: MCPServerStdio | None,
    user_guidance: Mapping[str, str] | None = None,
    mcp_settings: Mapping[str, bool] | None = None,
) -> Agent:
    guidance = user_guidance or {}
    enabled = mcp_settings or {}
    tools = []
    if enabled.get("slack_mcp", False) and slack_server:
        slack_agent = build_slack_agent(model, slack_server, guidance.get("slack_mcp"))
        tools.append(
            slack_agent.as_tool(
                tool_name="slack_mcp",
                tool_description="Slackの参照が必要な場合に使用します。read権限のみです。",
            )
        )
    if enabled.get("aws_cloudwatch_mcp", False) and aws_servers:
        aws_agent = build_aws_agent(model, aws_servers, guidance.get("aws_cloudwatch_mcp"))
        tools.append(
            aws_agent.as_tool(
                tool_name="aws_cloudwatch_mcp",
                tool_description="AWSの参照が必要な場合に使用します。",
            )
        )
    if enabled.get("llama_mcp", False) and llama_server:
        llama_agent = build_llama_agent(model, llama_server, guidance.get("llama_mcp"))
        tools.append(
            llama_agent.as_tool(
                tool_name="llama_mcp",
                tool_description="GoogleDriveの知識データベースの参照が必要な場合に使用します。",
            )
        )
    if enabled.get("db_mcp", False) and db_server:
        db_agent = build_db_agent(model, db_server, guidance.get("db_mcp"))
        tools.append(
            db_agent.as_tool(
                tool_name="db_mcp",
                tool_description="データベースの参照が必要な場合に使用します。",
            )
        )
    if enabled.get("bitbucket_mcp", False) and bitbucket_server:
        bitbucket_agent = build_bitbucket_agent(
            model, bitbucket_server, guidance.get("bitbucket_mcp")
        )
        tools.append(
            bitbucket_agent.as_tool(
                tool_name="bitbucket_mcp",
                tool_description="Bitbucketの参照が必要な場合に使用します。",
            )
        )
    if enabled.get("google_drive_mcp", False):
        google_drive_agent = build_google_drive_agent(
            model,
            guidance.get("google_drive_mcp"),
        )
        tools.append(
            google_drive_agent.as_tool(
                tool_name="google_drive_docs",
                tool_description="GoogleDriveのドキュメント参照が必要な場合に使用します。",
            )
        )
    if enabled.get("chat_memory_mcp", False):
        chat_memory_agent = build_chat_memory_agent(
            model,
            guidance.get("chat_memory_mcp"),
        )
        tools.append(
            chat_memory_agent.as_tool(
                tool_name="chat_memory_mcp",
                tool_description="このチャット内の他ユーザーのやり取りを参照する必要がある場合に使用します。",
            )
        )
    csv_agent = build_csv_agent(model)
    base_instructions = (
        "ユーザの質問を見て、必要なら適切な専門エージェントに引き継いでください。"
        "できるだけユーザに質問で返さず、結果を出力してください。"
        "Slack/AWS/GoogleDrive/DB/Bitbucketの参照が必要な場合はそれぞれのエージェントに、"
        "CSVエクスポートが必要な場合は csv_exporter エージェントに引き継いでください。"
    )

    if enabled.get("chat_memory_mcp", False):
        base_instructions += (
            "\n\n他ユーザーについて聞かれた場合や、"
            "誰がこのチャットを使っているかを知りたい場合は "
            "chat_memory_mcp を使って確認してください。"
            "参照対象はあくまでこのチャット内の履歴です。"
        )

    return Agent(
        name="router",
        model=model,
        instructions=base_instructions,
        # handoffs=[slack_agent, aws_agent, llama_agent, db_agent, csv_agent],
        tools=[
            *tools,
            csv_agent.as_tool(
                tool_name="export_csv",
                tool_description="構造化データをCSVファイルでエクスポートする場合に使用します。",
            ),
        ],
    )
__all__ = [
    "build_aws_agent",
    "build_router_agent",
    "build_slack_agent",
    "build_llama_agent",
    "build_db_agent",
    "build_bitbucket_agent",
    "build_csv_agent",
    "build_google_drive_agent",
    "build_chat_memory_agent",
]
