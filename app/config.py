import os
from typing import Tuple

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
DEFAULT_GOOGLE_PICKER_REDIRECT_URI = "http://localhost:8000/"


def get_slack_credentials() -> Tuple[str, str]:
    """Return the Slack Bot token and team ID, ensuring both exist."""
    slack_bot = os.getenv("SLACK_BOT_TOKEN")
    slack_team = os.getenv("SLACK_TEAM_ID")
    if not slack_bot or not slack_team:
        raise RuntimeError("SLACK_BOT_TOKEN / SLACK_TEAM_ID が不足しています。")
    return slack_bot, slack_team

def get_llama_credentials() -> Tuple[str, str, str, str]:
    """Return the Llama API credentials, ensuring all exist."""
    llama_api_key = os.getenv("LLAMA_API_KEY")
    llama_project_id = os.getenv("LLAMA_PROJECT_ID")
    llama_org_id = os.getenv("LLAMA_ORG_ID")
    llama_index_name = os.getenv("LLAMA_INDEX_NAME")
    if not all([llama_api_key, llama_project_id, llama_org_id, llama_index_name]):
        raise RuntimeError("LLAMA_API_KEY / LLAMA_PROJECT_ID / LLAMA_ORG_ID / LLAMA_INDEX_NAME が不足しています。")
    return llama_api_key, llama_project_id, llama_org_id, llama_index_name


def get_google_picker_config() -> Tuple[str, str, str | None, str | None] | None:
    api_key = os.getenv("GOOGLE_PICKER_API_KEY")
    client_id = os.getenv("GOOGLE_PICKER_CLIENT_ID")
    origin = os.getenv("GOOGLE_PICKER_ORIGIN")
    redirect_uri = (
        (os.getenv("GOOGLE_PICKER_REDIRECT_URI") or "").strip()
        or DEFAULT_GOOGLE_PICKER_REDIRECT_URI
    )
    if not api_key or not client_id:
        return None
    return api_key, client_id, origin, redirect_uri


def get_job_worker_count() -> int:
    value = (os.getenv("JOB_WORKER", "") or "").strip()
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = 4
    return max(1, parsed)


__all__ = [
    "MODEL",
    "client",
    "DEFAULT_GOOGLE_PICKER_REDIRECT_URI",
    "get_slack_credentials",
    "get_llama_credentials",
    "get_google_picker_config",
    "get_job_worker_count",
]
