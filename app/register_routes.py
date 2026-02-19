from __future__ import annotations

from pathlib import Path
from string import Template

from fastapi import HTTPException, status
from fastapi.responses import HTMLResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, model_validator

from chainlit.logger import logger
from chainlit.server import app, router, build_dir

from app.auth_db import InvalidUserDataError, UserAlreadyExistsError, create_user


class RegisterPayload(BaseModel):
    username: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=8, max_length=255)
    password_confirm: str = Field(min_length=8, max_length=255)

    @model_validator(mode="after")
    def validate_passwords(self):
        if self.password != self.password_confirm:
            raise ValueError("確認用パスワードが一致しません。")
        return self


class RegisterResponse(BaseModel):
    success: bool
    username: str


async def register_user(payload: RegisterPayload) -> RegisterResponse:
    try:
        user = create_user(username=payload.username, password=payload.password)
    except UserAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="このユーザー名は既に登録されています。",
        ) from None
    except InvalidUserDataError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None

    return RegisterResponse(success=True, username=user.username)


async def register_page() -> HTMLResponse:
    return HTMLResponse(content=_REGISTER_PAGE_HTML)


def _resolve_chainlit_asset(pattern: str) -> str | None:
    assets_dir = Path(build_dir) / "assets"
    if not assets_dir.exists():
        logger.warning("Chainlit assets directory %s was not found.", assets_dir)
        return None

    matches = sorted(assets_dir.glob(pattern))
    if not matches:
        logger.warning(
            "Chainlit asset matching pattern '%s' was not found inside %s.",
            pattern,
            assets_dir,
        )
        return None

    return f"/assets/{matches[0].name}"


_CHAINLIT_CSS_HREF = _resolve_chainlit_asset("index-*.css")


_REGISTER_PAGE_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="ja">
  <head>
    <meta charset="utf-8">
    <title>ユーザー登録 | lab_aigent_memory</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+JP:wght@400;500;600&display=swap" rel="stylesheet">
    $css_link
    <style>
      :root {
        color-scheme: light dark;
        --cl-font-sans: "Inter", "Noto Sans JP", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        --cl-bg: #edf1ff;
        --cl-card: rgba(255, 255, 255, 0.95);
        --cl-border: rgba(148, 163, 184, 0.45);
        --cl-text: #0f172a;
        --cl-muted: #5b647b;
        --cl-primary: #6d4aff;
        --cl-primary-dark: #5132c3;
        --cl-shadow: rgba(15, 23, 42, 0.18);
        --cl-input-bg: rgba(255, 255, 255, 0.9);
        --cl-input-border: rgba(148, 163, 184, 0.45);
        --cl-success: #10b981;
        --cl-error: #ef4444;
        --cl-link: #4c6ef5;
      }
      html.dark {
        --cl-bg: #030617;
        --cl-card: rgba(15, 23, 42, 0.9);
        --cl-border: rgba(100, 116, 139, 0.4);
        --cl-text: #f8fafc;
        --cl-muted: #b8c2d8;
        --cl-shadow: rgba(2, 6, 23, 0.85);
        --cl-input-bg: rgba(15, 23, 42, 0.75);
        --cl-input-border: rgba(148, 163, 184, 0.35);
        --cl-link: #a5b4fc;
      }
      * {
        box-sizing: border-box;
      }
      body {
        margin: 0;
        min-height: 100vh;
        font-family: var(--cl-font-sans);
        background-color: var(--cl-bg);
        color: var(--cl-text);
        position: relative;
      }
      body::before,
      body::after {
        content: "";
        position: fixed;
        width: 60vmin;
        height: 60vmin;
        background: radial-gradient(circle, rgba(125, 108, 255, 0.4), transparent 65%);
        filter: blur(60px);
        z-index: 0;
      }
      body::after {
        right: -10vmin;
        top: -5vmin;
        background: radial-gradient(circle, rgba(236, 72, 153, 0.35), transparent 60%);
      }
      body::before {
        left: -12vmin;
        bottom: -8vmin;
        background: radial-gradient(circle, rgba(59, 130, 246, 0.3), transparent 60%);
      }
      .page {
        position: relative;
        min-height: 100vh;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 32px 16px;
        isolation: isolate;
      }
      .panel {
        width: min(460px, 100%);
        background: var(--cl-card);
        border-radius: 28px;
        padding: 40px 36px;
        border: 1px solid var(--cl-border);
        box-shadow: 0 30px 80px var(--cl-shadow);
        backdrop-filter: blur(18px);
      }
      .brand {
        display: flex;
        flex-direction: column;
        gap: 8px;
        align-items: center;
        text-align: center;
        margin-bottom: 24px;
      }
      .brand img {
        height: 48px;
      }
      .logo-dark {
        display: none;
      }
      html.dark .logo-light {
        display: none;
      }
      html.dark .logo-dark {
        display: block;
      }
      h1 {
        font-size: 1.7rem;
        margin: 0;
        letter-spacing: -0.02em;
      }
      p {
        margin: 0;
      }
      .subtext {
        font-size: 0.95rem;
        color: var(--cl-muted);
        max-width: 32ch;
      }
      form {
        display: flex;
        flex-direction: column;
        gap: 18px;
        margin-top: 24px;
      }
      .form-group {
        display: flex;
        flex-direction: column;
        gap: 6px;
      }
      label {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--cl-text);
      }
      input {
        border-radius: 14px;
        border: 1px solid var(--cl-input-border);
        padding: 12px 16px;
        font-size: 1rem;
        background: var(--cl-input-bg);
        color: var(--cl-text);
        outline: none;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
      }
      input:focus {
        border-color: var(--cl-primary);
        box-shadow: 0 0 0 3px rgba(109, 74, 255, 0.18);
      }
      button {
        border: none;
        border-radius: 999px;
        padding: 15px 18px;
        font-size: 1rem;
        font-weight: 600;
        background: linear-gradient(135deg, #fb7185, #ec4899, #f472b6);
        color: #fff;
        cursor: pointer;
        transition: transform 0.2s ease, box-shadow 0.2s ease, opacity 0.2s ease;
        margin-top: 8px;
      }
      button:hover {
        transform: translateY(-1px);
        box-shadow: 0 18px 30px rgba(109, 74, 255, 0.35);
      }
      button:disabled {
        opacity: 0.7;
        cursor: progress;
        box-shadow: none;
      }
      .status {
        margin-top: 18px;
        min-height: 1.25rem;
        text-align: center;
        font-size: 0.95rem;
        color: var(--cl-muted);
      }
      .status.success {
        color: var(--cl-success);
      }
      .status.error {
        color: var(--cl-error);
      }
      .links {
        margin-top: 20px;
        text-align: center;
        font-size: 0.95rem;
        color: var(--cl-muted);
      }
      .links a {
        color: var(--cl-link);
        font-weight: 600;
        text-decoration: none;
      }
      .links a:hover {
        text-decoration: underline;
      }
      @media (max-width: 520px) {
        .panel {
          padding: 32px 22px;
        }
      }
    </style>
  </head>
  <body>
    <div class="page">
      <main class="panel" role="main">
        <div class="brand">
          <img class="logo-light" src="/logo?theme=light" alt="Chainlit ロゴ（ライト）" width="160" height="48">
          <img class="logo-dark" src="/logo?theme=dark" alt="Chainlit ロゴ（ダーク）" width="160" height="48">
          <h1>Chainlit アカウント登録</h1>
          <p class="subtext">ユーザーごとの記録や履歴を安全に保存するための新しいアカウントをここから追加できます。</p>
        </div>
        <form id="register-form" autocomplete="off">
          <div class="form-group">
            <label for="username">ユーザー名</label>
            <input id="username" name="username" required minlength="3" maxlength="255" autocomplete="username">
          </div>
          <div class="form-group">
            <label for="password">パスワード</label>
            <input id="password" name="password" type="password" required minlength="8" maxlength="255" autocomplete="new-password">
          </div>
          <div class="form-group">
            <label for="password_confirm">パスワード（確認）</label>
            <input id="password_confirm" name="password_confirm" type="password" required minlength="8" maxlength="255" autocomplete="new-password">
          </div>
          <button type="submit" id="register-submit">登録する</button>
        </form>
        <p id="status" class="status" role="status" aria-live="polite"></p>
        <p class="links">
          すでにアカウントをお持ちですか？
          <a href="/login">ログインページ</a> へ
        </p>
      </main>
    </div>
    <script>
      (() => {
        const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
        const setTheme = (isDark) => {
          const wantsDark = Boolean(isDark);
          document.documentElement.classList.toggle("dark", wantsDark);
          document.documentElement.classList.toggle("light", !wantsDark);
        };
        setTheme(mq?.matches);
        if (mq?.addEventListener) {
          mq.addEventListener("change", (event) => setTheme(event.matches));
        } else {
          mq?.addListener?.((event) => setTheme(event.matches));
        }
      })();

      (() => {
        const form = document.getElementById("register-form");
        if (!form) return;
        const statusEl = document.getElementById("status");
        const submitBtn = document.getElementById("register-submit");
        const defaultLabel = submitBtn.textContent;

        const escapeHtml = (value) =>
          String(value ?? "").replace(/[&<>"']/g, (char) => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;",
          })[char]);

        const setStatus = (message, variant = "pending", allowHTML = false) => {
          statusEl.className = `status ${variant}`;
          if (allowHTML) {
            statusEl.innerHTML = message;
          } else {
            statusEl.textContent = message;
          }
        };

        const clearStatus = () => {
          statusEl.className = "status";
          statusEl.textContent = "";
        };

        form.addEventListener("submit", async (event) => {
          event.preventDefault();
          clearStatus();
          if (typeof form.reportValidity === "function" && !form.reportValidity()) {
            return;
          }

          submitBtn.disabled = true;
          submitBtn.setAttribute("aria-busy", "true");
          submitBtn.textContent = "登録処理中...";
          setStatus("登録処理中です...", "pending");

          const payload = Object.fromEntries(new FormData(form).entries());

          try {
            const resp = await fetch("/api/register", {
              method: "POST",
              headers: {"Content-Type": "application/json"},
              body: JSON.stringify(payload),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) {
              throw new Error(data?.detail ?? "登録に失敗しました。");
            }

            const username = escapeHtml(data?.username ?? "");
            setStatus(
              `ユーザー「<strong>${username}</strong>」を作成しました。<br><a href="/login">ログインページ</a>からサインインしてください。`,
              "success",
              true,
            );
            form.reset();
          } catch (err) {
            const message = err instanceof Error ? err.message : "登録に失敗しました。";
            setStatus(message, "error");
          } finally {
            submitBtn.disabled = false;
            submitBtn.removeAttribute("aria-busy");
            submitBtn.textContent = defaultLabel;
          }
        });
      })();
    </script>
  </body>
</html>
"""
)


def _build_register_page_html() -> str:
    css_link = (
        f'<link rel="stylesheet" href="{_CHAINLIT_CSS_HREF}" crossorigin>'
        if _CHAINLIT_CSS_HREF
        else ""
    )
    return _REGISTER_PAGE_TEMPLATE.safe_substitute(css_link=css_link)


_REGISTER_PAGE_HTML = _build_register_page_html()


def _insert_before_catchall(routes: list, new_route: APIRoute) -> None:
    for idx, existing_route in enumerate(routes):
        if getattr(existing_route, "path", None) == "/{full_path:path}":
            routes.insert(idx, new_route)
            return
    routes.append(new_route)


def _mount_routes() -> None:
    if getattr(app.state, "register_routes_added", False):
        return

    api_route = APIRoute(
        path="/api/register",
        endpoint=register_user,
        methods=["POST"],
        name="custom_register_api",
        tags=["auth"],
    )
    page_route = APIRoute(
        path="/register",
        endpoint=register_page,
        methods=["GET"],
        name="custom_register_page",
        include_in_schema=False,
        response_class=HTMLResponse,
    )

    _insert_before_catchall(router.routes, api_route)
    _insert_before_catchall(router.routes, page_route)
    _insert_before_catchall(app.routes, api_route)
    _insert_before_catchall(app.routes, page_route)
    app.state.register_routes_added = True


_mount_routes()
