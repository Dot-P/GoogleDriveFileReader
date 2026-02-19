from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow


SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/documents.readonly",
    "https://www.googleapis.com/auth/spreadsheets.readonly",
    "https://www.googleapis.com/auth/presentations.readonly",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_client_id_secret(credentials_path: Path) -> tuple[str | None, str | None]:
    try:
        payload = json.loads(credentials_path.read_text(encoding="utf-8"))
    except Exception:
        return None, None

    # credentials.json may use either "installed" or "web"
    section = payload.get("installed") or payload.get("web") or {}
    if not isinstance(section, dict):
        return None, None
    client_id = str(section.get("client_id") or "").strip() or None
    client_secret = str(section.get("client_secret") or "").strip() or None
    return client_id, client_secret


def _load_redirect_uri(credentials_path: Path, oauth_port: int) -> str | None:
    try:
        payload = json.loads(credentials_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    section = payload.get("installed") or payload.get("web") or {}
    if not isinstance(section, dict):
        return None

    raw_redirect_uris = section.get("redirect_uris") or []
    if not isinstance(raw_redirect_uris, list):
        return None

    redirect_uris = [str(uri).strip() for uri in raw_redirect_uris if str(uri).strip()]
    if not redirect_uris:
        return None

    target = f":{oauth_port}/"
    for uri in redirect_uris:
        if target in uri:
            return uri
    return redirect_uris[0]


def _get_credentials(
    credentials_path: Path,
    token_path: Path,
    oauth_port: int = 8000,
) -> Credentials:
    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
    redirect_uri = _load_redirect_uri(credentials_path, oauth_port)
    if redirect_uri:
        flow.redirect_uri = redirect_uri

    auth_url, _ = flow.authorization_url(
        access_type="offline",
        prompt="consent",
    )
    print("Open this URL and authorize access:")
    print(auth_url)
    print(
        "If the browser shows ERR_CONNECTION_REFUSED on localhost, that is OK. "
        "Copy the full URL from the address bar (or just the `code`) and paste it below."
    )
    code = _extract_auth_code(input("Enter the authorization code or redirect URL: ").strip())
    flow.fetch_token(code=code)
    creds = flow.credentials
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def _extract_auth_code(raw: str) -> str:
    text = raw.strip()
    if not text:
        raise ValueError("authorization code is empty")
    if "://" not in text:
        return text
    parsed = urlparse(text)
    values = parse_qs(parsed.query).get("code") or []
    if values and values[0].strip():
        return values[0].strip()
    return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read one Google Drive file by file ID and print extracted text."
    )
    parser.add_argument("file_id", help="Google Drive file ID")
    parser.add_argument(
        "--credentials",
        default="credentials.json",
        help="OAuth client credentials JSON path (default: credentials.json)",
    )
    parser.add_argument(
        "--token",
        default="token.json",
        help="OAuth token cache JSON path (default: token.json)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="Max content characters to print (default: 0 = unlimited)",
    )
    parser.add_argument(
        "--oauth-port",
        type=int,
        default=8000,
        help="Local OAuth callback port (default: 8000)",
    )
    args = parser.parse_args()

    project_root = _project_root()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from app.services.google_drive_reader import GoogleDriveReader

    credentials_path = Path(args.credentials).expanduser().resolve()
    token_path = Path(args.token).expanduser().resolve()

    if not credentials_path.exists():
        print(f"credentials file not found: {credentials_path}", file=sys.stderr)
        return 1

    creds = _get_credentials(credentials_path, token_path, oauth_port=args.oauth_port)
    if not creds.token:
        print("failed to obtain access token.", file=sys.stderr)
        return 1

    client_id, client_secret = _load_client_id_secret(credentials_path)
    if client_id:
        os.environ["GOOGLE_PICKER_CLIENT_ID"] = client_id
    if client_secret:
        os.environ["GOOGLE_PICKER_CLIENT_SECRET"] = client_secret

    reader = GoogleDriveReader(None)
    items, name_map, skipped = reader.list_file_items(
        creds.token,
        file_ids=[args.file_id],
    )

    if not items:
        if skipped:
            reason = skipped[0].reason or "not readable"
            print(f"file is not readable: {reason}", file=sys.stderr)
        else:
            print("file not found or no access permission.", file=sys.stderr)
        return 2

    document = reader.load_document_for_item(
        creds.token,
        items[0],
        name_map=name_map,
        refresh_token=creds.refresh_token,
    )
    if not document:
        print("failed to load document.", file=sys.stderr)
        return 3

    file_name = str(document.get("name") or "").strip() or args.file_id
    content = str(document.get("content") or "")
    if args.max_chars and args.max_chars > 0:
        content = content[: args.max_chars]

    print(f"# {file_name}")
    print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
