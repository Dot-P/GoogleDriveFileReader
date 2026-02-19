from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple
from urllib import error, parse, request

_DIRECT_GOOGLE_MIME_TYPES = {
    "application/vnd.google-apps.document",
    "application/vnd.google-apps.spreadsheet",
    "application/vnd.google-apps.presentation",
    "application/vnd.google-apps.drawing",
}

_ALLOWED_NON_GOOGLE_MIME_TYPES = {
    "application/pdf",
    "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.ms-excel",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-powerpoint",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "text/csv",
    "text/tab-separated-values",
    "text/markdown",
    "text/plain",
}



class GoogleDriveReader:
    def __init__(self, folder_id: str | None) -> None:
        self._folder_id = folder_id or ""

    def build_llama_reader(self, access_token: str, refresh_token: str | None = None):
        if not access_token:
            raise ValueError("Google Drive access token is required.")

        try:
            from google.oauth2.credentials import Credentials
            from llama_index.readers.google import GoogleDriveReader as LlamaGoogleDriveReader
        except Exception as exc:  # pragma: no cover - dependency import guard
            raise RuntimeError(
                "LlamaIndex GoogleDriveReader を利用するために "
                "llama-index と google-auth をインストールしてください。"
            ) from exc

        client_id = os.getenv("GOOGLE_PICKER_CLIENT_ID", "")
        client_secret = os.getenv("GOOGLE_PICKER_CLIENT_SECRET", "")
        if not client_id:
            raise RuntimeError("GOOGLE_PICKER_CLIENT_ID が設定されていません。")

        refresh_value = (refresh_token or "").strip() or None
        authorized_user_info = {
            "client_id": client_id,
            "client_secret": client_secret,
            "token": access_token,
            "token_uri": "https://oauth2.googleapis.com/token",
        }
        if refresh_value:
            authorized_user_info["refresh_token"] = refresh_value

        credentials = Credentials(
            token=access_token,
            refresh_token=refresh_value,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=client_id or None,
            client_secret=client_secret or None,
        )
        return _build_llama_reader(
            LlamaGoogleDriveReader,
            credentials,
            authorized_user_info,
        )

    def list_file_items(
        self,
        access_token: str,
        *,
        file_ids: List[str] | None = None,
        name_map: Dict[str, str] | None = None,
    ) -> tuple[List[Dict[str, object]], Dict[str, str], List["_SkippedFile"]]:
        if file_ids:
            requested_ids = [file_id for file_id in file_ids if file_id]
            if not requested_ids:
                return [], dict(name_map or {}), []
            entries = _build_entries_from_file_ids(
                access_token, requested_ids, dict(name_map or {})
            )
        else:
            entries = _fetch_folder_file_entries(access_token, self._folder_id)

        effective_name_map = dict(name_map or {})
        items: List[Dict[str, object]] = []
        skipped: List[_SkippedFile] = []
        seen: set[str] = set()
        for entry in entries:
            file_id = str(entry.get("id") or "").strip()
            if not file_id or file_id in seen:
                continue
            mime_type = str(entry.get("mimeType") or "").strip()
            name = str(entry.get("name") or "").strip()
            if mime_type == "application/vnd.google-apps.folder":
                continue
            if mime_type == "application/vnd.google-apps.shortcut":
                shortcut = entry.get("shortcutDetails") or {}
                if isinstance(shortcut, dict):
                    target_id = str(shortcut.get("targetId") or "").strip()
                    target_mime = str(shortcut.get("targetMimeType") or "").strip()
                else:
                    target_id = ""
                    target_mime = ""
                if not target_id:
                    continue
                file_id = target_id
                mime_type = target_mime
            if not _is_allowed_mime_type(mime_type):
                skipped.append(
                    _SkippedFile(
                        file_id=file_id,
                        name=name,
                        size=_parse_size(entry.get("size")),
                        reason=_skip_reason_for_mime_type(mime_type),
                    )
                )
                continue
            if name:
                effective_name_map.setdefault(file_id, name)
            items.append(
                {
                    "id": file_id,
                    "name": name,
                    "mimeType": mime_type,
                    "is_google": mime_type in _DIRECT_GOOGLE_MIME_TYPES,
                    "modifiedTime": entry.get("modifiedTime"),
                }
            )
            seen.add(file_id)

        return items, effective_name_map, skipped

    def load_document_for_item(
        self,
        access_token: str,
        item: Dict[str, object],
        *,
        name_map: Dict[str, str] | None = None,
        llama_reader: object | None = None,
        refresh_token: str | None = None,
    ) -> Dict[str, str] | None:
        file_id = str(item.get("id") or "").strip()
        if not file_id:
            return None
        mime_type = str(item.get("mimeType") or "").strip()
        name = str(item.get("name") or "").strip()
        effective_name_map = name_map or {}
        if file_id:
            mapped_name = effective_name_map.get(file_id, "")
            if mapped_name and (not name or _looks_like_generated_name(name, file_id)):
                name = mapped_name
        if (not name or _looks_like_generated_name(name, file_id)) and file_id:
            name = _fetch_file_name(access_token, file_id)

        if mime_type in _DIRECT_GOOGLE_MIME_TYPES:
            content = _load_google_app_content(access_token, file_id, mime_type)
            return {
                "id": file_id,
                "name": name,
                "content": content,
            }

        if llama_reader is None:
            llama_reader = self.build_llama_reader(access_token, refresh_token=refresh_token)

        docs, skipped_ids = _load_drive_documents(llama_reader, self._folder_id, [file_id])
        if file_id in skipped_ids and not docs:
            return {
                "id": file_id,
                "name": name,
                "content": "",
            }

        contents: List[str] = []
        resolved_name = name
        for doc in docs:
            metadata = _extract_metadata(doc)
            candidate_name = (
                metadata.get("file_name")
                or metadata.get("title")
                or metadata.get("name")
                or ""
            )
            if candidate_name:
                resolved_name = str(candidate_name)
            contents.append(_extract_document_text(doc))

        return {
            "id": file_id,
            "name": str(resolved_name or name),
            "content": "\n".join([part for part in contents if part]),
        }

    def load_documents(
        self,
        access_token: str,
        *,
        file_ids: List[str] | None = None,
        name_map: Dict[str, str] | None = None,
        refresh_token: str | None = None,
    ) -> List[Dict[str, str]]:
        if not access_token:
            raise ValueError("Google Drive access token is required.")
        reader = self.build_llama_reader(access_token, refresh_token=refresh_token)

        effective_name_map = dict(name_map or {})
        skipped_by_size: list[_SkippedFile] = []
        if file_ids:
            requested_ids = [file_id for file_id in file_ids if file_id]
            if not requested_ids:
                return []
            entries = _build_entries_from_file_ids(access_token, requested_ids, effective_name_map)
        else:
            entries = _fetch_folder_file_entries(access_token, self._folder_id)
            if not entries:
                return []

        (
            google_entries,
            non_google_ids,
            discovered_name_map,
            skipped_by_size,
        ) = _partition_entries(entries)
        effective_name_map.update(discovered_name_map)

        documents: List[Dict[str, str]] = []

        for entry in google_entries:
            file_id = str(entry.get("id") or "").strip()
            if not file_id:
                continue
            name = str(entry.get("name") or "").strip()
            mime_type = str(entry.get("mimeType") or "").strip()
            if file_id:
                mapped_name = effective_name_map.get(file_id, "")
                if mapped_name and (not name or _looks_like_generated_name(name, file_id)):
                    name = mapped_name
            if (not name or _looks_like_generated_name(name, file_id)) and file_id:
                name = _fetch_file_name(access_token, file_id)
            content = _load_google_app_content(access_token, file_id, mime_type)
            documents.append(
                {
                    "id": file_id,
                    "name": name,
                    "content": content,
                }
            )

        docs: List[object] = []
        skipped_ids: List[str] = []
        if non_google_ids:
            docs, skipped_ids = _load_drive_documents(reader, self._folder_id, non_google_ids)

        for doc in docs:
            metadata = _extract_metadata(doc)
            name = (
                metadata.get("file_name")
                or metadata.get("title")
                or metadata.get("name")
                or ""
            )
            file_id = (
                metadata.get("file_id")
                or metadata.get("id")
                or metadata.get("document_id")
                or getattr(doc, "doc_id", "")
                or getattr(doc, "id_", "")
                or ""
            )
            if file_id:
                mapped_name = effective_name_map.get(str(file_id), "")
                if mapped_name and (not name or _looks_like_generated_name(str(name), str(file_id))):
                    name = mapped_name
            if (not name or _looks_like_generated_name(str(name), str(file_id))) and file_id:
                name = _fetch_file_name(access_token, str(file_id))
            content = _extract_document_text(doc)
            documents.append(
                {
                    "id": str(file_id),
                    "name": str(name),
                    "content": content,
                }
            )

        documents.extend(
            _build_skipped_only_documents(skipped_by_size, effective_name_map, access_token)
        )

        for skipped_id in skipped_ids:
            skip_name = _format_skipped_file_name(
                str(skipped_id),
                effective_name_map,
                access_token,
            )
            documents.append(
                {
                    "id": str(skipped_id),
                    "name": skip_name,
                    "content": "",
                }
            )

        return documents


@dataclass(frozen=True)
class _SkippedFile:
    file_id: str
    name: str
    size: int | None
    reason: str | None = None


def _extract_document_text(doc: object) -> str:
    if hasattr(doc, "get_content"):
        return doc.get_content()
    if hasattr(doc, "text"):
        return doc.text or ""
    return str(doc)


def _extract_metadata(doc: object) -> Dict[str, object]:
    metadata = getattr(doc, "metadata", None) or getattr(doc, "extra_info", None) or {}
    if isinstance(metadata, dict):
        return metadata
    return {}


def _looks_like_generated_name(name: str, file_id: str) -> bool:
    candidate = (name or "").strip()
    if not candidate or not file_id:
        return False
    if candidate == file_id:
        return True
    if candidate.startswith(file_id + "."):
        return True
    return False


def _build_llama_reader(reader_cls, credentials, authorized_user_info):
    def metadata_fn(file_obj):
        if isinstance(file_obj, dict):
            return {
                "file_id": file_obj.get("id", ""),
                "file_name": file_obj.get("name", ""),
                "mime_type": file_obj.get("mimeType", ""),
            }
        return {
            "file_id": getattr(file_obj, "id", ""),
            "file_name": getattr(file_obj, "name", ""),
            "mime_type": getattr(file_obj, "mimeType", ""),
        }

    file_extractor = _build_file_extractor()

    def _init_reader(kwargs):
        try:
            return reader_cls(**kwargs)
        except TypeError:
            if "file_extractor" in kwargs:
                trimmed = dict(kwargs)
                trimmed.pop("file_extractor", None)
                return reader_cls(**trimmed)
            raise

    try:
        reader = _init_reader(
            {
                "authorized_user_info": authorized_user_info,
                "credentials": credentials,
                "metadata_fn": metadata_fn,
                "cache_discovery": False,
                "raise_errors": False,
                "file_extractor": file_extractor,
            }
        )
    except TypeError:
        try:
            reader = _init_reader(
                {
                    "authorized_user_info": authorized_user_info,
                    "credentials": credentials,
                    "include_metadata": True,
                    "cache_discovery": False,
                    "file_extractor": file_extractor,
                }
            )
        except TypeError:
            try:
                reader = _init_reader(
                    {
                        "authorized_user_info": authorized_user_info,
                        "credentials": credentials,
                        "cache_discovery": False,
                        "file_extractor": file_extractor,
                    }
                )
            except TypeError:
                reader = _init_reader(
                    {
                        "authorized_user_info": authorized_user_info,
                        "credentials": credentials,
                        "file_extractor": file_extractor,
                    }
                )
    if hasattr(reader, "raise_errors"):
        reader.raise_errors = False
    _ensure_google_export_mimetypes(reader)
    return reader


def _build_file_extractor() -> Dict[str, object] | None:
    try:
        from app.services.doc_reader import AntiwordDocReader, DocxReader
    except Exception:
        return None
    return {
        ".doc": AntiwordDocReader(),
        ".docx": DocxReader(),
    }


def _load_drive_documents(reader, folder_id: str, file_ids: List[str] | None = None):
    if file_ids:
        try:
            return reader.load_data(file_ids=file_ids, include_metadata=True), []
        except TypeError:
            try:
                return reader.load_data(file_ids=file_ids), []
            except Exception as exc:
                return _load_drive_documents_safely(reader, file_ids, exc)
        except Exception as exc:
            return _load_drive_documents_safely(reader, file_ids, exc)
    try:
        return reader.load_data(folder_id=folder_id, include_metadata=True), []
    except TypeError:
        try:
            return reader.load_data(folder_id=folder_id), []
        except Exception as exc:
            if _is_no_files_found_error(exc):
                return [], []
            raise
    except Exception as exc:
        if _is_no_files_found_error(exc):
            return [], []
        raise


def _load_drive_documents_safely(
    reader,
    file_ids: List[str],
    root_error: Exception | None = None,
) -> tuple[List[object], List[str]]:
    docs: List[object] = []
    skipped: List[str] = []
    for file_id in file_ids:
        try:
            docs.extend(reader.load_data(file_ids=[file_id], include_metadata=True))
            continue
        except TypeError:
            pass
        except Exception as exc:
            if _is_export_size_limit_error(exc):
                skipped.append(file_id)
            continue
        try:
            docs.extend(reader.load_data(file_ids=[file_id]))
        except Exception as exc:
            if _is_export_size_limit_error(exc):
                skipped.append(file_id)
            continue
    return docs, skipped


def _ensure_google_export_mimetypes(reader: object) -> None:
    mimetypes = getattr(reader, "_mimetypes", None)
    if not isinstance(mimetypes, dict):
        return
    if "application/vnd.google-apps.drawing" not in mimetypes:
        mimetypes["application/vnd.google-apps.drawing"] = {
            "mimetype": "image/png",
            "extension": ".png",
        }


def _fetch_folder_file_entries(
    access_token: str,
    folder_id: str,
) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    visited_folders: set[str] = set()
    seen_files: set[str] = set()

    def walk(parent_id: str) -> None:
        if parent_id in visited_folders:
            return
        visited_folders.add(parent_id)
        page_token = None
        while True:
            params = {
                "q": f"'{parent_id}' in parents and trashed=false",
                "fields": "nextPageToken,files(id,name,mimeType,shortcutDetails,size,modifiedTime)",
                "pageSize": "200",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            url = "https://www.googleapis.com/drive/v3/files?" + parse.urlencode(params)
            payload = _request_json(url, access_token)
            for item in payload.get("files", []):
                mime_type = str(item.get("mimeType") or "").strip()
                item_id = str(item.get("id") or "").strip()
                if mime_type == "application/vnd.google-apps.folder":
                    if item_id:
                        walk(item_id)
                    continue
                if mime_type == "application/vnd.google-apps.shortcut":
                    shortcut = item.get("shortcutDetails") or {}
                    if isinstance(shortcut, dict):
                        target_id = str(shortcut.get("targetId") or "").strip()
                        target_mime = str(shortcut.get("targetMimeType") or "").strip()
                    else:
                        target_id = ""
                        target_mime = ""
                    if not target_id:
                        continue
                    if target_mime == "application/vnd.google-apps.folder":
                        walk(target_id)
                        continue
                    target_meta = _safe_fetch_file_metadata(access_token, target_id)
                    if not target_meta:
                        continue
                    target_mime = str(target_meta.get("mimeType") or target_mime or "").strip()
                    target_name = str(target_meta.get("name") or item.get("name") or "").strip()
                    target_size = target_meta.get("size")
                    if target_id in seen_files:
                        continue
                    seen_files.add(target_id)
                    entries.append(
                        {
                            "id": target_id,
                            "name": target_name,
                            "mimeType": target_mime,
                            "size": target_size,
                            "modifiedTime": target_meta.get("modifiedTime"),
                        }
                    )
                    continue
                if not item_id or item_id in seen_files:
                    continue
                seen_files.add(item_id)
                entries.append(item)
            page_token = payload.get("nextPageToken")
            if not page_token:
                break

    walk(folder_id)
    return entries


def _select_downloadable_files(
    entries: Iterable[Dict[str, object]],
) -> Tuple[List[str], Dict[str, str], List[_SkippedFile]]:
    file_ids: List[str] = []
    name_map: Dict[str, str] = {}
    seen: set[str] = set()
    skipped: List[_SkippedFile] = []

    for entry in entries:
        file_id = str(entry.get("id") or "").strip()
        name = str(entry.get("name") or "").strip()
        mime_type = str(entry.get("mimeType") or "").strip()
        if not file_id:
            continue
        if mime_type == "application/vnd.google-apps.folder":
            continue
        file_size = _parse_size(entry.get("size"))
        if mime_type == "application/vnd.google-apps.shortcut":
            shortcut = entry.get("shortcutDetails") or {}
            if isinstance(shortcut, dict):
                target_id = str(shortcut.get("targetId") or "").strip()
                target_mime = str(shortcut.get("targetMimeType") or "").strip()
            else:
                target_id = ""
                target_mime = ""
            if not target_id:
                continue
            if not _is_allowed_mime_type(target_mime):
                skipped.append(
                    _SkippedFile(
                        file_id=target_id,
                        name=name,
                        size=file_size,
                        reason=_skip_reason_for_mime_type(target_mime),
                    )
                )
                continue
            if _should_skip_by_size(file_size):
                skipped.append(
                    _SkippedFile(
                        file_id=target_id,
                        name=name,
                        size=file_size,
                        reason=_skip_reason_for_size(file_size),
                    )
                )
                continue
            if target_id not in seen:
                seen.add(target_id)
                file_ids.append(target_id)
            if name and target_id not in name_map:
                name_map[target_id] = name
            continue
        if not _is_allowed_mime_type(mime_type):
            skipped.append(
                _SkippedFile(
                    file_id=file_id,
                    name=name,
                    size=file_size,
                    reason=_skip_reason_for_mime_type(mime_type),
                )
            )
            continue
        if _should_skip_by_size(file_size):
            skipped.append(
                _SkippedFile(
                    file_id=file_id,
                    name=name,
                    size=file_size,
                    reason=_skip_reason_for_size(file_size),
                )
            )
            continue
        if file_id not in seen:
            seen.add(file_id)
            file_ids.append(file_id)
        if name and file_id not in name_map:
            name_map[file_id] = name

    return file_ids, name_map, skipped


def _partition_entries(
    entries: Iterable[Dict[str, object]],
) -> Tuple[List[Dict[str, object]], List[str], Dict[str, str], List[_SkippedFile]]:
    google_entries: List[Dict[str, object]] = []
    non_google_ids: List[str] = []
    name_map: Dict[str, str] = {}
    skipped: List[_SkippedFile] = []
    seen: set[str] = set()

    for entry in entries:
        file_id = str(entry.get("id") or "").strip()
        if not file_id or file_id in seen:
            continue
        mime_type = str(entry.get("mimeType") or "").strip()
        name = str(entry.get("name") or "").strip()
        if mime_type == "application/vnd.google-apps.folder":
            continue
        if not _is_allowed_mime_type(mime_type):
            skipped.append(
                _SkippedFile(
                    file_id=file_id,
                    name=name,
                    size=_parse_size(entry.get("size")),
                    reason=_skip_reason_for_mime_type(mime_type),
                )
            )
            continue
        seen.add(file_id)
        if name:
            name_map[file_id] = name
        if _is_google_mime_type(mime_type) and mime_type in _DIRECT_GOOGLE_MIME_TYPES:
            google_entries.append(entry)
        else:
            non_google_ids.append(file_id)

    return google_entries, non_google_ids, name_map, skipped


def _build_entries_from_file_ids(
    access_token: str,
    file_ids: List[str],
    name_map: Dict[str, str],
) -> List[Dict[str, object]]:
    entries: List[Dict[str, object]] = []
    for file_id in file_ids:
        metadata = _safe_fetch_file_metadata(access_token, file_id) or {}
        name = str(metadata.get("name") or name_map.get(file_id, "")).strip()
        mime_type = str(metadata.get("mimeType") or "").strip()
        size = metadata.get("size")
        if name:
            name_map.setdefault(file_id, name)
        entries.append(
            {
                "id": file_id,
                "name": name,
                "mimeType": mime_type,
                "size": size,
                "modifiedTime": metadata.get("modifiedTime"),
            }
        )
    return entries


def _load_google_app_content(access_token: str, file_id: str, mime_type: str) -> str:
    try:
        if mime_type == "application/vnd.google-apps.document":
            return _fetch_docs_text(access_token, file_id)
        if mime_type == "application/vnd.google-apps.spreadsheet":
            return _fetch_sheets_text(access_token, file_id)
        if mime_type == "application/vnd.google-apps.presentation":
            return _fetch_slides_text(access_token, file_id)
    except Exception:
        return ""
    return ""


def _fetch_docs_text(access_token: str, document_id: str) -> str:
    url = f"https://docs.googleapis.com/v1/documents/{document_id}"
    payload = _safe_request_json(url, access_token) or {}
    content = payload.get("body", {}).get("content", [])
    parts: List[str] = []
    for element in content:
        _collect_docs_text(element, parts)
    return "".join(parts).strip()


def _collect_docs_text(element: object, parts: List[str]) -> None:
    if not isinstance(element, dict):
        return
    paragraph = element.get("paragraph")
    if isinstance(paragraph, dict):
        for item in paragraph.get("elements", []) or []:
            if not isinstance(item, dict):
                continue
            text_run = item.get("textRun")
            if isinstance(text_run, dict):
                text = text_run.get("content")
                if isinstance(text, str):
                    parts.append(text)
    table = element.get("table")
    if isinstance(table, dict):
        for row in table.get("tableRows", []) or []:
            if not isinstance(row, dict):
                continue
            for cell in row.get("tableCells", []) or []:
                if not isinstance(cell, dict):
                    continue
                for cell_content in cell.get("content", []) or []:
                    _collect_docs_text(cell_content, parts)
    toc = element.get("tableOfContents")
    if isinstance(toc, dict):
        for toc_content in toc.get("content", []) or []:
            _collect_docs_text(toc_content, parts)


def _fetch_sheets_text(access_token: str, spreadsheet_id: str) -> str:
    meta_url = (
        f"https://sheets.googleapis.com/v4/spreadsheets/{spreadsheet_id}"
        "?fields=sheets(properties(title))"
    )
    meta = _safe_request_json(meta_url, access_token) or {}
    sheets = meta.get("sheets", []) or []
    parts: List[str] = []
    for sheet in sheets:
        if not isinstance(sheet, dict):
            continue
        title = (
            sheet.get("properties", {}).get("title", "")
            if isinstance(sheet.get("properties"), dict)
            else ""
        )
        if not title:
            continue
        range_encoded = parse.quote(title, safe="")
        values_url = (
            f"https://sheets.googleapis.com/v4/spreadsheets/{spreadsheet_id}/values/"
            f"{range_encoded}?majorDimension=ROWS&valueRenderOption=FORMATTED_VALUE"
        )
        values_payload = _safe_request_json(values_url, access_token) or {}
        values = values_payload.get("values", []) or []
        if not values:
            continue
        parts.append(f"[{title}]")
        for row in values:
            if not isinstance(row, list):
                continue
            parts.append("\t".join(str(cell) for cell in row))
        parts.append("")
    return "\n".join(parts).strip()


def _fetch_slides_text(access_token: str, presentation_id: str) -> str:
    url = f"https://slides.googleapis.com/v1/presentations/{presentation_id}"
    payload = _safe_request_json(url, access_token) or {}
    slides = payload.get("slides", []) or []
    parts: List[str] = []
    for idx, slide in enumerate(slides, 1):
        if not isinstance(slide, dict):
            continue
        parts.append(f"[Slide {idx}]")
        for element in slide.get("pageElements", []) or []:
            _collect_slides_text(element, parts)
        parts.append("")
    return "\n".join(parts).strip()


def _collect_slides_text(element: object, parts: List[str]) -> None:
    if not isinstance(element, dict):
        return
    shape = element.get("shape")
    if isinstance(shape, dict):
        text = shape.get("text")
        if isinstance(text, dict):
            for text_el in text.get("textElements", []) or []:
                if not isinstance(text_el, dict):
                    continue
                text_run = text_el.get("textRun")
                if isinstance(text_run, dict):
                    content = text_run.get("content")
                    if isinstance(content, str):
                        parts.append(content)

def _is_google_mime_type(mime_type: str) -> bool:
    return (mime_type or "").startswith("application/vnd.google-apps.")


def _is_allowed_mime_type(mime_type: str) -> bool:
    if not mime_type:
        return False
    if _is_google_mime_type(mime_type):
        return True
    return mime_type in _ALLOWED_NON_GOOGLE_MIME_TYPES




def _skip_reason_for_mime_type(mime_type: str) -> str:
    if not mime_type:
        return "形式が不明"
    return "許可されていない形式"


def _skip_reason_for_size(size: int | None) -> str:
    size_label = _format_bytes(size)
    if size_label:
        return f"容量が大きいためスキップ: {size_label}"
    return "容量が大きいためスキップ"


def _fetch_file_name(access_token: str, file_id: str) -> str:
    params = {"fields": "id,name", "supportsAllDrives": "true"}
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?" + parse.urlencode(params)
    payload = _safe_request_json(url, access_token) or {}
    return payload.get("name", "")


def _format_skipped_file_name(
    file_id: str,
    name_map: Dict[str, str],
    access_token: str,
    *,
    size: int | None = None,
    reason: str | None = None,
) -> str:
    name = (name_map or {}).get(file_id, "")
    if not name and access_token:
        name = _fetch_file_name(access_token, file_id)
    base = name or file_id or "不明なファイル"
    if reason:
        return f"{base}（{reason}）"
    size_label = _format_bytes(size)
    if size_label:
        return f"{base}（容量が大きいためスキップ: {size_label}）"
    return f"{base}（容量が大きいためスキップ）"


def _build_skipped_only_documents(
    skipped: List[_SkippedFile],
    name_map: Dict[str, str],
    access_token: str,
) -> List[Dict[str, str]]:
    documents: List[Dict[str, str]] = []
    for item in skipped:
        file_id = (item.file_id or "").strip()
        if not file_id:
            continue
        name_override = (item.name or "").strip()
        merged_map = dict(name_map)
        if name_override:
            merged_map[file_id] = name_override
        skip_name = _format_skipped_file_name(
            file_id,
            merged_map,
            access_token,
            size=item.size,
            reason=item.reason,
        )
        documents.append(
            {
                "id": file_id,
                "name": skip_name,
                "content": "",
            }
        )
    return documents


def _parse_size(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _format_bytes(size: int | None) -> str:
    if size is None or size <= 0:
        return ""
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)}{unit}"
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{int(size)}B"


def _should_skip_by_size(size: int | None) -> bool:
    if size is None:
        return False
    limit = _google_drive_max_file_bytes()
    if limit is None or limit <= 0:
        return False
    return size > limit


def _google_drive_max_file_bytes() -> int | None:
    return 10 * 1024 * 1024


def _is_export_size_limit_error(exc: Exception) -> bool:
    message = str(exc)
    if "exportSizeLimitExceeded" in message:
        return True
    lowered = message.lower()
    if "file is too large to be exported" in lowered:
        return True
    try:
        from googleapiclient.errors import HttpError
    except Exception:
        return False
    if isinstance(exc, HttpError):
        content = ""
        try:
            payload = exc.content
            if isinstance(payload, (bytes, bytearray)):
                content = payload.decode("utf-8", errors="ignore")
            else:
                content = str(payload or "")
        except Exception:
            content = ""
        if "exportSizeLimitExceeded" in content:
            return True
        if "file is too large to be exported" in content.lower():
            return True
    return False


def _is_no_files_found_error(exc: Exception) -> bool:
    message = str(exc)
    if "No files found in" in message:
        return True
    return False


def _request_json(url: str, access_token: str) -> Dict[str, object]:
    req = request.Request(url)
    req.add_header("Authorization", f"Bearer {access_token}")
    with request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _safe_request_json(url: str, access_token: str) -> Dict[str, object] | None:
    try:
        return _request_json(url, access_token)
    except (error.HTTPError, error.URLError, ValueError):
        return None


def _safe_fetch_file_metadata(access_token: str, file_id: str) -> Dict[str, object] | None:
    params = {"fields": "id,name,mimeType,size,modifiedTime", "supportsAllDrives": "true"}
    url = f"https://www.googleapis.com/drive/v3/files/{file_id}?" + parse.urlencode(params)
    return _safe_request_json(url, access_token)


__all__ = ["GoogleDriveReader"]
