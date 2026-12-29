"""Google Drive connector (OAuth2 or Service Account) with local folder support."""

from __future__ import annotations

import datetime as dt
import io
import os
import re
from pathlib import Path
from typing import Any

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"
GDOC_MIME = "application/vnd.google-apps.document"

SUPPORTED_MIMES = {
    "application/pdf",
    GDOC_MIME,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
}

EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "document"


def _build_drive_service():
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    sa_file = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
    if sa_file and Path(sa_file).exists():
        creds = service_account.Credentials.from_service_account_file(sa_file, scopes=SCOPES)
        return build("drive", "v3", credentials=creds, cache_discovery=False)

    creds_file = os.getenv("GOOGLE_OAUTH_CREDENTIALS_FILE", "credentials.json")
    token_file = Path(os.getenv("GOOGLE_TOKEN_FILE", "token.json"))

    creds = None
    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not Path(creds_file).exists():
                raise RuntimeError(
                    "Google Drive credentials not configured. Set GOOGLE_SERVICE_ACCOUNT_FILE "
                    "or place OAuth credentials at GOOGLE_OAUTH_CREDENTIALS_FILE (credentials.json)."
                )
            flow = InstalledAppFlow.from_client_secrets_file(creds_file, SCOPES)
            creds = flow.run_local_server(port=0)
        token_file.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _list_folder_recursive(service: Any, folder_id: str | None) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    queue = [folder_id] if folder_id else [None]

    while queue:
        current = queue.pop(0)
        q_parts = ["trashed = false"]
        if current:
            q_parts.append(f"'{current}' in parents")
        query = " and ".join(q_parts)

        page_token = None
        while True:
            resp = (
                service.files()
                .list(
                    q=query,
                    fields="nextPageToken, files(id, name, mimeType, modifiedTime)",
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                mime = item.get("mimeType", "")
                if mime == FOLDER_MIME and current is not None:
                    queue.append(item["id"])
                elif mime in SUPPORTED_MIMES:
                    files.append(item)
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    return files


def fetch_drive_documents(
    folder_id: str | None = None,
    raw_dir: Path = Path("data/raw"),
) -> list[dict[str, Any]]:
    """Fetch supported files from Google Drive and save them locally."""
    from googleapiclient.http import MediaIoBaseDownload

    service = _build_drive_service()
    raw_dir.mkdir(parents=True, exist_ok=True)

    target_folder = folder_id or os.getenv("GOOGLE_DRIVE_FOLDER_ID") or None
    items = _list_folder_recursive(service, target_folder)

    documents: list[dict[str, Any]] = []
    for item in items:
        doc_id = item["id"]
        name = item["name"]
        mime = item["mimeType"]
        modified_time = item.get("modifiedTime", "")

        if mime == GDOC_MIME:
            request = service.files().export_media(fileId=doc_id, mimeType="text/plain")
            local_name = f"{doc_id}_{_safe_filename(name)}.txt"
            effective_mime = "text/plain"
        else:
            request = service.files().get_media(fileId=doc_id)
            local_name = f"{doc_id}_{_safe_filename(name)}"
            effective_mime = mime

        local_path = raw_dir / local_name
        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        local_path.write_bytes(buf.getvalue())

        documents.append(
            {
                "doc_id": doc_id,
                "file_name": name,
                "mime_type": effective_mime,
                "modified_time": modified_time,
                "local_path": str(local_path),
                "source": "gdrive",
            }
        )

    return documents


def fetch_local_documents(local_dir: Path) -> list[dict[str, Any]]:
    """Scan a local directory (e.g. nimbus_sample_data/drive_upload) with the same metadata contract."""
    root = Path(local_dir)
    if not root.exists():
        raise FileNotFoundError(f"Local directory not found: {root}")

    documents: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        mime = EXT_TO_MIME.get(path.suffix.lower())
        if not mime:
            continue
        rel = path.relative_to(root).as_posix()
        stat = path.stat()
        mtime = dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.timezone.utc).isoformat()
        documents.append(
            {
                "doc_id": rel,
                "file_name": path.name,
                "mime_type": mime,
                "modified_time": f"{mtime}:{stat.st_size}",
                "local_path": str(path),
                "source": "gdrive",
            }
        )

    return documents
