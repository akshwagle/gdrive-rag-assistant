"""Google Drive connector (Drive API v3, read-only scope).

Auth, in order of preference:
  * service account: set GOOGLE_SERVICE_ACCOUNT_FILE and share the Drive folder with the account's email
  * OAuth (personal Drive): put a "Desktop app" OAuth client at GOOGLE_OAUTH_CLIENT_FILE and run
        python -m app.connectors.gdrive auth
    once; the token is saved to GOOGLE_TOKEN_FILE and refreshed automatically.
"""
import io
import sys
from pathlib import Path

from app.config import Settings, get_settings
from app.connectors.base import DOCX, FOLDER, GDOC, DriveFile

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FILE_FIELDS = "id,name,mimeType,md5Checksum,version,modifiedTime,webViewLink"


def authorize(s: Settings) -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    flow = InstalledAppFlow.from_client_secrets_file(s.google_oauth_client_file, SCOPES)
    creds = flow.run_local_server(port=0)
    token = Path(s.google_token_file)
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text(creds.to_json())
    print(f"Saved token to {token}")


def _credentials(s: Settings):
    if s.google_service_account_file:
        from google.oauth2 import service_account

        return service_account.Credentials.from_service_account_file(s.google_service_account_file, scopes=SCOPES)

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    token = Path(s.google_token_file)
    if not token.exists():
        raise RuntimeError("No Google credentials. Set GOOGLE_SERVICE_ACCOUNT_FILE or run: python -m app.connectors.gdrive auth")
    creds = Credentials.from_authorized_user_file(str(token), SCOPES)
    if not creds.valid and creds.refresh_token:
        creds.refresh(Request())
        token.write_text(creds.to_json())
    return creds


class GDriveConnector:
    def __init__(self, s: Settings):
        from googleapiclient.discovery import build

        self.s = s
        self.svc = build("drive", "v3", credentials=_credentials(s), cache_discovery=False)

    def _list(self, q: str, fields: str) -> list[dict]:
        out, token = [], None
        while True:
            resp = (
                self.svc.files()
                .list(q=q, fields=f"nextPageToken, files({fields})", pageSize=1000, pageToken=token,
                      supportsAllDrives=True, includeItemsFromAllDrives=True)
                .execute()
            )
            out += resp.get("files", [])
            token = resp.get("nextPageToken")
            if not token:
                return out

    def root_id(self) -> str:
        if self.s.gdrive_folder_id:
            return self.s.gdrive_folder_id
        name = self.s.gdrive_folder_name.replace("\\", "\\\\").replace("'", "\\'")
        hits = self._list(f"name = '{name}' and mimeType = '{FOLDER}' and trashed = false", "id,name")
        if not hits:
            raise RuntimeError(f"Drive folder '{self.s.gdrive_folder_name}' not found or not shared with these credentials")
        return hits[0]["id"]

    def list_files(self) -> list[DriveFile]:
        """Walk the root folder recursively. Trashed files are left out, so the sync sees them as deleted."""
        files, queue = [], [(self.root_id(), "")]
        while queue:
            folder_id, path = queue.pop()
            for f in self._list(f"'{folder_id}' in parents and trashed = false", FILE_FIELDS):
                if f["mimeType"] == FOLDER:
                    queue.append((f["id"], f"{path}/{f['name']}".strip("/")))
                    continue
                files.append(DriveFile(
                    id=f["id"],
                    name=f["name"],
                    path=path,
                    mime_type=f["mimeType"],
                    # binary files carry an md5; native Google Docs only a version counter
                    version_key=f.get("md5Checksum") or f"v{f.get('version', '')}:{f.get('modifiedTime', '')}",
                    modified_time=f.get("modifiedTime", ""),
                    web_link=f.get("webViewLink", ""),
                ))
        return files

    def download(self, f: DriveFile) -> tuple[bytes, str]:
        from googleapiclient.http import MediaIoBaseDownload

        if f.mime_type == GDOC:
            req, mime = self.svc.files().export_media(fileId=f.id, mimeType=DOCX), DOCX
        else:
            req, mime = self.svc.files().get_media(fileId=f.id, supportsAllDrives=True), f.mime_type
        buf = io.BytesIO()
        dl, done = MediaIoBaseDownload(buf, req), False
        while not done:
            _, done = dl.next_chunk()
        return buf.getvalue(), mime


if __name__ == "__main__":
    s = get_settings()
    if sys.argv[1:] == ["auth"]:
        authorize(s)
    else:
        for f in GDriveConnector(s).list_files():
            print(f"{f.path}/{f.name}\t{f.mime_type}\t{f.id}")
