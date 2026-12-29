from dataclasses import dataclass
from typing import Protocol

PDF = "application/pdf"
TXT = "text/plain"
MD = "text/markdown"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
GDOC = "application/vnd.google-apps.document"
FOLDER = "application/vnd.google-apps.folder"

# Mime types the pipeline can turn into text. Google Docs are exported as DOCX so tables survive.
SUPPORTED_MIMES = {PDF, TXT, MD, DOCX, GDOC}


@dataclass
class DriveFile:
    id: str
    name: str
    path: str  # folder path inside the synced root, e.g. "HR" or "" for the root
    mime_type: str
    version_key: str  # changes whenever the content changes (md5Checksum, or version for Google Docs)
    modified_time: str  # RFC 3339
    web_link: str = ""

    @property
    def supported(self) -> bool:
        return self.mime_type in SUPPORTED_MIMES


class Connector(Protocol):
    def list_files(self) -> list[DriveFile]: ...

    def download(self, f: DriveFile) -> tuple[bytes, str]:
        """Return the file bytes and the mime type they are in (Google Docs come back as DOCX)."""
        ...
