"""A folder on disk that behaves like the Drive connector: for offline runs, demos and tests.

The file id is the inode, so a rename or an in-place overwrite keeps its id, as Drive does.
"""
import hashlib
import mimetypes
from datetime import datetime, timezone
from pathlib import Path

from app.connectors.base import DOCX, MD, PDF, TXT, DriveFile

EXT_MIMES = {".pdf": PDF, ".txt": TXT, ".md": MD, ".docx": DOCX}


class LocalConnector:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise RuntimeError(f"LOCAL_DRIVE_DIR {self.root} is not a directory")

    def list_files(self) -> list[DriveFile]:
        out = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            st = p.stat()
            rel = p.parent.relative_to(self.root).as_posix()
            out.append(DriveFile(
                id=f"local-{st.st_ino}",
                name=p.name,
                path="" if rel == "." else rel,
                mime_type=EXT_MIMES.get(p.suffix.lower()) or mimetypes.guess_type(p.name)[0] or "application/octet-stream",
                version_key=hashlib.md5(p.read_bytes()).hexdigest(),
                modified_time=datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
                web_link=p.resolve().as_uri(),
            ))
        return out

    def download(self, f: DriveFile) -> tuple[bytes, str]:
        return (self.root / f.path / f.name).read_bytes(), f.mime_type
