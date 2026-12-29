"""GDriveConnector against a fake Drive v3 service (no network, no credentials)."""
from app.config import Settings
from app.connectors.base import DOCX, FOLDER, GDOC, PDF
from app.connectors.gdrive import GDriveConnector

TREE = {  # parent id -> children, served two per page to exercise pagination
    "root": [
        {"id": "f-pol", "name": "Policies", "mimeType": FOLDER},
        {"id": "f-hr", "name": "HR", "mimeType": FOLDER},
        {"id": "pdf1", "name": "Refund_Policy.pdf", "mimeType": PDF, "md5Checksum": "abc", "modifiedTime": "2026-04-01T00:00:00Z"},
    ],
    "f-pol": [{"id": "doc1", "name": "Compliance Policy", "mimeType": GDOC, "version": "7", "modifiedTime": "2026-05-01T00:00:00Z"}],
    "f-hr": [{"id": "f-sub", "name": "Leave", "mimeType": FOLDER}],
    "f-sub": [],
}


class Req:
    def __init__(self, result):
        self.result = result

    def execute(self):
        return self.result


class FakeFiles:
    def __init__(self):
        self.exported = []

    def list(self, q, fields, pageSize, pageToken, **kw):
        if q.startswith("name = "):
            return Req({"files": [{"id": "root", "name": "Nimbus_RAG_Test"}]})
        children = TREE[q.split("'")[1]]
        start = int(pageToken or 0)
        page = {"files": children[start:start + 2]}
        if start + 2 < len(children):
            page["nextPageToken"] = str(start + 2)
        return Req(page)

    def export_media(self, fileId, mimeType):
        self.exported.append((fileId, mimeType))
        return "export-request"


class FakeService:
    def __init__(self):
        self._files = FakeFiles()

    def files(self):
        return self._files


def connector() -> GDriveConnector:
    c = GDriveConnector.__new__(GDriveConnector)  # skip real auth
    c.s, c.svc = Settings(_env_file=None), FakeService()
    return c


def test_list_walks_subfolders_and_sets_paths_and_versions():
    files = {f.name: f for f in connector().list_files()}
    assert set(files) == {"Refund_Policy.pdf", "Compliance Policy"}
    assert files["Refund_Policy.pdf"].path == "" and files["Refund_Policy.pdf"].version_key == "abc"
    assert files["Compliance Policy"].path == "Policies"
    assert files["Compliance Policy"].version_key.startswith("v7:") and files["Compliance Policy"].supported


def test_google_docs_are_exported_as_docx(monkeypatch):
    import googleapiclient.http as gh

    class FakeDownload:
        def __init__(self, buf, req):
            buf.write(b"docx-bytes")

        def next_chunk(self):
            return None, True

    monkeypatch.setattr(gh, "MediaIoBaseDownload", FakeDownload)
    c = connector()
    doc = next(f for f in c.list_files() if f.mime_type == GDOC)
    assert c.download(doc) == (b"docx-bytes", DOCX)
    assert c.svc.files().exported == [("doc1", DOCX)]
