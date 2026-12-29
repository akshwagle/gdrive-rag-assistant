from app.config import Settings
from app.connectors.base import Connector


def make_connector(s: Settings) -> Connector:
    if s.connector == "local":
        from app.connectors.local import LocalConnector

        return LocalConnector(s.local_drive_dir)
    from app.connectors.gdrive import GDriveConnector

    return GDriveConnector(s)
