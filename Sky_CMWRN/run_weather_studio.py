"""Launch the standalone weather recognition studio."""
import sys
from pathlib import Path


def configure_paths():
    deps = Path.home() / "AppData" / "Local" / "SkyWeatherStudio" / "deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    if not __package__:
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)


def main():
    configure_paths()
    from PySide6.QtWidgets import QApplication
    from sky_cmwrn.studio.app import WeatherStudio
    from sky_cmwrn.studio.styles import STYLESHEET

    app = QApplication(sys.argv)
    app.setApplicationName("Sky Weather Studio")
    app.setStyleSheet(STYLESHEET)
    window = WeatherStudio()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
