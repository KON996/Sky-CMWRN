"""Application-level Qt styling for the weather recognition studio."""


STYLESHEET = r"""
QMainWindow, QWidget#root, QWidget#pageHost { background: #f4f7fb; }
QFrame#sidebar { background: #ffffff; border-right: 1px solid #e2e8f0; }
QFrame#brand { background: #ffffff; border-bottom: 1px solid #edf1f5; }
QLabel#brandTitle { color: #18283b; font-size: 18px; font-weight: 700; }
QLabel#brandSub { color: #71839a; font-size: 11px; }
QLabel#sectionLabel { color: #9aaabd; font-size: 10px; font-weight: 600; }
QFrame#nav { background: transparent; border: none; }
QPushButton#navButton { color: #60738a; background: transparent; border: none; border-radius: 6px; padding: 0 12px; text-align: left; font-size: 13px; }
QPushButton#navButton:hover { color: #2364df; background: #f5f8fc; }
QPushButton#navButton:checked { color: #2364df; background: #e9f0ff; font-weight: 600; }
QFrame#topbar { background: #ffffff; border-bottom: 1px solid #e2e8f0; }
QLabel#pageHint { color: #71839a; font-size: 12px; }
QLabel#statusDot { color: #0b907a; font-size: 12px; }
QFrame#panel { background: #ffffff; border: 1px solid #e1e8f0; border-radius: 7px; }
QFrame#segment { background: #edf2f8; border: 1px solid #e0e7f0; border-radius: 6px; }
QPushButton#segmentBtn { color: #536a83; background: transparent; border: none; border-radius: 4px; padding: 7px 10px; }
QPushButton#segmentBtn:checked { color: #ffffff; background: #2364df; font-weight: 600; }
QPushButton#plain, QPushButton#flat { color: #35516e; background: #ffffff; border: 1px solid #d6e0eb; border-radius: 5px; padding: 8px 12px; }
QPushButton#plain:hover, QPushButton#flat:hover { background: #f0f5fc; border-color: #aac1e8; }
QPushButton#primary { color: #ffffff; background: #2364df; border: 1px solid #2364df; border-radius: 5px; padding: 8px 14px; font-weight: 600; }
QPushButton#primary:hover { background: #1c55c4; }
QPushButton#primary:disabled, QPushButton#plain:disabled, QPushButton#flat:disabled { color: #aab7c6; background: #f3f6f9; border-color: #e5eaf0; }
QLineEdit, QComboBox, QDateEdit, QSpinBox { color: #30465d; background: #ffffff; border: 1px solid #d6e0eb; border-radius: 5px; padding: 7px 8px; min-height: 18px; }
QLineEdit:focus, QComboBox:focus, QDateEdit:focus, QSpinBox:focus { border-color: #7da7eb; }
QTableWidget { color: #30465d; background: #ffffff; border: 1px solid #e1e8f0; border-radius: 5px; alternate-background-color: #f9fbfd; selection-background-color: #e8f0ff; selection-color: #1d4fb1; }
QHeaderView::section { color: #60738a; background: #f3f6fa; border: none; border-bottom: 1px solid #dfe7f0; padding: 8px; font-weight: 600; }
QScrollBar:vertical { background: #f4f7fb; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #c7d4e2; min-height: 30px; border-radius: 5px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QToolTip { color: #ffffff; background: #26384e; border: 1px solid #26384e; padding: 5px; }
"""
