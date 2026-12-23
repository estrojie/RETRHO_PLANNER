# main.py
from __future__ import annotations
import sys
from io       import BytesIO



from PySide6.QtCore    import (
    Qt, QTimer
)
from PySide6.QtGui     import (
    QFont, QFontDatabase, QImage, QPixmap, QGuiApplication,
    QColor, QPalette,
)
from PySide6.QtWidgets import (
    QApplication, QWidget, QFormLayout, QPushButton, QMessageBox, QLineEdit, QComboBox, QSizePolicy, QStyle, QAbstractSpinBox,
)



def std_icon(widget: QWidget, enum_name: str):
    sp = getattr(QStyle.StandardPixmap, enum_name, None) or \
         getattr(QStyle, enum_name, None) or \
         QStyle.StandardPixmap.SP_FileIcon
    return widget.style().standardIcon(sp)


def style_toolbar_button(btn: QPushButton):
    btn.setProperty("toolbarButton", True)
    btn.setCursor(Qt.PointingHandCursor)
    try:
        btn.style().unpolish(btn); btn.style().polish(btn)
    except Exception:
        pass


def style_primary_button(btn: QPushButton):
    """Mark a high-value action with a stronger hover/focus treatment."""
    btn.setProperty("primaryButton", True)
    btn.setCursor(Qt.PointingHandCursor)
    try:
        btn.style().unpolish(btn); btn.style().polish(btn)
    except Exception:
        pass


def fit_window_to_screen(widget: QWidget, preferred_w: int, preferred_h: int,
                         min_w: int = 760, min_h: int = 520):
    """Fit a window to the available display without hard-coding a large minimum."""
    try:
        screen = widget.screen() or QGuiApplication.primaryScreen()
        geom = screen.availableGeometry() if screen is not None else None
        if geom is not None:
            max_w = max(640, int(geom.width() * 0.96))
            max_h = max(480, int(geom.height() * 0.94))
            widget.setMinimumSize(
                min(int(min_w), max(640, int(max_w * 0.82))),
                min(int(min_h), max(480, int(max_h * 0.78))),
            )
            widget.resize(min(int(preferred_w), max_w), min(int(preferred_h), max_h))
            return
    except Exception:
        pass
    widget.setMinimumSize(min_w, min_h)
    widget.resize(preferred_w, preferred_h)


def configure_interactive_widgets(root: QWidget):
    """Normalize controls across macOS/Windows/Linux and expose clickable affordances."""
    widgets = [root] + root.findChildren(QWidget)
    for widget in widgets:
        layout = widget.layout()
        if isinstance(layout, QFormLayout):
            layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            layout.setRowWrapPolicy(QFormLayout.WrapLongRows)
            layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)

    for btn in root.findChildren(QPushButton):
        btn.setCursor(Qt.PointingHandCursor)
        btn.setMinimumHeight(max(30, btn.minimumHeight()))

    for spin in root.findChildren(QAbstractSpinBox):
        spin.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
        spin.setMinimumHeight(max(30, spin.minimumHeight()))
        spin.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    for edit in root.findChildren(QLineEdit):
        # QSpinBox/QDoubleSpinBox/QDateEdit own internal QLineEdits. Styling
        # those child editors directly can distort native/macOS geometry, so
        # only normalize standalone text-entry fields.
        parent = edit.parentWidget()
        if isinstance(parent, (QAbstractSpinBox, QComboBox)):
            continue
        edit.setMinimumHeight(max(30, edit.minimumHeight()))
        edit.setMinimumWidth(max(100, edit.minimumWidth()))
        edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    for combo in root.findChildren(QComboBox):
        combo.setMinimumHeight(max(30, combo.minimumHeight()))


def thread_is_running(worker):
    try:
        return worker is not None and worker.isRunning()
    except RuntimeError:
        return False  # Qt already destroyed a completed thread


def defer_close(widget, event, workers):
    """Keep live QThreads owned until they finish; never kill a Python/Qt thread.

    Network calls have finite timeouts. Do not block the GUI while waiting.
    Repeated close requests share the same polling timer.
    """
    active = [worker for worker in workers if thread_is_running(worker)]
    if not active:
        return False
    for worker in active:
        worker.requestInterruption()
    event.ignore()
    if not getattr(widget, "_closing_after_work", False):
        widget._closing_after_work = True
        widget.setEnabled(False)
        widget.setWindowTitle(widget.windowTitle() + " — finishing background work")
        timer = QTimer(widget)
        timer.setInterval(100)
        def check():
            if not any(thread_is_running(worker) for worker in active):
                timer.stop()
                widget.close()
        timer.timeout.connect(check)
        timer.start()
    return True


def copy_figure_to_clipboard(fig, parent=None, msg: str = "Plot copied to clipboard."):
    try:
        buf   = BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
        image = QImage.fromData(buf.getvalue(), "PNG")
        if image.isNull():
            raise RuntimeError("Failed to create clipboard image.")
        QGuiApplication.clipboard().setPixmap(QPixmap.fromImage(image))
        if parent is not None and hasattr(parent, "statusBar"):
            parent.statusBar().showMessage(msg, 3000)
    except Exception as e:
        QMessageBox.warning(parent, "Clipboard Error", f"Could not copy plot.\n\n{e}")

def apply_app_style(app: QApplication):
    # Fusion behaves consistently across platforms; in particular it prevents
    # macOS native spin boxes/form controls from collapsing under a custom QSS.
    try:
        app.setStyle("Fusion")
    except Exception:
        pass

    try:
        if sys.platform == "win32":
            app.setFont(QFont("Segoe UI", 10))
        else:
            app.setFont(QFontDatabase.systemFont(QFontDatabase.GeneralFont))
    except Exception:
        pass

    # Give every platform the same dark fallback palette.  The stylesheet
    # below still controls the detailed appearance, while this palette covers
    # plain QWidget/QDialog/container surfaces that Linux/Fusion would
    # otherwise paint with the host desktop's light system colors.
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#181a1f"))
    palette.setColor(QPalette.WindowText, QColor("#e5e5e5"))
    palette.setColor(QPalette.Base, QColor("#14161b"))
    palette.setColor(QPalette.AlternateBase, QColor("#202329"))
    palette.setColor(QPalette.ToolTipBase, QColor("#23262c"))
    palette.setColor(QPalette.ToolTipText, QColor("#ffffff"))
    palette.setColor(QPalette.Text, QColor("#e5e5e5"))
    palette.setColor(QPalette.Button, QColor("#2a2d33"))
    palette.setColor(QPalette.ButtonText, QColor("#f0f0f0"))
    palette.setColor(QPalette.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.Link, QColor("#79b8ff"))
    palette.setColor(QPalette.Highlight, QColor("#1b4f8a"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.PlaceholderText, QColor("#707784"))

    # Keep disabled controls readable without falling back to the host palette.
    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#707784"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor("#707784"))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#888888"))
    app.setPalette(palette)

    app.setStyleSheet("""
    QMainWindow {
        background-color: #181a1f;
    }
    QDialog, QMessageBox {
        background-color:#181a1f;
        color:#e5e5e5;
    }
    QWidget#mainPanel {
        background-color:transparent;
    }
    QScrollArea, QScrollArea > QWidget > QWidget {
        background-color:#181a1f;
    }
    QMenuBar {
        background-color:#181a1f;
        color:#e5e5e5;
    }
    QMenuBar::item:selected {
        background-color:#353f50;
    }
    QMenu {
        background-color:#202329;
        color:#e5e5e5;
        border:1px solid #3a3d45;
    }
    QMenu::item:selected {
        background-color:#315d8a;
        color:#ffffff;
    }
    QLabel { color: #d7d7d7; }
    QGroupBox {
        border:1px solid #3a3d45; border-radius:8px; margin-top:10px;
        padding:8px; font-weight:600; color:#d0d0d0;
        background-color:rgba(21,23,28,0.55);
    }
    QGroupBox::title {
        subcontrol-origin:margin; subcontrol-position:top left;
        left:12px; padding:0 6px; color:#cfcfcf;
    }
    QLineEdit, QSpinBox, QDoubleSpinBox, QDateEdit, QComboBox {
        background-color:#14161b; border:1px solid #3a3d45; border-radius:6px;
        padding:5px 7px; min-height:22px; color:#e5e5e5;
        selection-background-color:#2b6cb0;
    }
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
    QDateEdit:focus, QComboBox:focus { border:1px solid #4a90e2; }
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
    QDateEdit:disabled, QComboBox:disabled {
        background-color:#202329;
        border:1px solid #2d3139;
        color:#707784;
    }
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {
        background:#8d9bad; width:18px; border:1px solid #526176;
    }
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
        background:#b2c4d8;
    }
    QCheckBox::indicator { width:15px; height:15px; border:1px solid #758398; border-radius:3px; }
    QCheckBox::indicator:checked { background:#568bc6; border:2px solid #b5d7ff; }
    QCheckBox:disabled, QLabel:disabled { color:#707784; }
    QPushButton {
        background-color:#2a2d33; border:1px solid #3a3d45;
        padding:7px 10px; border-radius:6px; color:#f0f0f0;
    }
    QPushButton:hover {
        background-color:#353f50; border:1px solid #5a8fd8;
    }
    QPushButton:pressed { background-color:#244d7a; border:1px solid #79aef0; }
    QPushButton[primaryButton="true"] {
        background-color:#24476d; border:1px solid #4a78a8; font-weight:600;
    }
    QPushButton[primaryButton="true"]:hover {
        background-color:#2c6395; border:1px solid #79b8ff; color:#ffffff;
    }
    QPushButton[toolbarButton="true"] {
        background-color:#262b34; border:1px solid #41506a; padding:7px 12px;
    }
    QPushButton[toolbarButton="true"]:hover {
        background-color:#315d8a; border:1px solid #79b8ff; color:#ffffff;
    }
    QPushButton[toolbarButton="true"]:pressed {
        background-color:#1f5fa6; border:1px solid #79aef0;
    }
    QPushButton[toolbarButton="true"]:checked {
        background-color:#1b4f8a; border:1px solid #4a90e2; color:#ffffff;
    }
    QPushButton:disabled { color:#888; background-color:#23262c; border-color:#2c2f36; }
    QPushButton:checked  { background-color:#1b4f8a; border:1px solid #4a90e2; color:#ffffff; }
    QPushButton:checked:hover { background-color:#2262a6; }
    QTabWidget::pane {
        border:1px solid #3a3d45; border-radius:8px; top:-1px;
        background-color:rgba(21,23,28,0.35);
    }
    QTabBar::tab {
        background:#2a2d33; padding:8px 14px; border:1px solid #3a3d45;
        border-bottom:none; border-top-left-radius:7px; border-top-right-radius:7px;
        color:#cfcfcf; margin-right:2px;
    }
    QTabBar::tab:selected { background:#1b1d23; color:#ffffff; border-top:2px solid #79b8ff; }
    QTableWidget {
        background-color:rgba(18,20,25,0.55); border:1px solid #3a3d45;
        border-radius:8px; gridline-color:#2f323a; color:#e5e5e5;
        selection-background-color:#1b4f8a; selection-color:#ffffff;
    }
    QHeaderView::section {
        background-color:#23262c; padding:6px; border:1px solid #3a3d45;
        color:#dcdcdc; font-weight:600;
    }
    QStatusBar {
        background-color:rgba(18,20,25,0.65); border-top:1px solid #3a3d45; color:#cfcfcf;
    }
    """)
