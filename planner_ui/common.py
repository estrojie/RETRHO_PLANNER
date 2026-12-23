# main.py
from __future__ import annotations
import sys
from io       import BytesIO
from pathlib import Path



from PySide6.QtCore    import (
    Qt, QTimer
)
from PySide6.QtGui     import (
    QFont, QFontDatabase, QImage, QPixmap, QGuiApplication,
    QColor, QPalette,
)
from PySide6.QtWidgets import (
    QApplication, QWidget, QFormLayout, QPushButton, QMessageBox, QLineEdit, QComboBox, QSizePolicy, QStyle, QAbstractSpinBox, QScrollArea, QSplitter, QFrame,
)



class AdaptiveWorkspace(QScrollArea):
    """Two resizable panes, stacked at narrow widths, scrollable on short displays.

    The same widget instances stay mounted when orientation changes, preserving
    selections, results and input state. Scroll only when content cannot fit.
    """
    def __init__(self, first, second, *, threshold=1100, wide_height=650, compact_height=1100):
        super().__init__()
        self.threshold = threshold
        self.wide_height = wide_height
        self.compact_height = compact_height
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(first)
        self.splitter.addWidget(second)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.setWidget(self.splitter)
        self._compact = None
        self._reset_sizes = False

    def set_content_heights(self, wide, compact):
        self.wide_height, self.compact_height = wide, compact
        self.reflow()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def _equalize(self):
        if not self._reset_sizes:
            return
        self._reset_sizes = False
        extent = self.splitter.height() if self._compact else self.splitter.width()
        self.splitter.setSizes([extent // 2, extent - extent // 2])

    def reflow(self):
        compact = self.width() < self.threshold
        if compact != self._compact:
            self._compact = compact
            self.splitter.setOrientation(Qt.Vertical if compact else Qt.Horizontal)
            self.verticalScrollBar().setValue(0)
            self._reset_sizes = True
            QTimer.singleShot(0, self._equalize)
        self.splitter.setMinimumHeight(self.compact_height if compact else self.wide_height)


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
        if isinstance(parent, (QAbstractSpinBox, QScrollArea, QSplitter, QFrame, QComboBox)):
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
    palette.setColor(QPalette.Window, QColor("#111720"))
    palette.setColor(QPalette.WindowText, QColor("#e5e5e5"))
    palette.setColor(QPalette.Base, QColor("#111720"))
    palette.setColor(QPalette.AlternateBase, QColor("#18212d"))
    palette.setColor(QPalette.ToolTipBase, QColor("#18212d"))
    palette.setColor(QPalette.ToolTipText, QColor("#ffffff"))
    palette.setColor(QPalette.Text, QColor("#e5e5e5"))
    palette.setColor(QPalette.Button, QColor("#202c3a"))
    palette.setColor(QPalette.ButtonText, QColor("#f0f0f0"))
    palette.setColor(QPalette.BrightText, QColor("#ffffff"))
    palette.setColor(QPalette.Link, QColor("#82baf7"))
    palette.setColor(QPalette.Highlight, QColor("#1b4f8a"))
    palette.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.PlaceholderText, QColor("#8192a5"))

    # Keep disabled controls readable without falling back to the host palette.
    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor("#8192a5"))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor("#8192a5"))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor("#888888"))
    app.setPalette(palette)

    assets = Path(__file__).resolve().parents[1] / "assets"
    stylesheet = """
    QMainWindow {
        background-color: #111720;
    }
    QDialog, QMessageBox {
        background-color:#111720;
        color:#e5e5e5;
    }
    QWidget#mainPanel {
        background-color:transparent;
    }
    QScrollArea, QScrollArea > QWidget > QWidget {
        background-color:#111720;
    }
    QWidget#sessionStrip { background:#18212d; border:1px solid #303d4b; border-radius:7px; }
    QSplitter::handle { background:#303d4b; }
    QScrollBar:vertical { background:#111720; width:12px; margin:0; }
    QScrollBar:horizontal { background:#111720; height:12px; margin:0; }
    QScrollBar::handle { background:#526176; border-radius:5px; min-height:25px; min-width:25px; }
    QScrollBar::add-line, QScrollBar::sub-line { width:0; height:0; }
    QScrollBar::add-page, QScrollBar::sub-page { background:none; }

    QMenuBar {
        background-color:#111720;
        color:#e5e5e5;
    }
    QMenuBar::item:selected {
        background-color:#353f50;
    }
    QMenu {
        background-color:#18212d;
        color:#e5e5e5;
        border:1px solid #303d4b;
    }
    QMenu::item:selected {
        background-color:#315d8a;
        color:#ffffff;
    }
    QLabel { color: #d7d7d7; }
    QGroupBox {
        border:1px solid #303d4b; border-radius:8px; margin-top:10px;
        padding:8px; font-weight:600; color:#d0d0d0;
        background-color:#18212d;
    }
    QGroupBox::title {
        subcontrol-origin:margin; subcontrol-position:top left;
        left:12px; padding:0 6px; color:#cfcfcf;
    }
    QLineEdit, QSpinBox, QDoubleSpinBox, QDateEdit, QComboBox {
        background-color:#111720; border:1px solid #303d4b; border-radius:6px;
        padding:5px 7px; min-height:22px; color:#e5e5e5;
        selection-background-color:#2b6cb0;
    }
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
    QDateEdit:focus, QComboBox:focus { border:1px solid #4a90e2; }
    QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
    QDateEdit:disabled, QComboBox:disabled {
        background-color:#18212d;
        border:1px solid #2d3139;
        color:#8192a5;
    }
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {
        background:#26374a; width:18px; border:1px solid #405068;
    }
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background:#315d8a; }
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image:url("SPIN_UP"); width:9px; height:5px; }
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image:url("SPIN_DOWN"); width:9px; height:5px; }
    QCheckBox::indicator { width:15px; height:15px; border:1px solid #758398; border-radius:3px; }
    QCheckBox::indicator:checked { background:#568bc6; border:2px solid #b5d7ff; }
    QCheckBox:disabled, QLabel:disabled { color:#8192a5; }
    QPushButton {
        background-color:#202c3a; border:1px solid #303d4b;
        padding:5px 9px; border-radius:6px; color:#f0f0f0;
    }
    QPushButton:hover {
        background-color:#353f50; border:1px solid #5a8fd8;
    }
    QPushButton:pressed { background-color:#244d7a; border:1px solid #79aef0; }
    QPushButton[primaryButton="true"] {
        background-color:#2f6091; border:1px solid #4a78a8; font-weight:600;
    }
    QPushButton[primaryButton="true"]:hover {
        background-color:#2c6395; border:1px solid #82baf7; color:#ffffff;
    }
    QPushButton[toolbarButton="true"] {
        background-color:#262b34; border:1px solid #41506a; padding:5px 9px;
    }
    QPushButton[toolbarButton="true"]:hover {
        background-color:#315d8a; border:1px solid #82baf7; color:#ffffff;
    }
    QPushButton[toolbarButton="true"]:pressed {
        background-color:#1f5fa6; border:1px solid #79aef0;
    }
    QPushButton[toolbarButton="true"]:checked {
        background-color:#1b4f8a; border:1px solid #4a90e2; color:#ffffff;
    }
    QPushButton:disabled { color:#888; background-color:#18212d; border-color:#2c2f36; }
    QPushButton:checked  { background-color:#1b4f8a; border:1px solid #4a90e2; color:#ffffff; }
    QPushButton:checked:hover { background-color:#2262a6; }
    QTabWidget::pane {
        border:1px solid #303d4b; border-radius:8px; top:-1px;
        background-color:#111720;
    }
    QTabBar::tab {
        background:#202c3a; padding:8px 14px; border:1px solid #303d4b;
        border-bottom:none; border-top-left-radius:7px; border-top-right-radius:7px;
        color:#cfcfcf; margin-right:2px;
    }
    QTabBar::tab:selected { background:#18212d; color:#ffffff; border-top:2px solid #82baf7; }
    QTableWidget {
        background-color:#111720; border:1px solid #303d4b;
        border-radius:8px; gridline-color:#2f323a; color:#e5e5e5;
        selection-background-color:#1b4f8a; selection-color:#ffffff;
    }
    QHeaderView::section {
        background-color:#18212d; padding:6px; border:1px solid #303d4b;
        color:#dcdcdc; font-weight:600;
    }
    QStatusBar {
        background-color:rgba(18,20,25,0.65); border-top:1px solid #303d4b; color:#cfcfcf;
    }
    """
    app.setStyleSheet(stylesheet.replace("SPIN_UP", (assets / "spin-up.xpm").as_posix())
                     .replace("SPIN_DOWN", (assets / "spin-down.xpm").as_posix()))
