# -*- coding: utf-8 -*-
"""
驾驶任务分段标注工具 · 专业版（PyQt5）
--------------------------------------
左图右栏布局，按钮切换模式，替代 matplotlib 版的快捷键交互。

业务逻辑（pix↔m 换算、标定解析、区段长计算）复用自 分段标注.py，
仅 UI 层改为 PyQt5。JSON 输出格式与原版完全兼容，脚本3 无需改动。

交互：
    左键    → 当前模式操作（画点/测距/加备注）
    右键    → 撤销（画点/测量/删除选中区域）
    滚轮    → 缩放
    中键拖动→ 平移视图
    Enter   → 闭合当前多边形（画区域模式）

运行：
    D:/anaconda/python.exe 分段标注_Pro.py
"""
import os
import sys
import json
import re
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))

# ── 业务逻辑函数（原 分段标注.py，现内联避免外部依赖）──
SEG_COLORS = ['#FFE0B2', '#C8E6C9', '#BBDEFB', '#F8BBD0', '#D1C4E9',
              '#FFCCBC', '#B2DFDB', '#F0F4C3']

# 导出图（方案B）用的段色：与第四章 4.3(1) 堆叠柱一致（初始操纵段为蓝灰）
SEG_PALETTE = {'初始操纵段': '#7EA2C4', '加速段': '#8FBF7F',
               '间隙搜索段': '#F2D06B', '汇流操纵段': '#E8A25C',
               '汇入失败段': '#D98080'}

# 区段英文名（导出图内用）
SEG_EN = {'初始操纵段': 'Initial steering component', '加速段': 'Acceleration',
          '间隙搜索段': 'Gap search', '汇流操纵段': 'Merge steering',
          '汇入失败段': 'Abort'}


def seg_en(name):
    return SEG_EN.get(name, name)


def seg_palette_color(idx, name):
    """按名字取方案B的段色，未知名字回退到 SEG_COLORS"""
    return QColor(SEG_PALETTE.get(name, SEG_COLORS[idx % len(SEG_COLORS)]))


def band_at(poly, x, top=True):
    """多边形在 x 处的上/下边界 y"""
    ys = []
    n = len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (x1 - x) * (x2 - x) <= 0 and abs(x2 - x1) > 1e-9:
            t = (x - x1) / (x2 - x1)
            ys.append(y1 + t * (y2 - y1))
    if not ys:
        return None
    return min(ys) if top else max(ys)


def shared_edge(A, B, tol=4.0):
    """两个多边形共用的那条边（返回两个端点）"""
    pts = []
    for p in A:
        for q in B:
            if abs(p[0] - q[0]) < tol and abs(p[1] - q[1]) < tol:
                pts.append(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if best is None or d > best[0]:
                best = (d, pts[i], pts[j])
    if best and best[0] > 5:
        return best[1], best[2]
    return None


def draw_dashed(draw, p1, p2, color, width=4, dash=22, gap=15):
    (x1, y1), (x2, y2) = p1, p2
    total = float(np.hypot(x2 - x1, y2 - y1))
    if total < 1:
        return
    ux, uy = (x2 - x1) / total, (y2 - y1) / total
    t = 0.0
    while t < total:
        t2 = min(t + dash, total)
        draw.line([(x1 + ux * t, y1 + uy * t), (x1 + ux * t2, y1 + uy * t2)],
                  fill=color, width=width)
        t = t2 + gap
MIN_VERTICES = 3   # 多边形最少顶点数


def parse_calibration(txt_path):
    """解析标定文件，返回 regions: [(x_start, x_end, scale_m_per_pix), ...]"""
    if not os.path.exists(txt_path):
        return None
    lines = None
    for enc in ['gbk', 'utf-8', 'gb2312', 'utf-16']:
        try:
            with open(txt_path, 'r', encoding=enc) as f:
                lines = f.read()
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    if lines is None:
        return None
    regions = []
    scales = re.findall(r'平均比例尺:\s*([0-9.eE+-]+)\s*米/像素', lines)
    ranges = re.findall(r'x轴范围:\s*(\d+)\s*-\s*(\d+)\s*像素', lines)
    for scale_str, (x0_str, x1_str) in zip(scales, ranges):
        regions.append((int(x0_str), int(x1_str), float(scale_str)))
    return regions if regions else None


def parse_mask_csv(csv_path):
    """读取掩码参数 csv，返回道路上下边界(归一化 y)。"""
    default = (0.35, 0.52)
    if not os.path.exists(csv_path):
        return default
    try:
        import csv as _csv
        row = None
        for enc in ['utf-8-sig', 'gbk', 'utf-8']:
            try:
                with open(csv_path, 'r', encoding=enc) as f:
                    reader = _csv.DictReader(f)
                    row = next(reader)
                break
            except (UnicodeDecodeError, UnicodeError):
                continue
        if row is None:
            return default
        ys = []
        for i in range(1, 10):
            for k in ('p{}_y'.format(i), 'p{}_y '.format(i)):
                if k in row and row[k]:
                    ys.append(float(row[k])); break
        if not ys:
            return default
        return (min(ys), max(ys))
    except Exception:
        return default


def pix_to_m(x_pix, regions, fallback_m_per_pix):
    """像素 x → 米坐标。"""
    if regions:
        total_m = 0.0
        for (x0, x1, scale) in regions:
            if x_pix <= x0:
                continue
            seg_end = min(x_pix, x1)
            if seg_end > x0:
                total_m += (seg_end - x0) * scale
        return total_m
    return x_pix * fallback_m_per_pix


def compute_segment_length_m(vertices_m):
    """计算多边形区域的"区段长"（沿道路方向的有效长度，米）。"""
    n = len(vertices_m)
    edges = []
    for i in range(n):
        x0, y0 = vertices_m[i]
        x1, y1 = vertices_m[(i + 1) % n]
        edges.append(np.hypot(x1 - x0, y1 - y0))
    half = n // 2
    if half < 2:
        return max(edges)
    best = 0.0
    for i in range(half):
        j = (i + half) % n
        pair_avg = (edges[i] + edges[j]) / 2
        if pair_avg > best:
            best = pair_avg
    return best


def fit_pixy_to_m(road_top_norm, road_bottom_norm, road_width_m=24.0):
    """估算 y_pix → y_m 的换算（保留接口兼容）。"""
    return road_width_m, 0.0


# ── PyQt5 ──
from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import (QPixmap, QImage, QPen, QBrush, QColor, QPolygonF,
                         QFont, QPainter)
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout,
                             QVBoxLayout, QPushButton, QFileDialog, QListWidget,
                             QListWidgetItem, QLabel, QStatusBar, QButtonGroup,
                             QMessageBox, QInputDialog, QSplitter, QFrame,
                             QGraphicsView, QGraphicsScene, QGraphicsItem,
                             QShortcut, QSpinBox, QColorDialog, QCheckBox)
from PyQt5.QtGui import QKeySequence
from PIL import Image as PILImage

# y 方向米换算需要
IMG_ROAD_WIDTH_M = 24.0


def np_img_to_qpixmap(np_img):
    """numpy 图像 → QPixmap"""
    h, w = np_img.shape[0], np_img.shape[1]
    if np_img.dtype != np.uint8:
        np_img = np_img.astype(np.uint8)
    qimg = QImage(np_img.data, w, h, np_img.strides[0], QImage.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


class GraphicsView(QGraphicsView):
    """支持滚轮缩放 + 中键拖动的图片视图"""
    mouse_pos_changed = pyqtSignal(float, float)   # 发出鼠标在场景中的坐标
    mouse_clicked = pyqtSignal(float, float, Qt.MouseButton)  # 点击信号

    def __init__(self, scene):
        super().__init__(scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.NoDrag)  # 不用内置拖动（它绑左键）
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self._zoom = 1.0
        self._panning = False           # 中键拖动中
        self._pan_start = None          # 拖动起始点（视口坐标）

    def wheelEvent(self, event):
        """滚轮缩放"""
        factor = 1.15
        if event.angleDelta().y() > 0:
            self.scale(factor, factor)
            self._zoom *= factor
        else:
            self.scale(1 / factor, 1 / factor)
            self._zoom /= factor

    def mousePressEvent(self, event):
        # 中键：开始拖动平移
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
        # 左键/右键：发出点击信号（场景坐标），由外部处理
        pt = self.mapToScene(event.pos())
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            self.mouse_clicked.emit(pt.x(), pt.y(), event.button())
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        # 中键拖动平移
        if self._panning and self._pan_start is not None:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())
            return
        # 否则正常移动：发坐标信号
        pt = self.mapToScene(event.pos())
        self.mouse_pos_changed.emit(pt.x(), pt.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self._panning = False
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor)
            return
        super().mouseReleaseEvent(event)


class AnnotationWindow(QMainWindow):
    """主窗口：左图右栏"""

    def __init__(self, img_path, regions, road_top, road_bottom, fallback, out_path,
                 initial_data=None):
        super().__init__()
        self.img_path = img_path
        self.regions = regions
        self.road_top = road_top
        self.road_bottom = road_bottom
        self.fallback = fallback
        self.out_path = out_path
        self.base_name = os.path.splitext(os.path.basename(img_path))[0]
        self.setWindowTitle(f'分段标注 Pro - {self.base_name}')
        self.resize(1400, 850)
        # 从已有JSON加载初始数据（分段/断面/测量）
        self._initial_data = initial_data or {}

        # 加载图片
        pil_img = PILImage.open(img_path).convert('RGB')
        self.img_w, self.img_h = pil_img.size
        self.np_img = np.array(pil_img)
        self.qpixmap = np_img_to_qpixmap(self.np_img)

        # 状态
        self.mode = 'polygon'   # polygon / measure / note / cross_section
        self.completed = []     # 已完成区域列表
        self.current_points = []  # 正在画的点 [(x,y), ...]
        self.measure_points = []  # 测量两点
        self.measurements = []    # 已完成测量
        self.cross_sections = []  # 断面列表 [{name, p1_pix, p2_pix, p1_m, p2_m, x_m}]（最多2条）
        self._cross_pending = None  # 断面第一点缓存 (x,y)
        # 显示区域（导出时保留的画面范围，可画多块；不画则保留整幅图）
        self.keep_regions = []       # [{'vertices_pix': [[x,y],...], 'vertices_m': [[x,y],...]}, ...]
        self.keep_preview_mask = True    # 预览：保留区之外变暗
        self.keep_export_white = False   # 导出：保留区之外留白
        self.keep_margin = 30            # 裁剪边距（像素）
        # 标签字体设置（可由右栏调节）
        self.label_font_size = 9       # 磅
        self.label_color = QColor(Qt.white)   # 默认白色
        # 顶点吸附设置
        self.snap_enabled = True       # 开关（右栏复选框控制）
        self.snap_threshold = 15.0     # 吸附阈值（像素）

        # 场景图元引用（便于清除重画）
        self._temp_items = []   # 临时图元（当前点、预览线等）
        self._poly_items = []   # 已完成区域图元
        self._cross_items = []  # 断面图元
        self._measure_items = []  # 测量图元
        self._keep_items = []   # 显示区域图元（虚线框 + 区域外遮罩）
        self._measure_preview = None  # 测量预览线
        self._point_preview = None    # 画点预览线
        # x/y 换算系数（从轨迹数据标定，_calibrate_y_from_track 会设置）
        self._x_slope = None      # x_m = slope * x_pix + intercept（优于 fallback）
        self._x_intercept = 0.0
        self._y_slope = None
        self._y_intercept = 0.0

        self._init_ui()
        self._load_image_to_scene()
        # 从同目录轨迹数据标定 y 换算（修正 y 米坐标精度）
        self._calibrate_y_from_track(os.path.dirname(img_path), self.base_name)
        # 加载已有JSON的数据（分段/断面/测量）
        self._load_initial_data()

        # Enter 快捷键闭合
        QShortcut(QKeySequence(Qt.Key_Return), self, activated=self._close_polygon)
        QShortcut(QKeySequence(Qt.Key_Enter), self, activated=self._close_polygon)
        QShortcut(QKeySequence('Esc'), self, activated=self._clear_current)

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # ── 左侧：图片视图 ──
        self.scene = QGraphicsScene()
        self.view = GraphicsView(self.scene)
        self.view.mouse_pos_changed.connect(self._on_mouse_move)
        self.view.mouse_clicked.connect(self._on_click)
        splitter.addWidget(self.view)

        # ── 右侧：控制面板 ──
        panel = QWidget()
        panel.setFixedWidth(260)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(6, 6, 6, 6)

        # 模式按钮组（互斥）
        panel_layout.addWidget(QLabel('操作模式：'))
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.btn_polygon = QPushButton('▶ 画区域')
        self.btn_measure = QPushButton('  测距')
        self.btn_note = QPushButton('  备注')
        self.btn_cross = QPushButton('  断面')
        self.btn_keep = QPushButton('  显示区域')
        for i, btn in enumerate([self.btn_polygon, self.btn_measure, self.btn_note,
                                 self.btn_cross, self.btn_keep]):
            btn.setCheckable(True)
            btn.setMinimumHeight(36)
            self.mode_group.addButton(btn, i)
            panel_layout.addWidget(btn)
        self.btn_polygon.setChecked(True)
        self.mode_group.buttonClicked.connect(self._on_mode_changed)
        self._style_mode_buttons()

        panel_layout.addSpacing(8)
        # 分割线
        sep1 = QFrame()
        # 文件操作：切换底图
        panel_layout.addWidget(QLabel('文件：'))
        self.btn_switch = QPushButton('切换底图')
        self.btn_switch.setMinimumHeight(32)
        self.btn_switch.clicked.connect(self._switch_image)
        panel_layout.addWidget(self.btn_switch)

        panel_layout.addSpacing(8)
        sep1 = QFrame()
        sep1.setFrameShape(QFrame.HLine)
        panel_layout.addWidget(sep1)

        # 操作按钮
        panel_layout.addWidget(QLabel('操作：'))
        self.btn_close = QPushButton('闭合当前区域')
        self.btn_close.setMinimumHeight(32)
        self.btn_close.clicked.connect(self._close_polygon)
        panel_layout.addWidget(self.btn_close)

        self.btn_undo = QPushButton('撤销')
        self.btn_undo.setMinimumHeight(32)
        self.btn_undo.clicked.connect(self._undo)
        panel_layout.addWidget(self.btn_undo)

        self.btn_clear = QPushButton('清空当前点')
        self.btn_clear.setMinimumHeight(32)
        self.btn_clear.clicked.connect(self._clear_current)
        panel_layout.addWidget(self.btn_clear)

        panel_layout.addSpacing(8)
        sep2 = QFrame()
        sep2.setFrameShape(QFrame.HLine)
        panel_layout.addWidget(sep2)

        # 标签字体设置
        panel_layout.addWidget(QLabel('标签字体：'))
        font_row = QHBoxLayout()
        font_row.addWidget(QLabel('字号'))
        self.spin_fontsize = QSpinBox()
        self.spin_fontsize.setRange(6, 36)
        self.spin_fontsize.setValue(self.label_font_size)
        self.spin_fontsize.valueChanged.connect(self._on_font_changed)
        font_row.addWidget(self.spin_fontsize)
        font_row.addWidget(QLabel('颜色'))
        self.btn_color = QPushButton('■')
        self.btn_color.setFixedWidth(40)
        self._update_color_button()
        self.btn_color.clicked.connect(self._pick_color)
        font_row.addWidget(self.btn_color)
        font_row_container = QWidget()
        font_row_container.setLayout(font_row)
        panel_layout.addWidget(font_row_container)

        panel_layout.addSpacing(6)
        sep_font = QFrame()
        sep_font.setFrameShape(QFrame.HLine)
        panel_layout.addWidget(sep_font)

        # 顶点吸附开关
        self.chk_snap = QCheckBox('顶点吸附（消除区域缝隙）')
        self.chk_snap.setChecked(self.snap_enabled)
        self.chk_snap.stateChanged.connect(self._on_snap_toggled)
        panel_layout.addWidget(self.chk_snap)

        # 显示开关：分段 / 断面 / 测距
        self.chk_show_seg = QCheckBox('显示分段')
        self.chk_show_seg.setChecked(True)
        self.chk_show_seg.stateChanged.connect(self._on_show_changed)
        panel_layout.addWidget(self.chk_show_seg)
        self.chk_show_cross = QCheckBox('显示断面')
        self.chk_show_cross.setChecked(True)
        self.chk_show_cross.stateChanged.connect(self._on_show_changed)
        panel_layout.addWidget(self.chk_show_cross)
        self.chk_show_measure = QCheckBox('显示距离')
        self.chk_show_measure.setChecked(True)
        self.chk_show_measure.stateChanged.connect(self._on_show_changed)
        panel_layout.addWidget(self.chk_show_measure)

        panel_layout.addSpacing(6)
        sep_keep = QFrame()
        sep_keep.setFrameShape(QFrame.HLine)
        panel_layout.addWidget(sep_keep)

        # 显示区域（导出时保留的画面范围）
        panel_layout.addWidget(QLabel('显示区域（导出保留）：'))
        self.chk_keep_mask = QCheckBox('预览：区域外变暗')
        self.chk_keep_mask.setChecked(self.keep_preview_mask)
        self.chk_keep_mask.stateChanged.connect(self._on_keep_changed)
        panel_layout.addWidget(self.chk_keep_mask)
        self.chk_keep_white = QCheckBox('导出：区域外留白')
        self.chk_keep_white.setChecked(self.keep_export_white)
        self.chk_keep_white.stateChanged.connect(self._on_keep_changed)
        panel_layout.addWidget(self.chk_keep_white)
        keep_row = QHBoxLayout()
        keep_row.addWidget(QLabel('边距'))
        self.spin_keep_margin = QSpinBox()
        self.spin_keep_margin.setRange(0, 500)
        self.spin_keep_margin.setValue(self.keep_margin)
        self.spin_keep_margin.setSuffix(' px')
        self.spin_keep_margin.setFixedWidth(92)
        self.spin_keep_margin.valueChanged.connect(self._on_keep_changed)
        keep_row.addWidget(self.spin_keep_margin)
        keep_row.addStretch(1)
        keep_row_container = QWidget()
        keep_row_container.setLayout(keep_row)
        panel_layout.addWidget(keep_row_container)
        self.btn_keep_clear = QPushButton('清空显示区域')
        self.btn_keep_clear.setMinimumHeight(28)
        self.btn_keep_clear.clicked.connect(self._clear_keep_regions)
        panel_layout.addWidget(self.btn_keep_clear)

        panel_layout.addSpacing(6)
        sep_snap = QFrame()
        sep_snap.setFrameShape(QFrame.HLine)
        panel_layout.addWidget(sep_snap)

        # 区域列表
        panel_layout.addWidget(QLabel('已画区域（双击改名）：'))
        self.list_widget = QListWidget()
        self.list_widget.itemClicked.connect(self._on_region_selected)
        self.list_widget.itemDoubleClicked.connect(self._rename_region)
        panel_layout.addWidget(self.list_widget, 1)

        panel_layout.addSpacing(8)
        sep3 = QFrame()
        sep3.setFrameShape(QFrame.HLine)
        panel_layout.addWidget(sep3)

        # 保存/退出
        self.btn_save = QPushButton('保存 JSON 并退出')
        self.btn_save.setMinimumHeight(40)
        self.btn_save.setStyleSheet('QPushButton{background-color:#4CAF50;color:white;font-weight:bold;font-size:13px;border-radius:4px;}')
        self.btn_save.clicked.connect(self._save_and_exit)
        panel_layout.addWidget(self.btn_save)

        splitter.addWidget(panel)
        splitter.setSizes([1100, 260])

        # 状态栏
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage('就绪。模式：画区域。左键加点，右键撤销。')

    def _style_mode_buttons(self):
        """选中模式按钮高亮"""
        style_checked = ('QPushButton{background-color:#2196F3;color:white;'
                         'font-weight:bold;border-radius:4px;}')
        style_normal = ('QPushButton{background-color:#f0f0f0;color:#333;'
                        'border-radius:4px;}')
        for btn in [self.btn_polygon, self.btn_measure, self.btn_note, self.btn_cross,
                    self.btn_keep]:
            if btn.isChecked():
                btn.setStyleSheet(style_checked)
                txt = btn.text().replace('  ', '▶ ')
                if not txt.startswith('▶'):
                    btn.setText('▶ ' + btn.text().lstrip('▶ '))
            else:
                btn.setStyleSheet(style_normal)
                btn.setText(btn.text().replace('▶ ', ''))

    # ── 标签字体设置 ──
    def _update_color_button(self):
        """根据当前颜色更新颜色按钮的背景色"""
        c = self.label_color
        self.btn_color.setStyleSheet(
            f'QPushButton{{background-color:{c.name()};color:{c.name()};'
            f'border:1px solid #999;border-radius:3px;}}')

    def _on_font_changed(self, size):
        """字号变化时重画所有标签（区域标注 + 测距文字）"""
        self.label_font_size = size
        self._redraw_polygons()
        self._redraw_measurements()

    def _pick_color(self):
        """弹颜色对话框选色"""
        c = QColorDialog.getColor(self.label_color, self, '选择标签颜色')
        if c.isValid():
            self.label_color = c
            self._update_color_button()
            self._redraw_polygons()

    # ── 顶点吸附 ──
    def _on_snap_toggled(self, state):
        self.snap_enabled = bool(state)
        self.status.showMessage(
            f'顶点吸附: {"开启" if self.snap_enabled else "关闭"}')

    def _on_show_changed(self):
        """显示开关变化：按勾选状态重画分段/断面/测距"""
        # 清空三类图元
        for lst_name in ('_poly_items', '_cross_items', '_measure_items'):
            self._clear_items(getattr(self, lst_name, []))
        if self.chk_show_seg.isChecked():
            self._redraw_polygons()
        if self.chk_show_cross.isChecked():
            self._redraw_cross_sections()
        if self.chk_show_measure.isChecked():
            self._redraw_measurements()

    def _find_snap_point(self, pt):
        """
        查找吸附目标：在阈值内最近的已有顶点。
        搜索范围：所有已完成区域的顶点 + 当前正在画的点。
        返回吸附到的 (x,y) 或 None。
        """
        if not self.snap_enabled:
            return None
        candidates = []
        for seg in self.completed:
            for v in seg['vertices_pix']:
                candidates.append((v[0], v[1]))
        for v in self.current_points[:-1]:   # 不含刚加的最后一个
            candidates.append((v[0], v[1]))
        if not candidates:
            return None
        x, y = pt
        best = None
        best_dist = self.snap_threshold
        for (cx, cy) in candidates:
            d = float(np.hypot(cx - x, cy - y))
            if d < best_dist:
                best_dist = d
                best = (cx, cy)
        return best

    def _load_image_to_scene(self):
        self.pixmap_item = self.scene.addPixmap(self.qpixmap)
        self.scene.setSceneRect(0, 0, self.img_w, self.img_h)
        self.view.fitInView(self.pixmap_item, Qt.KeepAspectRatio)

    # ── 坐标换算 ──
    def _pix_to_m_pt(self, pt_pix):
        """单点 (x_pix, y_pix) → (x_m, y_m)

        x 方向：有标定文件时用三段比例尺；没有标定文件时，优先用从轨迹 CSV 拟合的
        x_pix→x_m 线性换算（与轨迹数据同一坐标系）。仅当两者都没有才退回 fallback——
        fallback（283/3840）常比实际大 20% 以上，会把 JSON 的米制坐标放大。
        y 方向用从轨迹数据拟合的线性换算（若可用），否则按图片高度比例。"""
        if self._x_slope is not None and not self.regions:
            x_m = self._x_slope * pt_pix[0] + self._x_intercept
        else:
            x_m = pix_to_m(pt_pix[0], self.regions, self.fallback)
        # y 换算：优先用从轨迹拟合的系数
        if self._y_slope is not None:
            y_m = self._y_slope * pt_pix[1] + self._y_intercept
        else:
            # 退化：按图片高度均分到 0~road_width_m
            y_m = (pt_pix[1] / self.img_h) * IMG_ROAD_WIDTH_M * (self.img_h / max(1, int(self.road_bottom*self.img_h) - int(self.road_top*self.img_h)))
        return [round(float(x_m), 2), round(float(y_m), 2)]

    def _calibrate_y_from_track(self, base_dir, base_name):
        """从同目录的 *_with_accel.csv 或 *_masked_tracked.csv 拟合 x/y 的像素→米换算。
        成功设置 self._x_slope/_x_intercept 与 self._y_slope/_y_intercept，失败保持 None。"""
        import glob
        self._x_slope = None
        self._x_intercept = 0.0
        self._y_slope = None
        self._y_intercept = 0.0
        for pat in [f'{base_name}_with_accel.csv', f'{base_name}_masked_tracked.csv']:
            files = glob.glob(os.path.join(base_dir, '**', pat), recursive=True)
            if not files:
                continue
            try:
                import pandas as pd
                df = pd.read_csv(files[0], nrows=5000)
                ok = False
                if 'y-axis position(pix)' in df.columns and 'y-axis position(m)' in df.columns:
                    A = np.polyfit(df['y-axis position(pix)'].values,
                                   df['y-axis position(m)'].values, 1)
                    self._y_slope = float(A[0])
                    self._y_intercept = float(A[1])
                    print(f'  ✓ y换算标定: y_m = {self._y_slope:.5f} * y_pix + {self._y_intercept:.3f}')
                    ok = True
                if 'x-axis position(pix)' in df.columns and 'x-axis position(m)' in df.columns:
                    B = np.polyfit(df['x-axis position(pix)'].values,
                                   df['x-axis position(m)'].values, 1)
                    self._x_slope = float(B[0])
                    self._x_intercept = float(B[1])
                    print(f'  ✓ x换算标定: x_m = {self._x_slope:.5f} * x_pix + {self._x_intercept:.2f}')
                    ok = True
                if ok:
                    return True
            except Exception as e:
                print(f'  y标定失败: {e}')
        return False

    def _load_initial_data(self):
        """从 _initial_data 加载已有的分段/断面/测量，并在场景中显示"""
        if not self._initial_data:
            return
        # 加载分段
        for seg in self._initial_data.get('segments', []):
            # 确保必要字段存在
            if 'vertices_pix' in seg and 'vertices_m' in seg:
                if 'length_m' not in seg:
                    seg['length_m'] = compute_segment_length_m(seg['vertices_m'])
                if 'note' not in seg:
                    seg['note'] = ''
                self.completed.append(seg)
        # 加载断面
        for cs in self._initial_data.get('cross_sections', []):
            if 'p1_pix' in cs:   # 新版两点格式
                self.cross_sections.append(cs)
            elif 'x_pix' in cs:  # 旧版单点格式（兼容）
                self.cross_sections.append({
                    'name': cs.get('name', '断面'),
                    'p1_pix': [cs['x_pix'], self.road_top * self.img_h],
                    'p2_pix': [cs['x_pix'], self.road_bottom * self.img_h],
                    'p1_m': self._pix_to_m_pt((cs['x_pix'], self.road_top * self.img_h)),
                    'p2_m': self._pix_to_m_pt((cs['x_pix'], self.road_bottom * self.img_h)),
                    'x_m': cs.get('x_m', 0),
                })
        # 加载测量
        for ms in self._initial_data.get('measurements', []):
            self.measurements.append(ms)
        # 加载显示区域（导出保留范围）
        for kr in self._initial_data.get('display_regions', []) or []:
            if 'vertices_pix' in kr:
                self.keep_regions.append(kr)
        if self._initial_data.get('display_margin_px') is not None:
            self.keep_margin = int(self._initial_data['display_margin_px'])
            if hasattr(self, 'spin_keep_margin'):
                self.spin_keep_margin.setValue(self.keep_margin)
        # 刷新显示
        if self.completed:
            self._redraw_polygons()
            self._refresh_list()
        if self.cross_sections:
            self._redraw_cross_sections()
        if self.measurements:
            self._redraw_measurements()
        if self.keep_regions:
            self._redraw_keep_regions()
        msg = (f'已加载: {len(self.completed)}段, {len(self.cross_sections)}断面, '
               f'{len(self.measurements)}测量, {len(self.keep_regions)}块显示区域')
        if hasattr(self, 'status'):
            self.status.showMessage(msg)
        print(f'  {msg}')

    def _scale_at(self, x_pix):
        """取 x_pix 处的比例尺（无标定文件时用轨迹拟合的 x 斜率）"""
        if self.regions:
            for (x0, x1, s) in self.regions:
                if x0 <= x_pix < x1:
                    return s
        if self._x_slope is not None:
            return abs(self._x_slope)
        return self.fallback

    # ── 模式切换 ──
    def _on_mode_changed(self, btn):
        btn_id = self.mode_group.id(btn)
        self.mode = ['polygon', 'measure', 'note', 'cross_section', 'keep'][btn_id]
        self._style_mode_buttons()
        # 切模式时清掉当前进行中的点
        self._clear_current()
        tips = {
            'polygon': '模式：画区域。左键加点，右键撤销。点"闭合当前区域"或按 Enter 完成。',
            'measure': '模式：测距。左键点两个点测直线距离，右键撤销。',
            'note': '模式：备注。左键点击已画好的区域内部，弹框输入备注。',
            'cross_section': '模式：断面。左键点两点连一条线作为断面，最多2条。右键撤销。',
            'keep': '模式：显示区域。圈出导出时要保留的画面（可画多块），'
                    'Enter 闭合。不画则导出整幅图。',
        }
        self.status.showMessage(tips[self.mode])

    # ── 点击处理 ──
    def _on_click(self, x, y, button):
        if not (0 <= x <= self.img_w and 0 <= y <= self.img_h):
            return

        if button == Qt.LeftButton:
            if self.mode in ('polygon', 'keep'):
                # 吸附：先查阈值内最近的已有顶点
                snap = self._find_snap_point((x, y))
                if snap is not None:
                    x, y = snap
                    snap_hint = f' [吸附到 {x:.0f},{y:.0f}]'
                else:
                    snap_hint = ''
                x_m = pix_to_m(x, self.regions, self.fallback)
                self.current_points.append((x, y))
                if self.mode == 'keep':
                    self.status.showMessage(
                        f'显示区域已 {len(self.current_points)} 点 | '
                        f'pix=({x:.0f},{y:.0f}) x_m={x_m:.1f}{snap_hint} | Enter 闭合')
                else:
                    self.status.showMessage(
                        f'已 {len(self.current_points)} 点 | '
                        f'pix=({x:.0f},{y:.0f}) x_m={x_m:.1f}{snap_hint} | Enter 闭合')
                self._redraw_temp()
            elif self.mode == 'measure':
                # 测距也支持吸附（可选）
                snap = self._find_snap_point((x, y))
                if snap is not None:
                    x, y = snap
                self._do_measure((x, y))
            elif self.mode == 'note':
                self._add_note((x, y))
            elif self.mode == 'cross_section':
                self._add_cross_section(x, y)
        elif button == Qt.RightButton:
            self._undo()

    def _do_measure(self, pt):
        self.measure_points.append(pt)
        x_m = pix_to_m(pt[0], self.regions, self.fallback)
        if len(self.measure_points) == 1:
            self.status.showMessage(f'◇ M1: pix=({pt[0]:.0f},{pt[1]:.0f}) x_m={x_m:.1f} | 移动鼠标看距离，左键确认')
            self._redraw_temp()
        elif len(self.measure_points) == 2:
            p1, p2 = self.measure_points
            d_pix = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            mid_x = (p1[0] + p2[0]) / 2
            d_m = d_pix * self._scale_at(mid_x)
            self.measurements.append({
                'p1': [float(p1[0]), float(p1[1])],
                'p2': [float(p2[0]), float(p2[1])],
                'dist_m': round(d_m, 2),
                'dist_pix': round(d_pix, 1),
            })
            self.measure_points.clear()
            self.status.showMessage(f'✓ 测量: {d_m:.2f} m ({d_pix:.0f} px)')
            self._redraw_temp()
            self._redraw_measurements()

    def _add_note(self, pt):
        idx = self._find_region_at(pt)
        if idx is None:
            self.status.showMessage('未点中任何区域（请点击填充区域内部）')
            return
        seg = self.completed[idx]
        old = seg.get('note', '')
        note, ok = QInputDialog.getText(
            self, '添加备注',
            f"区域 #{idx+1} '{seg.get('name','')}'  (区段长 {seg['length_m']:.1f}m)\n输入备注（留空清除）:",
            text=old)
        if ok:
            seg['note'] = note.strip()
            self._refresh_list()
            self._redraw_polygons()
            self.status.showMessage(f'区域 #{idx+1} 备注已更新' if note.strip() else f'区域 #{idx+1} 备注已清除')

    def _add_cross_section(self, x, y):
        """断面模式：点两个点连一条线作为断面。最多2条。
        第1次点击：缓存点1；第2次点击：连成断面，弹框命名。"""
        if len(self.cross_sections) >= 3 and self._cross_pending is None:
            self.status.showMessage('⚠ 断面最多3条，右键可撤销已有的')
            return
        if self._cross_pending is None:
            # 第一个点
            self._cross_pending = (x, y)
            self.status.showMessage(
                f'断面第1点 ({x:.0f},{y:.0f})，再点第二个点连线')
            # 画第一个点的临时标记
            self._redraw_cross_sections()
            m = self.scene.addEllipse(x - 5, y - 5, 10, 10,
                                      QPen(QColor(0, 180, 0), 2),
                                      QBrush(QColor(0, 180, 0)))
            self._cross_items.append(m)
        else:
            # 第二个点：连成断面
            p1 = self._cross_pending
            p2 = (x, y)
            self._cross_pending = None
            p1_m = self._pix_to_m_pt(p1)
            p2_m = self._pix_to_m_pt(p2)
            # 取两点 x 的中值作为断面代表 x（用于断面分析）
            x_m_avg = (p1_m[0] + p2_m[0]) / 2
            default_name = ['鼻端断面', '汇入核心断面', '汇入后断面'][len(self.cross_sections)] if len(self.cross_sections) < 3 else f'断面{len(self.cross_sections)+1}'
            name, ok = QInputDialog.getText(
                self, '断面命名',
                f'断面 #{len(self.cross_sections)+1}\n'
                f'P1=({p1[0]:.0f},{p1[1]:.0f}) P2=({p2[0]:.0f},{p2[1]:.0f})\n'
                f'x_m≈{x_m_avg:.1f}\n输入断面名称:',
                text=default_name)
            if not (ok and name.strip()):
                self._redraw_cross_sections()
                return
            self.cross_sections.append({
                'name': name.strip(),
                'p1_pix': [round(float(p1[0]), 1), round(float(p1[1]), 1)],
                'p2_pix': [round(float(p2[0]), 1), round(float(p2[1]), 1)],
                'p1_m': p1_m,
                'p2_m': p2_m,
                'x_m': round(float(x_m_avg), 2),   # 代表 x（向后兼容）
            })
            self._redraw_cross_sections()
            self.status.showMessage(
                f'✓ 断面 #{len(self.cross_sections)} "{name.strip()}" (x_m≈{x_m_avg:.1f})')

    def _redraw_cross_sections(self):
        """重画所有断面（绿色连线+端点+顶部标签）"""
        for it in list(getattr(self, '_cross_items', [])):
            try:
                self.scene.removeItem(it)
            except Exception:
                pass
        self._cross_items = []
        for i, cs in enumerate(self.cross_sections):
            p1 = cs['p1_pix']
            p2 = cs['p2_pix']
            # 绿色连线
            line = self.scene.addLine(p1[0], p1[1], p2[0], p2[1],
                                      QPen(QColor(0, 180, 0), 2.5))
            self._cross_items.append(line)
            # 两端点
            for px, py in [p1, p2]:
                ep = self.scene.addEllipse(px - 5, py - 5, 10, 10,
                                           QPen(QColor(0, 180, 0), 2),
                                           QBrush(QColor(0, 180, 0)))
                self._cross_items.append(ep)
            # 顶部标签（取中点上方）
            cx, cy = (p1[0] + p2[0]) / 2, min(p1[1], p2[1])
            txt = self.scene.addText(
                f'━ {cs["name"]}\nx≈{cs["x_m"]:.1f}m',
                QFont('SimHei', 9, QFont.Bold))
            txt.setDefaultTextColor(QColor(0, 140, 0))
            txt.setPos(cx - 40, cy - 50)
            self._cross_items.append(txt)

    def _find_region_at(self, pt):
        """射线法判断点在哪个多边形内，返回索引或 None"""
        x, y = pt
        for idx in range(len(self.completed) - 1, -1, -1):
            verts = self.completed[idx]['vertices_pix']
            n = len(verts)
            inside = False
            j = n - 1
            for i in range(n):
                xi, yi = verts[i]
                xj, yj = verts[j]
                if ((yi > y) != (yj > y)) and \
                   (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                    inside = not inside
                j = i
            if inside:
                return idx
        return None

    # ── 撤销/清空 ──
    def _undo(self):
        # 断面模式：先撤销 pending 点，再撤销完成的断面
        if self.mode == 'cross_section':
            if self._cross_pending is not None:
                self._cross_pending = None
                self.status.showMessage('撤销断面第1点')
                self._redraw_cross_sections()
                return
            elif self.cross_sections:
                cs = self.cross_sections.pop()
                self.status.showMessage(f'撤销断面 "{cs["name"]}"')
                self._redraw_cross_sections()
                return
            return
        if self.mode == 'keep':
            if self.current_points:
                self.current_points.pop()
                self.status.showMessage('撤销显示区域点')
            elif self.keep_regions:
                self.keep_regions.pop()
                self.status.showMessage(f'撤销最后一块显示区域（剩 {len(self.keep_regions)} 块）')
                self._redraw_keep_regions()
            self._redraw_temp()
            return
        if self.mode == 'measure' and self.measure_points:
            self.measure_points.pop()
            self.status.showMessage('撤销测量点')
        elif self.current_points:
            self.current_points.pop()
            self.status.showMessage('撤销区域点')
        elif self.measurements:
            ms = self.measurements.pop()
            self.status.showMessage(f'撤销测量 ({ms["dist_m"]:.1f}m)')
            self._redraw_measurements()
        elif self.completed:
            self.completed.pop()
            self.status.showMessage('撤销最后一个区域')
            self._redraw_polygons()
            self._refresh_list()
        self._redraw_temp()

    def _clear_current(self):
        changed = False
        if self._cross_pending is not None:
            self._cross_pending = None
            self.status.showMessage('已清空断面第1点')
            self._redraw_cross_sections()
            changed = True
        if self.current_points:
            n = len(self.current_points)
            self.current_points.clear()
            self.status.showMessage(f'已清空 {n} 个区域点')
            changed = True
        if self.measure_points:
            self.measure_points.clear()
            self.status.showMessage('已清空测量点')
            changed = True
        if changed:
            self._redraw_temp()

    def _close_polygon(self):
        if self.mode not in ('polygon', 'keep'):
            return
        if len(self.current_points) < MIN_VERTICES:
            self.status.showMessage(
                f'⚠ 至少需要 {MIN_VERTICES} 个点（当前 {len(self.current_points)} 个）')
            return
        # 显示区域：只记范围，不需要命名
        if self.mode == 'keep':
            verts_pix = [list(p) for p in self.current_points]
            self.keep_regions.append({
                'vertices_pix': verts_pix,
                'vertices_m': [self._pix_to_m_pt(p) for p in self.current_points],
            })
            self.current_points.clear()
            self.status.showMessage(
                f'✓ 显示区域 #{len(self.keep_regions)} 已闭合'
                f'（共 {len(self.keep_regions)} 块，导出时保留）')
            self._redraw_temp()
            self._redraw_keep_regions()
            return
        verts_pix = [list(p) for p in self.current_points]
        verts_m = [self._pix_to_m_pt(p) for p in self.current_points]
        xs_m = [v[0] for v in verts_m]
        seg_length = compute_segment_length_m(verts_m)
        idx = len(self.completed)
        # 按 NCHRP 标准任务顺序：初始方向盘操纵 → 加速 → 间隙搜索 → 汇流操纵 → 汇入失败
        default_names = ['初始操纵段', '加速段', '间隙搜索段', '汇流操纵段', '汇入失败段']
        default_name = default_names[idx] if idx < len(default_names) else f'区域{idx+1}'
        # 立即弹框命名（PyQt 模态框不会卡住渲染）
        name, ok = QInputDialog.getText(
            self, '区域命名',
            f'区域 #{idx+1}  区段长 {seg_length:.1f}m  x覆盖{max(xs_m)-min(xs_m):.1f}m\n输入名称:',
            text=default_name)
        if ok and name.strip():
            nm = name.strip()
        else:
            nm = default_name
        self.completed.append({
            'name': nm,
            'vertices_pix': verts_pix,
            'vertices_m': verts_m,
            'x_min_m': round(float(min(xs_m)), 2),
            'x_max_m': round(float(max(xs_m)), 2),
            'x_span_m': round(float(max(xs_m) - min(xs_m)), 2),
            'length_m': round(float(seg_length), 2),
            'note': '',
        })
        self.current_points.clear()
        self.status.showMessage(f'✓ 区域 #{idx+1} "{nm}" 已闭合')
        self._redraw_temp()
        self._redraw_polygons()
        self._refresh_list()

    # ── 绘图 ──
    def _clear_items(self, items_list):
        for it in items_list:
            self.scene.removeItem(it)
        items_list.clear()

    def _redraw_keep_regions(self):
        """重画「显示区域」：亮色虚线框 + 区域外变暗预览（看得见导出时会保留哪块）"""
        self._clear_items(self._keep_items)
        if not self.keep_regions:
            return
        from PyQt5.QtGui import QPainterPath
        if self.keep_preview_mask:
            full = QPainterPath()
            full.addRect(QRectF(0, 0, self.img_w, self.img_h))
            keep = QPainterPath()
            for kr in self.keep_regions:
                keep.addPolygon(QPolygonF([QPointF(*p) for p in kr['vertices_pix']]))
            mask_item = self.scene.addPath(full.subtracted(keep), QPen(Qt.NoPen),
                                           QBrush(QColor(15, 15, 15, 110)))
            mask_item.setZValue(1.2)
            self._keep_items.append(mask_item)
        for kr in self.keep_regions:
            poly = QPolygonF([QPointF(*p) for p in kr['vertices_pix']])
            pen = QPen(QColor(255, 214, 0), 3, Qt.DashLine)
            item = self.scene.addPolygon(poly, pen, QBrush(Qt.NoBrush))
            item.setZValue(2.0)
            self._keep_items.append(item)
            for (px, py) in kr['vertices_pix']:
                v = self._screen_dot(px, py, QColor(255, 214, 0), r=10,
                                     ring=QColor(50, 50, 50))
                v.setZValue(2.0)
                self._keep_items.append(v)

    def _clear_keep_regions(self):
        if not self.keep_regions and not self.current_points:
            self.status.showMessage('（没有显示区域可清空）')
            return
        n = len(self.keep_regions)
        self.keep_regions.clear()
        if self.mode == 'keep':
            self.current_points.clear()
            self._redraw_temp()
        self._redraw_keep_regions()
        self.status.showMessage(f'已清空 {n} 块显示区域（导出恢复为整幅图）')

    def _on_keep_changed(self, *args):
        """显示区域相关的预览/导出开关变化"""
        self.keep_preview_mask = self.chk_keep_mask.isChecked()
        self.keep_export_white = self.chk_keep_white.isChecked()
        self.keep_margin = int(self.spin_keep_margin.value())
        self._redraw_keep_regions()
        if self.keep_regions:
            n = len(self.keep_regions)
            msg = f'显示区域 {n} 块 | 预览{"开" if self.keep_preview_mask else "关"}'
            msg += f' | 导出{"仅保留圈出画面（其余留白）" if self.keep_export_white else "裁剪到显示区域外接框"}'
            msg += f' | 边距 {self.keep_margin}px'
            self.status.showMessage(msg)

    def _redraw_temp(self):
        """重画临时图元：当前点+连线、测量预览"""
        self._clear_items(self._temp_items)
        # 画点预览连线
        if len(self.current_points) >= 2:
            pen = QPen(QColor(255, 0, 0, 180), 1.5, Qt.DashLine)
            # 画线段（非填充）
            from PyQt5.QtGui import QPainterPath
            path = QPainterPath()
            path.moveTo(*self.current_points[0])
            for p in self.current_points[1:]:
                path.lineTo(*p)
            if self._point_preview:
                path.lineTo(*self._point_preview)
            item = self.scene.addPath(path, pen)
            self._temp_items.append(item)
        # 当前点
        for i, (px, py) in enumerate(self.current_points):
            item = self._screen_dot(px, py, QColor(255, 0, 0), r=9,
                                    ring=QColor(255, 255, 255))
            self._temp_items.append(item)
            txt = self.scene.addText(f'P{i+1}', QFont('SimHei', 8))
            txt.setDefaultTextColor(QColor(255, 0, 0))
            txt.setPos(px + 8, py - 14)
            self._temp_items.append(txt)
        # 测量点
        for i, (px, py) in enumerate(self.measure_points):
            item = self._screen_dot(px, py, QColor(0, 0, 255), r=9,
                                    ring=QColor(255, 255, 255), diamond=True)
            self._temp_items.append(item)
        # 临时图元置于显示区域遮罩之上，保证正在画的点/线可见
        for it in self._temp_items:
            it.setZValue(3.0)

    def _redraw_polygons(self):
        """重画所有已完成区域"""
        self._clear_items(self._poly_items)
        for idx, seg in enumerate(self.completed):
            color_hex = SEG_COLORS[idx % len(SEG_COLORS)]
            qc = QColor(color_hex)
            fill = QColor(qc.red(), qc.green(), qc.blue(), 100)
            poly = QPolygonF([QPointF(*p) for p in seg['vertices_pix']])
            pen = QPen(QColor(255, 99, 71), 2)   # orangered
            item = self.scene.addPolygon(poly, pen, QBrush(fill))
            self._poly_items.append(item)
            # 顶点（屏幕尺寸恒定，缩放后仍看得见、方便吸附）
            for (px, py) in seg['vertices_pix']:
                v = self._screen_dot(px, py, QColor(255, 99, 71), r=6,
                                     ring=QColor(255, 255, 255))
                self._poly_items.append(v)
            # 标签（放在区域几何中心，字号/颜色由右栏控制）
            verts = seg['vertices_pix']
            cx = float(np.mean([v[0] for v in verts]))
            cy = float(np.mean([v[1] for v in verts]))
            label = (f"#{idx+1} {seg['name']}\n"
                     f"区段长 {abs(seg['x_max_m'] - seg['x_min_m']):.1f} m")
            if seg.get('note'):
                label += f"\n备注: {seg['note']}"
            txt = self.scene.addText(label, QFont('SimHei', self.label_font_size, QFont.Bold))
            txt.setDefaultTextColor(self.label_color)
            # 居中对齐：把文本中心对准 (cx, cy)
            br = txt.boundingRect()
            txt.setPos(cx - br.width() / 2, cy - br.height() / 2)
            self._poly_items.append(txt)

    def _redraw_measurements(self):
        """重画所有已完成测量"""
        self._clear_items(self._measure_items)
        for ms in self.measurements:
            p1, p2 = ms['p1'], ms['p2']
            pen = QPen(QColor(0, 0, 255), 2)
            line = self.scene.addLine(p1[0], p1[1], p2[0], p2[1], pen)
            self._measure_items.append(line)
            for (px, py) in [p1, p2]:
                d = self._screen_dot(px, py, QColor(0, 0, 255), r=8,
                                     ring=QColor(255, 255, 255), diamond=True)
                self._measure_items.append(d)
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 - 15
            fs = getattr(self, 'label_font_size', 9)
            txt = self.scene.addText(f"{ms['dist_m']:.2f} m", QFont('SimHei', fs, QFont.Bold))
            txt.setDefaultTextColor(QColor(0, 0, 255))
            txt.setPos(mx - 25, my)
            self._measure_items.append(txt)

    def _scene_ellipse(self, cx, cy, color, r, diamond=False):
        """在场景里画一个小圆点/菱形，返回 item（已加入场景）"""
        if diamond:
            poly = QPolygonF([QPointF(cx, cy - r), QPointF(cx + r, cy),
                              QPointF(cx, cy + r), QPointF(cx - r, cy)])
            item = self.scene.addPolygon(poly, QPen(color, 1.5), QBrush(color))
        else:
            item = self.scene.addEllipse(cx - r / 2, cy - r / 2, r, r,
                                         QPen(color, 1.5), QBrush(color))
        return item

    def _screen_dot(self, cx, cy, color, r=9, ring=None, diamond=False):
        """屏幕尺寸恒定的标记点：底图缩放到窗口里时也保持同样大小，不会再缩成一小粒
        （r 是屏幕像素半径；ring 给个描边色更醒目）"""
        if diamond:
            poly = QPolygonF([QPointF(0, -r), QPointF(r, 0),
                              QPointF(0, r), QPointF(-r, 0)])
            item = self.scene.addPolygon(poly, QPen(ring or color, 1.6), QBrush(color))
        else:
            item = self.scene.addEllipse(-r, -r, 2 * r, 2 * r,
                                         QPen(ring or color, 1.6), QBrush(color))
        item.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
        item.setPos(cx, cy)
        return item

    def _on_mouse_move(self, x, y):
        if not (0 <= x <= self.img_w and 0 <= y <= self.img_h):
            return
        x_m = pix_to_m(x, self.regions, self.fallback)
        # 吸附预览：如果靠近已有顶点，显示提示并把预览线连到吸附点
        snap = None
        if self.mode in ('polygon', 'measure', 'keep'):
            snap = self._find_snap_point((x, y))
        snap_hint = f' [吸附→{snap[0]:.0f},{snap[1]:.0f}]' if snap else ''
        # 更新预览线位置
        if self.mode in ('polygon', 'keep') and self.current_points:
            # 预览线连到吸附点（如果有）
            self._point_preview = snap if snap else (x, y)
            self._redraw_temp()
            tag = '显示区域' if self.mode == 'keep' else ''
            self.status.showMessage(
                f'{tag}已 {len(self.current_points)} 点 | '
                f'pix=({x:.0f},{y:.0f}) x_m={x_m:.1f}{snap_hint} | Enter 闭合')
            # 高亮吸附到的顶点
            if snap:
                h = self._screen_dot(snap[0], snap[1], QColor(0, 200, 0), r=12)
                hp = QPen(QColor(0, 200, 0), 3)
                h.setPen(hp)
                h.setZValue(3.0)
                self._temp_items.append(h)
        elif self.mode == 'measure' and self.measure_points:
            last = self.measure_points[-1]
            d_pix = float(np.hypot(x - last[0], y - last[1]))
            mid_x = (last[0] + x) / 2
            d_m = d_pix * self._scale_at(mid_x)
            self.status.showMessage(
                f'◇ 测距中: 当前 {d_m:.2f}m ({d_pix:.0f}px) | pix=({x:.0f},{y:.0f}) x_m={x_m:.1f}')
            self._point_preview = None
            # 重画测量预览
            self._redraw_temp()
            pen = QPen(QColor(0, 0, 255, 180), 1.5, Qt.DashLine)
            line = self.scene.addLine(last[0], last[1], x, y, pen)
            self._temp_items.append(line)
        elif self.mode == 'note':
            idx = self._find_region_at((x, y))
            hint = f' → 点击 "#{idx+1} {self.completed[idx]["name"]}"' if idx is not None else ''
            self.status.showMessage(
                f'备注模式 | pix=({x:.0f},{y:.0f}) x_m={x_m:.1f}{hint}')
        else:
            self.status.showMessage(
                f'pix=({x:.0f},{y:.0f}) x_m={x_m:.1f} | 模式:{self.mode} | '
                f'已完成{len(self.completed)}区域 {len(self.measurements)}测量')

    # ── 区域列表 ──
    def _refresh_list(self):
        self.list_widget.clear()
        for idx, seg in enumerate(self.completed):
            note_str = f' [{seg["note"]}]' if seg.get('note') else ''
            text = f'#{idx+1} {seg["name"]}  {seg["length_m"]:.1f}m{note_str}'
            self.list_widget.addItem(QListWidgetItem(text))

    def _on_region_selected(self, item):
        idx = self.list_widget.row(item)
        if 0 <= idx < len(self.completed):
            seg = self.completed[idx]
            self.status.showMessage(
                f'选中 #{idx+1} "{seg["name"]}" 区段长{seg["length_m"]}m '
                f'x∈[{seg["x_min_m"]},{seg["x_max_m"]}]m')

    def _rename_region(self, item):
        idx = self.list_widget.row(item)
        if 0 <= idx < len(self.completed):
            seg = self.completed[idx]
            name, ok = QInputDialog.getText(
                self, '重命名', f'区域 #{idx+1} 新名称:', text=seg['name'])
            if ok and name.strip():
                seg['name'] = name.strip()
                self._refresh_list()
                self._redraw_polygons()

    # ── 保存 ──
    def _switch_image(self):
        """切换底图：先问是否保存（是=保存，否=不保存），随后一律进入选图"""
        if self.completed or self.measurements or self.cross_sections or self.keep_regions:
            ret = QMessageBox.question(
                self, '切换底图',
                '切换前是否保存当前标注？\n\n'
                '「是」保存后切换　　「否」不保存直接切换',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if ret == QMessageBox.Yes:
                if self._save_and_exit(close=False) is False:
                    return          # 保存失败/未选路径 → 中止切换，留在当前窗口
        path, _ = QFileDialog.getOpenFileName(
            self, '选择新的底图',
            os.path.dirname(self.img_path) or _here,
            '图片 (*.png *.jpg *.jpeg);;所有文件 (*)')
        if not path:
            return                  # 取消选图 → 留在当前窗口
        try:
            win = build_window(path, ask_load=True)
        except Exception as e:
            QMessageBox.critical(self, '切换失败', f'打开新底图时出错：\n{e}')
            return
        win.show()
        self.close()

    def _save_and_exit(self, close=True):
        # 没有任何区域，但有测量/断面/显示区域 → 也允许保存（只存测距）
        has_any = self.completed or self.measurements or self.cross_sections or self.keep_regions
        if not has_any:
            ret = QMessageBox.question(self, '确认', '没有区域也没有测量，确定退出不保存？')
            if ret == QMessageBox.Yes:
                self.close()
            return
        # 统一命名/备注（再过一遍，确认名称和备注）
        out_data = {
            'image': os.path.basename(self.img_path),
            'image_path': self.img_path,
            'image_width': self.img_w,
            'image_height': self.img_h,
            'calibration_file': None,
            'road_top_y_norm': round(float(self.road_top), 4),
            'road_bottom_y_norm': round(float(self.road_bottom), 4),
            'segments': self.completed,
            'measurements': self.measurements,
            'cross_sections': self.cross_sections,
            # 显示区域：导出标注图时保留的画面范围（空 = 保留整幅）
            'display_regions': self.keep_regions,
            'display_margin_px': int(self.keep_margin),
        }
        with open(self.out_path, 'w', encoding='utf-8') as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        # 导出标注图 PNG（用 PIL 重绘）
        self._export_png()
        print(f"\n✓ 已保存分段 JSON: {self.out_path}")
        print(f"  共 {len(self.completed)} 个区域:")
        for s in self.completed:
            note_str = f'  备注:{s["note"]}' if s.get('note') else ''
            print(f"    {s['name']:8s} 区段长 {s['length_m']:6.1f} m  "
                  f"x覆盖 {s['x_span_m']:5.1f} m  x∈[{s['x_min_m']}, {s['x_max_m']}]m{note_str}")
        if self.measurements:
            print(f"  共 {len(self.measurements)} 处测量:")
            for i, ms in enumerate(self.measurements):
                print(f"    测量#{i+1}: {ms['dist_m']:.2f} m ({ms['dist_pix']:.0f} px)")
        if self.keep_regions:
            bbox = self._keep_bbox()
            area = (f'，导出裁剪到 {int(bbox[2]-bbox[0])}x{int(bbox[3]-bbox[1])} px'
                    if bbox else '')
            print(f"  共 {len(self.keep_regions)} 块显示区域（边距 {self.keep_margin}px{area}）")
        if not close:
            self.print_saved_summary()
            return True
        QMessageBox.information(self, '完成',
                                f'已保存 {len(self.completed)} 个区域, '
                                f'{len(self.measurements)} 处测量到\n{self.out_path}')
        self.close()
        return True

    def print_saved_summary(self):
        print(f'  ✓ 已保存 {len(self.completed)} 段 / {len(self.measurements)} 测量'
              f' / {len(self.cross_sections)} 断面 → {self.out_path}')

    def _keep_bbox(self):
        """「显示区域」的并集外接框（像素，(x0, y0, x1, y1)），没画则返回 None"""
        if not self.keep_regions:
            return None
        xs, ys = [], []
        for kr in self.keep_regions:
            for px, py in kr.get('vertices_pix', []):
                xs.append(float(px))
                ys.append(float(py))
        if not xs:
            return None
        m = float(self.keep_margin or 0)
        x0, y0 = max(0.0, min(xs) - m), max(0.0, min(ys) - m)
        x1, y1 = min(float(self.img_w), max(xs) + m), min(float(self.img_h), max(ys) + m)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        return (x0, y0, x1, y1)

    def _export_png(self):
        """导出标注图（方案B：区段圈码 + 图下方信息带）。
        画了「显示区域」时先裁剪；勾了「区域外留白」则保留区之外涂白。"""
        from PIL import ImageDraw, ImageFont
        png_out = os.path.splitext(self.out_path)[0] + '.png'
        box = self._keep_bbox()
        img = PILImage.open(self.img_path).convert('RGBA')
        if box:
            img = img.crop((int(round(box[0])), int(round(box[1])),
                            int(round(box[2])), int(round(box[3]))))
        dx, dy = (box[0], box[1]) if box else (0.0, 0.0)
        W, H = img.size
        k = max(0.45, W / 3840.0)      # 画面标注字号/信息带随画面宽度缩放
        # 底部信息带字号按固定像素放大，不随画面宽度成比例增长：
        # 拼图目标宽 1800 px，图内标签约 36 px（比上一版 30 px 再大一号）。
        # 画面内的圈码、断面、量测仍用原比例尺 k，避免它们跟着变大。
        LABEL_BOOST = 1.8
        k_lab = k * LABEL_BOOST

        def F(size, bold=False):
            fp = 'C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc'
            try:
                return ImageFont.truetype(fp, max(12, int(size * k)))
            except Exception:
                try:
                    return ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',
                                              max(12, int(size * k)))
                except Exception:
                    return ImageFont.load_default()

        def Fb(size, bold=False):
            fp = 'C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc'
            try:
                return ImageFont.truetype(fp, max(12, int(size * k_lab)))
            except Exception:
                try:
                    return ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',
                                              max(12, int(size * k_lab)))
                except Exception:
                    return ImageFont.load_default()

        f_nm, f_len = Fb(54, True), Fb(54)
        f_xr, f_ax = F(42), F(42)
        f_num = F(46, True)

        # 裁剪后坐标
        polys = [[(p[0] - dx, p[1] - dy) for p in s['vertices_pix']]
                 for s in self.completed]
        overlay = PILImage.new('RGBA', (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # ① 区段填充 + 描边
        for idx, seg in enumerate(self.completed):
            qc = seg_palette_color(idx, seg['name'])
            draw.polygon(polys[idx], fill=(qc.red(), qc.green(), qc.blue(), 110),
                         outline=(qc.red(), qc.green(), qc.blue(), 255))

        # ② 内部分界：黑描边 + 白虚线
        for i in range(len(polys) - 1):
            se = shared_edge(polys[i], polys[i + 1])
            if not se:
                continue
            e = np.array(se[1]) - np.array(se[0])
            L = float(np.hypot(*e))
            if L < 1:
                continue
            e /= L
            q1 = tuple(np.array(se[0]) - e * 55 * k)
            q2 = tuple(np.array(se[1]) + e * 55 * k)
            draw_dashed(draw, q1, q2, (0, 0, 0, 170), width=max(4, int(8 * k)),
                        dash=int(22 * k), gap=int(15 * k))
            draw_dashed(draw, q1, q2, (255, 255, 255, 255), width=max(2, int(4 * k)),
                        dash=int(22 * k), gap=int(15 * k))

        # ③ 区段圈码（贴在色带中部）
        r = max(16, int(40 * k))
        for idx, seg in enumerate(self.completed):
            poly = polys[idx]
            xs = [p[0] for p in poly]
            cx = (min(xs) + max(xs)) / 2
            yt, yb = band_at(poly, cx, True), band_at(poly, cx, False)
            if yt is None or yb is None:
                continue
            cy = (yt + yb) / 2
            qc = seg_palette_color(idx, seg['name'])
            draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                         fill=(255, 255, 255, 240),
                         outline=(qc.red(), qc.green(), qc.blue(), 255),
                         width=max(3, int(9 * k)))
            t = str(idx + 1)
            bb = draw.textbbox((0, 0), t, font=f_num)
            draw.text((cx - (bb[2] - bb[0]) / 2, cy - (bb[3] - bb[1]) / 2 - bb[1]),
                      t, font=f_num, fill=(20, 20, 20, 255))

        # ④ 量测 / 断面（跟随右栏「显示距离」「显示断面」勾选状态）
        show_meas = (self.chk_show_measure.isChecked()
                     if getattr(self, 'chk_show_measure', None) is not None else True)
        show_cross = (self.chk_show_cross.isChecked()
                      if getattr(self, 'chk_show_cross', None) is not None else True)
        for ms in (self.measurements if show_meas else []):
            p1 = (ms['p1'][0] - dx, ms['p1'][1] - dy)
            p2 = (ms['p2'][0] - dx, ms['p2'][1] - dy)
            draw.line([p1, p2], fill=(0, 0, 255, 255), width=max(2, int(3 * k)))
            txt = f"{ms['dist_m']:.2f}m"
            bb = draw.textbbox((0, 0), txt, font=f_ax)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            # 标在线的偏左端（20% 处）上方，避免压住区段圈码
            left, right = (p1, p2) if p1[0] <= p2[0] else (p2, p1)
            mx = left[0] + 0.22 * (right[0] - left[0]) - tw / 2
            mx = min(max(mx, 10 * k), W - tw - 10 * k)     # 别被裁剪边界切掉
            my = left[1] + 0.22 * (right[1] - left[1]) - max(30, int(1.6 * r)) - th
            draw.rounded_rectangle([mx - 10 * k, my - 6 * k, mx + tw + 10 * k, my + th + 8 * k],
                                   radius=int(8 * k), fill=(255, 255, 255, 230))
            draw.text((mx, my), txt, fill=(0, 0, 255, 255), font=f_ax)
        for i_cs, cs in enumerate(self.cross_sections if show_cross else []):
            p1 = (cs['p1_pix'][0] - dx, cs['p1_pix'][1] - dy)
            p2 = (cs['p2_pix'][0] - dx, cs['p2_pix'][1] - dy)
            draw.line([p1, p2], fill=(0, 180, 0, 255), width=max(2, int(3 * k)))
            for px, py in [p1, p2]:
                rr = max(4, int(6 * k))
                draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(0, 180, 0, 255))
            # 多个断面挨得近时标签错层 + 白底，避免互相压住
            txt = "━ " + cs['name'] + "\nx≈%.1fm" % cs['x_m']
            bb = draw.textbbox((0, 0), txt, font=f_ax)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = (p1[0] + p2[0]) / 2 - tw / 2
            ty = min(p1[1], p2[1]) - int((70 + 105 * (i_cs % 3)) * k) - th
            draw.rounded_rectangle([tx - 8 * k, ty - 6 * k, tx + tw + 8 * k, ty + th + 8 * k],
                                   radius=int(8 * k), fill=(255, 255, 255, 215))
            draw.text((tx, ty), txt, fill=(0, 140, 0, 255), font=f_ax)

        merged = PILImage.alpha_composite(img, overlay)
        # 「区域外留白」：只保留圈出的画面
        if box and self.keep_export_white and self.keep_regions:
            msk = PILImage.new('L', merged.size, 0)
            md = ImageDraw.Draw(msk)
            for kr in self.keep_regions:
                md.polygon([(p[0] - dx, p[1] - dy) for p in kr['vertices_pix']], fill=255)
            white = PILImage.new('RGBA', merged.size, (255, 255, 255, 255))
            merged = PILImage.composite(merged, white, msk)

        # ⑤ 图下方信息带：比例条 + 段名/长度 + 区段范围虚线
        if not self.completed:
            merged.convert('RGB').save(png_out, 'PNG')
            print("✓ 已保存标注图: %s（无区段，信息带省略）" % png_out)
            return

        pad_text = int(10 * k_lab)          # 段名与长度两行之间
        gap_text_bar = int(36 * k_lab)      # 文字与虚线/色条的净空（指示线长度）
        range_off = int(8 * k_lab)          # 虚线距色条边缘的偏移
        row_gap = int(12 * k_lab)           # 多行标签的行距
        bar_h = max(12, int(60 * k_lab))
        name_h = getattr(f_nm, 'size', int(54 * k_lab))
        len_h = getattr(f_len, 'size', int(54 * k_lab))
        row_h = name_h + pad_text + len_h
        margin = max(8, 10 * k_lab)
        pad = max(14, int(24 * k_lab))

        def pastel(qc, a=0.55):
            """段色按 55% 叠白底——与 4.3(1) 堆叠柱（alpha=.55）观感一致"""
            return tuple(int(round(ch * a + 255 * (1 - a)))
                         for ch in (qc.red(), qc.green(), qc.blue()))

        # 标签块：区段名 + 长度（两行、块内居中）
        probe = ImageDraw.Draw(PILImage.new('RGB', (10, 10)))
        blocks = []
        for idx, seg in enumerate(self.completed):
            xs = [p[0] for p in polys[idx]]
            # 区段长取 x 跨度，与论文「各区段占 L」同一口径；旧的 length_m 是
            # 多边形对边平均，对 5 个以上顶点的条带会算短，不再用于标注
            span_m = abs(seg['x_max_m'] - seg['x_min_m'])
            lines = [("%d.%s" % (idx + 1, seg_en(seg['name'])), f_nm, (15, 15, 15)),
                     ("Length %.1f m" % span_m, f_len, (150, 40, 40))]
            ws = [probe.textbbox((0, 0), t, font=f)[2] for t, f, _ in lines]
            blocks.append({'idx': idx, 'cx': (min(xs) + max(xs)) / 2,
                           'x0': min(xs), 'x1': max(xs),
                           'w': max(ws), 'ws': ws, 'lines': lines})

        # 第 1、第 5 段放色条上方，其余放下方；同一侧字号放大后若一行放不下，
        # 自动分到下一行（行号 0 最靠近色条），避免长斜线互相压住。
        n_seg = len(self.completed)
        above_idx = {0, n_seg - 1} if n_seg > 1 else {0}
        groups = {'up': [b for b in blocks if b['idx'] in above_idx],
                  'dn': [b for b in blocks if b['idx'] not in above_idx]}
        inline = getattr(self, 'label_inline', False)
        for key in ('up', 'dn'):
            group = sorted(groups[key], key=lambda b: b['cx'])
            # inline：标签直接对准各自区段，不画指示线（区段够长的地点用）。
            # 先按不重叠的紧凑排列放好，再让每个标签向自己的区段中心“松弛”，
            # 把必要的偏移分摊给相邻标签；这样只差一点点的标签不会整条换到下一行。
            if inline:
                n = len(group)
                if not n:
                    groups[key] = []
                    continue
                total = sum(b['w'] for b in group) + pad * max(0, n - 1)
                avail = W - 2 * margin
                if total <= avail:
                    cursor = margin + (avail - total) / 2
                    for b in group:
                        b['left'] = cursor
                        b['row'] = 0
                        cursor += b['w'] + pad
                    # 整组先对准区段中心的平均值，避免整组偏到一侧
                    avg_seg = sum(b['cx'] for b in group) / n
                    avg_lab = sum(b['left'] + b['w'] / 2 for b in group) / n
                    for b in group:
                        b['left'] += avg_seg - avg_lab
                    left = min(b['left'] for b in group)
                    right = max(b['left'] + b['w'] for b in group)
                    if left < margin:
                        for b in group:
                            b['left'] += margin - left
                    elif right > W - margin:
                        for b in group:
                            b['left'] -= right - (W - margin)
                    # 向区段中心松弛，保持顺序和不重叠
                    for _ in range(60):
                        moved = False
                        for i, b in enumerate(group):
                            target = b['cx'] - b['w'] / 2
                            lo = (margin if i == 0 else
                                  group[i - 1]['left'] + group[i - 1]['w'] + pad)
                            hi = (W - margin - b['w'] if i == n - 1 else
                                  group[i + 1]['left'] - b['w'] - pad)
                            if lo > hi:
                                continue
                            new = min(max(target, lo), hi)
                            if abs(new - b['left']) > 0.5:
                                b['left'] += (new - b['left']) * 0.5
                                moved = True
                        if not moved:
                            break
                    for b in group:
                        b['left'] = min(max(b['left'], margin), W - margin - b['w'])
                    groups[key] = [group]
                else:
                    # 实在放不下：每个标签单独一行，仍保持横向对准
                    rows = []
                    for b in group:
                        b['left'] = min(max(b['cx'] - b['w'] / 2, margin),
                                        W - margin - b['w'])
                        b['row'] = len(rows)
                        rows.append([b])
                    groups[key] = rows
                continue
            # 只有两条标签（通常是首、末区段）时各自夹在左右边界内，保持贴近自己的区段；
            # 这样窄图上的长标签不会被整组推到一侧裁掉，指示线也短。
            if len(group) == 2:
                a, b = group
                a['left'] = min(max(a['cx'] - a['w'] / 2, margin), W - margin - a['w'])
                b['left'] = min(max(b['cx'] - b['w'] / 2, margin), W - margin - b['w'])
                if a['left'] + a['w'] + pad <= b['left']:
                    a['row'] = b['row'] = 0
                    groups[key] = [group]
                    continue
            cursor = -1e9
            for b in group:
                b['row'] = 0
                b['left'] = max(b['cx'] - b['w'] / 2, cursor + pad)
                cursor = b['left'] + b['w']
            # 整组在左右边界内处理：放得下就居中；自然位置跨得太开就压缩成紧凑排布，
            # 避免窄图（如 RML 2048 px）放大字号后一端被裁掉
            left = min((b['left'] for b in group), default=margin)
            right = max((b['left'] + b['w'] for b in group), default=W - margin)
            avail = W - 2 * margin
            if right - left <= avail:
                shift = margin + (avail - (right - left)) / 2 - left
                for b in group:
                    b['left'] += shift
            else:
                total = sum(b['w'] for b in group) + pad * max(0, len(group) - 1)
                cursor = margin + max(0.0, (avail - total) / 2)
                for b in group:
                    b['left'] = cursor
                    cursor += b['w'] + pad
            groups[key] = [group] if group else []

        up_rows, dn_rows = groups['up'], groups['dn']
        n_up, n_dn = len(up_rows), len(dn_rows)

        # 纵向排布：上方标签块 → 色条 → 下方标签块
        y_bar = H + gap_text_bar + n_up * row_h + max(0, n_up - 1) * row_gap + gap_text_bar
        y_name_dn0 = y_bar + bar_h + gap_text_bar
        if n_dn:
            last_bottom = y_name_dn0 + (n_dn - 1) * (row_h + row_gap) + row_h
            strip_h = (last_bottom + gap_text_bar) - H
        else:
            strip_h = (y_bar + bar_h + gap_text_bar) - H

        canvas = PILImage.new('RGB', (W, H + strip_h), (255, 255, 255))
        canvas.paste(merged.convert('RGB'), (0, 0))
        sd = ImageDraw.Draw(canvas)
        sd.line([(0, H), (W, H)], fill=(150, 150, 150), width=max(1, int(3 * k)))

        # 比例条
        for idx, seg in enumerate(self.completed):
            xs = [p[0] for p in polys[idx]]
            qc = seg_palette_color(idx, seg['name'])
            sd.rectangle([min(xs), y_bar, max(xs), y_bar + bar_h],
                         fill=pastel(qc), outline=(40, 40, 40), width=max(1, int(2 * k_lab)))

        # 区段范围虚线：在相邻区段交界处画纵向虚线，从色条向上接到航拍里该区段的顶边，
        # 使下方色条的分段位置与上方真实区段直接对齐。
        guide_col = (120, 120, 120)
        guide_w = max(3, int(5 * k_lab))
        guide_dash = max(6, int(10 * k_lab))
        guide_gap = max(4, int(7 * k_lab))
        bounds = []
        for i in range(len(polys) - 1):
            se = shared_edge(polys[i], polys[i + 1])
            if se:
                bx = (se[0][0] + se[1][0]) / 2
            else:
                bx = (max(p[0] for p in polys[i]) + min(p[0] for p in polys[i + 1])) / 2
            tops = [band_at(polys[i], bx, True), band_at(polys[i + 1], bx, True)]
            tops = [t for t in tops if t is not None]
            bounds.append((bx, min(tops) if tops else H))
        xs_all = [p[0] for poly in polys for p in poly]
        left_poly = min(polys, key=lambda poly: min(p[0] for p in poly))
        right_poly = max(polys, key=lambda poly: max(p[0] for p in poly))
        for bx, poly in ((min(xs_all), left_poly), (max(xs_all), right_poly)):
            t = band_at(poly, bx, True)
            bounds.append((bx, t if t is not None else H))
        for bx, yt in bounds:
            y0 = min(y_bar, yt - int(10 * k_lab))
            draw_dashed(sd, (bx, y_bar), (bx, y0), guide_col,
                        width=guide_w, dash=guide_dash, gap=guide_gap)

        w_ln = max(3, int(5 * k_lab))
        ah = max(9, int(9 * k_lab))             # 箭头尺寸
        for b in blocks:
            up = b['idx'] in above_idx
            r = b['row']
            if up:
                row_top = H + gap_text_bar + (n_up - 1 - r) * (row_h + row_gap)
            else:
                row_top = y_name_dn0 + r * (row_h + row_gap)
            y_n = row_top
            y_l = row_top + name_h + pad_text
            lx = max(b['left'], margin)
            # 白色底：纵向范围虚线从文字后面穿过时被遮住，保证标签可读
            bg_pad = int(8 * k_lab)
            block_h = name_h + pad_text + len_h
            sd.rectangle([lx - bg_pad, y_n - bg_pad,
                          lx + b['w'] + bg_pad, y_n + block_h + bg_pad],
                         fill=(255, 255, 255))
            for (txt, ft, col), wline, yy in zip(b['lines'], b['ws'], (y_n, y_l)):
                sd.text((lx + (b['w'] - wline) / 2, yy), txt, font=ft, fill=col)
            if not inline:
                # 指示线：先竖直离开标签块，再沿色条外沿水平走到区段中心，最后短竖线落到范围虚线。
                # 竖段落在标签与色条之间的净空里，不穿文字；水平段避开标签行，避免斜线交叉。
                x_from = lx + b['w'] / 2
                x_to = b['cx']
                elbow_off = int(16 * k_lab)
                if up:
                    y_from = y_l + len_h + int(2 * k_lab)
                    y_to = y_bar
                    y_elbow = y_to - elbow_off
                    sd.line([(x_from, y_from), (x_from, y_elbow)], fill=(25, 25, 25), width=w_ln)
                    sd.line([(x_from, y_elbow), (x_to, y_elbow)], fill=(25, 25, 25), width=w_ln)
                    sd.line([(x_to, y_elbow), (x_to, y_to)], fill=(25, 25, 25), width=w_ln)
                    sd.polygon([(x_to, y_to + ah),
                                (x_to - 0.55 * ah, y_to - 0.45 * ah),
                                (x_to + 0.55 * ah, y_to - 0.45 * ah)], fill=(25, 25, 25))
                else:
                    y_from = y_n - int(2 * k_lab)
                    y_to = y_bar + bar_h
                    y_elbow = y_to + elbow_off
                    sd.line([(x_from, y_from), (x_from, y_elbow)], fill=(25, 25, 25), width=w_ln)
                    sd.line([(x_from, y_elbow), (x_to, y_elbow)], fill=(25, 25, 25), width=w_ln)
                    sd.line([(x_to, y_elbow), (x_to, y_to)], fill=(25, 25, 25), width=w_ln)
                    sd.polygon([(x_to, y_to - ah),
                                (x_to - 0.55 * ah, y_to + 0.45 * ah),
                                (x_to + 0.55 * ah, y_to + 0.45 * ah)], fill=(25, 25, 25))
    

        canvas.save(png_out, 'PNG')
        note = ''
        if box:
            note = ("（已按显示区域裁剪为 %dx%d px%s）" %
                    (W, H, "，区域外留白" if self.keep_export_white else ""))
        print("✓ 已保存标注图: %s%s + 信息带 %dx%d" % (png_out, note, W, strip_h))


_WINDOWS = []   # 保持窗口引用，避免被垃圾回收


def build_window(img_path, ask_load=True):
    """按图片路径创建标注窗口：
    自动查找同目录的标定文件（<图片名>_calibration_results.txt，找不到则用目录下任意一份），
    并自动匹配同名的 <图片名>_分段.json 作为初始数据。
    """
    base_dir = os.path.dirname(img_path)
    base_name = os.path.splitext(os.path.basename(img_path))[0]

    calib_txt = os.path.join(base_dir, f'{base_name}_calibration_results.txt')
    if not os.path.exists(calib_txt):
        for f in os.listdir(base_dir):
            if f.endswith('_calibration_results.txt'):
                calib_txt = os.path.join(base_dir, f)
                break
    regions = parse_calibration(calib_txt)
    fallback = regions[0][2] if regions else 283.0 / 3840
    road_top, road_bottom = parse_mask_csv(os.path.join(base_dir, f'{base_name}_掩码参数.csv'))
    print(f'标定: {"已加载（分区比例尺）" if regions else "未找到，使用默认比例尺"} | '
          f'道路y: {road_top:.3f}-{road_bottom:.3f}')

    # 匹配分段 JSON：优先同名，其次同目录下任意 *_分段.json（排除测距用的副本）
    exact = os.path.join(base_dir, f'{base_name}_分段.json')
    if os.path.exists(exact):
        cands = [exact]
    else:
        cands = [os.path.join(base_dir, f) for f in sorted(os.listdir(base_dir))
                 if f.endswith('.json') and '分段' in f and '测距' not in f]
    seg_json = None
    if len(cands) == 1:
        seg_json = cands[0]
    elif len(cands) > 1:
        if ask_load:
            items = '\n'.join(os.path.basename(c) for c in cands[:8])
            r = QMessageBox.question(
                None, '选择分段文件',
                f'同目录下有多个分段文件，是否加载第一个？\n\n{items}')
            seg_json = cands[0] if r == QMessageBox.Yes else None
        else:
            seg_json = cands[0]

    initial = None
    if seg_json and os.path.exists(seg_json):
        try:
            with open(seg_json, 'r', encoding='utf-8') as f:
                initial = json.load(f)
            print(f'  ✓ 已加载分段: {os.path.basename(seg_json)}'
                  f'（{len(initial.get("segments", []))} 段、'
                  f'{len(initial.get("cross_sections", []))} 断面）')
        except Exception as e:
            print(f'  加载分段失败: {e}')

    out_path = seg_json or os.path.join(base_dir, f'{base_name}_分段.json')
    win = AnnotationWindow(img_path, regions, road_top, road_bottom, fallback, out_path,
                           initial_data=initial)
    _WINDOWS.append(win)
    return win


def main():
    app = QApplication(sys.argv)

    # 选图
    img_path, _ = QFileDialog.getOpenFileName(
        None, '选择道路俯视图',
        _here,
        '图片 (*.png *.jpg *.jpeg);;所有文件 (*)')
    if not img_path:
        print('未选择图片，退出。'); return

    base_dir = os.path.dirname(img_path)
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    calib_txt = os.path.join(base_dir, f'{base_name}_calibration_results.txt')
    mask_csv = os.path.join(base_dir, f'{base_name}_掩码参数.csv')
    if not os.path.exists(calib_txt):
        for f in os.listdir(base_dir):
            if f.endswith('_calibration_results.txt'):
                calib_txt = os.path.join(base_dir, f); break

    regions = parse_calibration(calib_txt)
    fallback = regions[0][2] if regions else 283.0 / 3840
    road_top, road_bottom = parse_mask_csv(mask_csv)
    print(f'标定: {"已加载" if regions else "线性近似"} | '
          f'道路y: {road_top:.3f}-{road_bottom:.3f}')

    # 选保存路径
    out_path, _ = QFileDialog.getSaveFileName(
        None, '保存分段 JSON 到...',
        os.path.join(base_dir, f'{base_name}_分段.json'),
        'JSON (*.json)')
    if not out_path:
        print('未选择保存路径，退出。'); return

    # 询问是否加载已有JSON（在同目录找同名 _分段.json）
    initial_data = None
    existing_json = out_path if os.path.exists(out_path) else None
    if not existing_json:
        # 也尝试在同目录找任何 _分段.json
        for f in os.listdir(base_dir):
            if f.endswith('_分段.json'):
                existing_json = os.path.join(base_dir, f); break
    if existing_json:
        ret = QMessageBox.question(
            None, '加载已有标注',
            f'检测到已有标注文件:\n{existing_json}\n\n是否加载其中的分段/断面/测量？（选"Yes"在其基础上继续编辑，选"No"从空白开始）',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if ret == QMessageBox.Yes:
            try:
                with open(existing_json, 'r', encoding='utf-8') as f:
                    initial_data = json.load(f)
                print(f'  ✓ 加载已有标注: {len(initial_data.get("segments",[]))}段 '
                      f'{len(initial_data.get("cross_sections",[]))}断面')
            except Exception as e:
                print(f'  加载失败: {e}'); initial_data = None

    win = AnnotationWindow(img_path, regions, road_top, road_bottom, fallback, out_path,
                           initial_data=initial_data)
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
