# -*- coding: utf-8 -*-
"""
交互式曲线清洗工具（独立）
------------------------
在速度/加速度曲线上框选异常区域，删除框内点，曲线重新绘制。
支持撤销/重置/导出。单车视角。

运行：
    D:/anaconda/python.exe 曲线清洗_Pro.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
matplotlib.rcParams['font.size'] = 12

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout,
                             QVBoxLayout, QPushButton, QFileDialog, QListWidget,
                             QListWidgetItem, QLabel, QStatusBar, QComboBox,
                             QRadioButton, QButtonGroup, QSplitter, QMessageBox,
                             QFrame, QLineEdit, QSpinBox)
from PyQt5.QtGui import QBrush, QColor

# 复用业务逻辑
import importlib.util
_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('_cb', os.path.join(_here, '速度加速度曲线.py'))
_cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cb)

load_accel_folder = _cb.load_accel_folder
list_vehicles = _cb.list_vehicles
load_segments = _cb.load_segments
SEG_COLORS = _cb.SEG_COLORS
LANE_NAMES = _cb.LANE_NAMES

STAR_FILE = os.path.join(_here, '星标车辆.json')


class CleanWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('交互式曲线清洗')
        self.resize(1400, 850)

        self.data_root = _here
        self.datasets = {}
        self.segments = []
        self.seg_name = None
        self.x_mode = 'position'
        self._all_vehicles = pd.DataFrame()
        self._starred = self._load_stars()
        self._current_g = None
        self._mask = None
        self._undo_stack = []
        self._clean_mode = False
        self._saving = False        # 保存PNG时不画红点
        self._selector_sp = None
        self._selector_acc = None
        self._hover_x = None
        self._hover_speed = None
        self._hover_accel = None
        self._hover_ax_sp = None
        self._hover_ax_acc = None
        self._hover_annotation = None

        self._init_ui()
        self._refresh_data_combo()

    def _load_stars(self):
        if os.path.exists(STAR_FILE):
            try:
                with open(STAR_FILE, 'r', encoding='utf-8') as f:
                    return {k: set(v) for k, v in json.load(f).items()}
            except Exception:
                pass
        return {}

    def _save_stars(self):
        data = {k: sorted(list(v)) for k, v in self._starred.items()}
        try:
            with open(STAR_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _init_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        layout = QHBoxLayout(central); layout.setContentsMargins(4, 4, 4, 4)
        splitter = QSplitter(Qt.Horizontal); layout.addWidget(splitter)

        # 左侧 canvas
        self.fig = Figure(figsize=(12, 8), dpi=100)
        self.canvas = FigureCanvas(self.fig)
        splitter.addWidget(self.canvas)

        # 右侧面板
        panel = QWidget(); panel.setFixedWidth(360)
        pl = QVBoxLayout(panel); pl.setContentsMargins(6, 6, 6, 6)

        pl.addWidget(QLabel('数据根目录：'))
        pr = QHBoxLayout()
        self.lbl_path = QLabel(''); self.lbl_path.setWordWrap(True); self.lbl_path.setStyleSheet('color:#666;')
        pr.addWidget(self.lbl_path, 1)
        b = QPushButton('浏览...'); b.clicked.connect(self._browse); pr.addWidget(b)
        pc = QWidget(); pc.setLayout(pr); pl.addWidget(pc)
        pl.addWidget(self._sep())

        pl.addWidget(QLabel('片段：'))
        self.combo_seg = QComboBox()
        self.combo_seg.currentIndexChanged.connect(self._on_seg_changed)
        pl.addWidget(self.combo_seg)

        pl.addWidget(QLabel('车辆（★=已标记，双击标记）：'))
        sr = QHBoxLayout()
        self.edit_search = QLineEdit(); self.edit_search.setPlaceholderText('搜索...')
        self.edit_search.textChanged.connect(self._filter_vehicles)
        sr.addWidget(self.edit_search, 1)
        self.btn_star = QPushButton('★'); self.btn_star.setFixedWidth(40)
        self.btn_star.setStyleSheet('QPushButton{font-size:18px;color:#FFB300;}')
        self.btn_star.clicked.connect(self._toggle_star)
        sr.addWidget(self.btn_star)
        sc = QWidget(); sc.setLayout(sr); pl.addWidget(sc)
        self.lbl_vcount = QLabel(''); self.lbl_vcount.setStyleSheet('color:#666;font-size:11px;')
        pl.addWidget(self.lbl_vcount)
        self.list_vehicles = QListWidget()
        self.list_vehicles.currentItemChanged.connect(lambda c, p: self._draw())
        self.list_vehicles.itemDoubleClicked.connect(lambda _: self._toggle_star())
        pl.addWidget(self.list_vehicles, 1)

        pl.addWidget(self._sep())

        # 横轴
        mr = QHBoxLayout()
        self.rb_pos = QRadioButton('位置'); self.rb_time = QRadioButton('时间')
        self.rb_pos.setChecked(True)
        mg = QButtonGroup(self); mg.addButton(self.rb_pos, 0); mg.addButton(self.rb_time, 1)
        self.rb_pos.toggled.connect(lambda: self._draw())
        mr.addWidget(self.rb_pos); mr.addWidget(self.rb_time)
        mc = QWidget(); mc.setLayout(mr); pl.addWidget(mc)

        # 去首尾
        tr = QHBoxLayout(); tr.addWidget(QLabel('去首尾'))
        self.spin_trim = QSpinBox(); self.spin_trim.setRange(0, 100); self.spin_trim.setValue(7)
        self.spin_trim.setSuffix('帧'); self.spin_trim.valueChanged.connect(lambda _: self._draw())
        tr.addWidget(self.spin_trim); tc = QWidget(); tc.setLayout(tr); pl.addWidget(tc)

        pl.addWidget(self._sep())

        # 清洗控件
        pl.addWidget(QLabel('数据清洗：'))
        self.btn_clean = QPushButton('▶ 进入清洗模式')
        self.btn_clean.setMinimumHeight(34)
        self.btn_clean.setCheckable(True)
        self.btn_clean.setStyleSheet('QPushButton{background-color:#FF9800;color:white;font-weight:bold;border-radius:4px;}')
        self.btn_clean.clicked.connect(self._toggle_clean)
        pl.addWidget(self.btn_clean)

        cr = QHBoxLayout()
        self.btn_undo = QPushButton('撤销'); self.btn_undo.clicked.connect(self._undo); cr.addWidget(self.btn_undo)
        self.btn_reset = QPushButton('重置'); self.btn_reset.clicked.connect(self._reset); cr.addWidget(self.btn_reset)
        cw = QWidget(); cw.setLayout(cr); pl.addWidget(cw)

        self.btn_export = QPushButton('导出清洗后数据')
        self.btn_export.clicked.connect(self._export)
        pl.addWidget(self.btn_export)

        self.lbl_status = QLabel('已删除: 0 / 0 点')
        self.lbl_status.setStyleSheet('color:#666;font-size:11px;')
        pl.addWidget(self.lbl_status)

        pl.addWidget(self._sep())
        self.btn_save = QPushButton('保存图片 PNG')
        self.btn_save.setMinimumHeight(34)
        self.btn_save.setStyleSheet('QPushButton{background-color:#4CAF50;color:white;font-weight:bold;border-radius:4px;}')
        self.btn_save.clicked.connect(self._save_png)
        pl.addWidget(self.btn_save)

        splitter.addWidget(panel)
        splitter.setSizes([1040, 360])

        self.status_bar = QStatusBar(); self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('选片段→选车辆→进入清洗模式框选异常')

    def _sep(self):
        f = QFrame(); f.setFrameShape(QFrame.HLine); return f

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, '选择数据根目录', self.data_root)
        if d:
            self.data_root = d; self._refresh_data_combo()

    def _refresh_data_combo(self):
        self.lbl_path.setText(self.data_root)
        self.datasets = load_accel_folder(self.data_root)
        self.combo_seg.clear()
        for name in sorted(self.datasets.keys()):
            self.combo_seg.addItem(name)
        self.status_bar.showMessage(f'加载 {len(self.datasets)} 个片段')

    def _on_seg_changed(self, idx):
        if idx < 0 or not self.datasets: return
        self.seg_name = self.combo_seg.currentText()
        df = self.datasets[self.seg_name]
        self._all_vehicles = list_vehicles(df, top_n=99999)
        self._filter_vehicles('')

    def _filter_vehicles(self, kw):
        self.list_vehicles.clear()
        kw = kw.strip().lower()
        starred = self._starred.get(self.seg_name, set())
        cnt = 0; sc = 0
        for _, row in self._all_vehicles.iterrows():
            vid = int(row['VehicleID'])
            is_s = vid in starred
            prefix = '★ ' if is_s else '  '
            text = f'{prefix}V{vid}  {int(row["frames"])}帧  {row["class"]}  车道{row["lanes"]}  {row["avg_speed"]}km/h'
            if kw and kw not in text.lower(): continue
            item = QListWidgetItem(text); item.setData(Qt.UserRole, vid)
            if is_s:
                item.setBackground(QBrush(QColor(255, 248, 200))); sc += 1
            self.list_vehicles.addItem(item); cnt += 1
        self.lbl_vcount.setText(f'共{len(self._all_vehicles)}辆 显示{cnt}辆（★{sc}）')

    def _toggle_star(self):
        vid = self._current_vid()
        if vid is None: return
        s = self._starred.setdefault(self.seg_name, set())
        if vid in s: s.discard(vid)
        else: s.add(vid)
        self._save_stars()
        self._filter_vehicles(self.edit_search.text())
        for i in range(self.list_vehicles.count()):
            if self.list_vehicles.item(i).data(Qt.UserRole) == vid:
                self.list_vehicles.setCurrentRow(i); break

    def _current_vid(self):
        item = self.list_vehicles.currentItem()
        return item.data(Qt.UserRole) if item else None

    # ── 画图 ──
    def _draw(self):
        vid = self._current_vid()
        if vid is None or self.seg_name is None: return
        df = self.datasets[self.seg_name]
        g = df[df['VehicleID'] == vid].sort_values('Time(s)').reset_index(drop=True)
        g = g.dropna(subset=['acceleration(m/s²)', 'speed_smooth(km/h)']).reset_index(drop=True)
        if len(g) < 5:
            self.status_bar.showMessage(f'⚠ V{vid} 数据不足'); return
        trim = self.spin_trim.value()
        if len(g) > 2 * trim + 5:
            g = g.iloc[trim: -trim].reset_index(drop=True)
        self._current_g = g
        self._mask = np.zeros(len(g), dtype=bool)
        self._undo_stack = []
        self._render()

    def _render(self):
        if self._current_g is None or self._mask is None: return
        g = self._current_g
        valid = ~self._mask

        if self.rb_pos.isChecked():
            x = g['x-axis position(pix)'].values; xlabel = '道路位置 (像素)'
        else:
            x = g['Time(s)'].values; xlabel = '时间 (秒)'
        speed = g['speed_smooth(km/h)'].values
        accel = g['acceleration(m/s²)'].values

        self.fig.clear()
        ax_sp = self.fig.add_subplot(2, 1, 1)
        ax_acc = self.fig.add_subplot(2, 1, 2)

        # 分段背景
        if self.segments:
            for i, seg in enumerate(self.segments):
                color = SEG_COLORS[i % len(SEG_COLORS)]
                verts = seg.get('vertices_pix', [])
                if verts:
                    xs = [v[0] for v in verts]
                    ax_sp.axvspan(min(xs), max(xs), alpha=0.2, color=color, zorder=0)

        # 速度
        if valid.any():
            ax_sp.plot(x[valid], speed[valid], color='#1f77b4', lw=2, zorder=5)
        if self._mask.any() and not self._saving:
            ax_sp.scatter(x[self._mask], speed[self._mask], c='red', s=25, zorder=6, label=f'已删({self._mask.sum()})')
        if 'speed(km/h)' in g.columns:
            ax_sp.scatter(x, g['speed(km/h)'].values, c='#1f77b4', s=3, alpha=0.2, zorder=2)
        ax_sp.set_ylim(0, 120)
        ax_sp.set_ylabel('速度(km/h)', color='#1f77b4', fontsize=13)
        ax_sp.tick_params(axis='y', labelcolor='#1f77b4')
        ax_sp.grid(True, linestyle='--', alpha=0.3)
        if self._mask.any() and not self._saving: ax_sp.legend(fontsize=10, loc='upper left')

        # 加速度
        if valid.any():
            ax_acc.plot(x[valid], accel[valid], color='#d62728', lw=1.5, alpha=0.9, zorder=5)
        if self._mask.any() and not self._saving:
            ax_acc.scatter(x[self._mask], accel[self._mask], c='red', s=25, zorder=6)
        ax_acc.axhline(0, color='#d62728', ls='--', lw=0.8, alpha=0.5)
        ax_acc.set_ylim(-10, 10)
        ax_acc.set_ylabel('加速度(m/s²)', color='#d62728', fontsize=13)
        ax_acc.set_xlabel(xlabel, fontsize=13)
        ax_acc.tick_params(axis='y', labelcolor='#d62728')
        ax_acc.grid(True, linestyle='--', alpha=0.3)

        if self.rb_pos.isChecked():
            ax_sp.invert_xaxis(); ax_acc.invert_xaxis()

        vid = self._current_vid()
        cls = g['Class'].iloc[0] if 'Class' in g.columns else '?'
        ax_sp.set_title(f'V{vid} ({cls})', fontsize=14)

        # RectangleSelector（用 props 而非 rectprops，兼容 matplotlib 3.10）
        if self._clean_mode:
            self._selector_sp = RectangleSelector(
                ax_sp, self._on_select_sp, useblit=True, button=[1],
                minspanx=5, minspany=5, spancoords='pixels', interactive=True,
                props=dict(edgecolor='red', facecolor='red', alpha=0.15, fill=True))
            self._selector_acc = RectangleSelector(
                ax_acc, self._on_select_acc, useblit=True, button=[1],
                minspanx=5, minspany=5, spancoords='pixels', interactive=True,
                props=dict(edgecolor='red', facecolor='red', alpha=0.15, fill=True))

        self.canvas.draw()
        nd = self._mask.sum(); nt = len(self._mask)
        self.lbl_status.setText(f'已删除: {nd} / {nt} 点')

        # 保存数据供鼠标悬停查询
        self._hover_x = x
        self._hover_speed = speed
        self._hover_accel = accel
        self._hover_ax_sp = ax_sp
        self._hover_ax_acc = ax_acc
        self._hover_annotation = None
        # 绑定鼠标移动事件（显示数值）
        self.canvas.mpl_connect('motion_notify_event', self._on_hover)

    def _on_hover(self, event):
        """鼠标在曲线上移动时，在图上弹出该点的速度/加速度数值"""
        if event.inaxes is None or self._hover_x is None:
            # 鼠标移出图面，清除标注
            if self._hover_annotation is not None:
                try: self._hover_annotation.remove()
                except Exception: pass
                self._hover_annotation = None
                self.canvas.draw_idle()
            return
        mx = event.xdata
        if mx is None: return
        # 找最近的点
        idx = np.argmin(np.abs(self._hover_x - mx))
        x_val = self._hover_x[idx]
        sp_val = self._hover_speed[idx]
        acc_val = self._hover_accel[idx]
        # 确定在哪个子图上
        ax = event.inaxes
        # 清除旧标注
        if self._hover_annotation is not None:
            try: self._hover_annotation.remove()
            except Exception: pass
        # 在鼠标位置画新标注（显示速度值）
        y_val = sp_val if ax == self._hover_ax_sp else acc_val
        label = f'{sp_val:.1f} km/h\n{acc_val:.2f} m/s²'
        self._hover_annotation = ax.annotate(
            label,
            xy=(x_val, y_val),
            xytext=(15, 15), textcoords='offset points',
            fontsize=11, fontweight='bold', color='black',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', edgecolor='gray', alpha=0.9),
            arrowprops=dict(arrowstyle='->', color='black', lw=1),
            zorder=20)
        self.canvas.draw_idle()
        # 状态栏也显示
        if self.rb_pos.isChecked():
            self.status_bar.showMessage(f'位置={x_val:.0f}px | 速度={sp_val:.1f}km/h | 加速度={acc_val:.2f}m/s² | 帧#{idx}')
        else:
            self.status_bar.showMessage(f'时间={x_val:.2f}s | 速度={sp_val:.1f}km/h | 加速度={acc_val:.2f}m/s² | 帧#{idx}')

    # ── 清洗 ──
    def _toggle_clean(self):
        self._clean_mode = self.btn_clean.isChecked()
        if self._clean_mode:
            self.btn_clean.setText('✓ 清洗中（拖动框选）')
            self.btn_clean.setStyleSheet('QPushButton{background-color:#4CAF50;color:white;font-weight:bold;border-radius:4px;}')
        else:
            self.btn_clean.setText('▶ 进入清洗模式')
            self.btn_clean.setStyleSheet('QPushButton{background-color:#FF9800;color:white;font-weight:bold;border-radius:4px;}')
        self._render()

    def _do_select(self, eclick, erelease, ytype):
        if self._current_g is None or self._mask is None: return
        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        if x1 is None or x2 is None: return
        g = self._current_g
        if self.rb_pos.isChecked():
            xd = g['x-axis position(pix)'].values
        else:
            xd = g['Time(s)'].values
        yd = g['speed_smooth(km/h)'].values if ytype == 'speed' else g['acceleration(m/s²)'].values
        in_box = (xd >= min(x1,x2)) & (xd <= max(x1,x2)) & (yd >= min(y1,y2)) & (yd <= max(y1,y2))
        new = in_box & ~self._mask
        if new.sum() == 0: return
        self._undo_stack.append(np.where(new)[0])
        self._mask |= in_box
        self._render()
        self.status_bar.showMessage(f'删除{new.sum()}点（共删{self._mask.sum()}点）')

    def _on_select_sp(self, eclick, erelease):
        self._do_select(eclick, erelease, 'speed')

    def _on_select_acc(self, eclick, erelease):
        self._do_select(eclick, erelease, 'accel')

    def _undo(self):
        if not self._undo_stack:
            self.status_bar.showMessage('无可撤销'); return
        idx = self._undo_stack.pop()
        self._mask[idx] = False
        self._render()
        self.status_bar.showMessage(f'撤销{len(idx)}点')

    def _reset(self):
        if self._mask is None: return
        self._mask[:] = False
        self._undo_stack.clear()
        self._render()
        self.status_bar.showMessage('已重置')

    def _export(self):
        if self._current_g is None or self._mask is None:
            QMessageBox.information(self, '提示', '请先选车辆'); return
        vid = self._current_vid()
        cleaned = self._current_g[~self._mask].copy()
        default_dir = os.path.join(self.data_root, '清洗结果')
        os.makedirs(default_dir, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, '导出', 
            os.path.join(default_dir, f'{self.seg_name}_V{vid}_清洗后.csv'), 'CSV (*.csv)')
        if not path: return
        cleaned.to_csv(path, index=False, encoding='utf-8-sig')
        QMessageBox.information(self, '完成', f'删除{self._mask.sum()}点 保留{len(cleaned)}点\n{path}')

    def _save_png(self):
        if self._current_g is None: return
        vid = self._current_vid()
        default_dir = os.path.join(self.data_root, '曲线输出')
        os.makedirs(default_dir, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(self, '保存图片',
            os.path.join(default_dir, f'{self.seg_name}_V{vid}.png'), 'PNG (*.png)')
        if not path: return
        # 保存时不显示红点：临时重画一个干净版本
        self._saving = True
        self._render()
        self.fig.savefig(path, dpi=150, bbox_inches='tight')
        self._saving = False
        self._render()   # 恢复带红点的显示
        QMessageBox.information(self, '完成', f'已保存\n{path}')


def main():
    app = QApplication(sys.argv)
    win = CleanWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
