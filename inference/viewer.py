"""读 npz 起 viser 交互点云。**这个文件不许 import torch 或 vggt。**

它跑在 occam_viser env 里 (只有 numpy + viser, 没有 torch), 顶层多一句 torch import 就会让
view 子命令 ImportError。所有需要 torch 的东西都在 infer 侧。

一次可以读多个 npz (通常是同一序列的两个臂), 全部放进同一个 viser 场景:
  - 「臂」下拉框切换当前显示哪一个 —— 不是叠显。两个云共享同一个相机视角、同一个 conf 滑块、
    同一个点大小, 所以来回切换 / 截图才真的可比 (这也是导出时做鲁棒归一化的目的)。
  - conf 滑块是**百分位**, 按当前显示的那个云自己的分布算。导出时不筛点, 筛在这里发生且可逆。
  - 「只看遮挡区」勾选框用 occ_flag 把点云限制到 mask 区 —— 看灰块伪影就靠它。
  - 着色在 input / geo / geo_blend / head / geo+head / source 之间切换; 后几路仅当 npz 里有。
    有 geo 时默认显示 geo; 切臂时若当前着色仍可用则保留, 否则回退到 geo/geo_blend, 不悄悄回 input。
  - Color info 显示当前着色与 mask 内 geo 覆盖率/未补点数; Frame 下拉可单帧检查。
  - 「只看未补色」用 occ_flag & ~geo_valid, 明确显示跨帧取色没有可靠来源的区域;
    切换颜色只改颜色, 不改几何。
  - 同目录若有 gt_cloud.npz (Bonn v2 运行会写), 「Show GT background」叠加 GT 静态背景
    点云; 「GT only」隐藏预测只留 GT。GT 用统一蓝灰色, 因为 D_s 在动态物体像素处是物体背后的
    背景, 套观测 RGB 会把前景颜色涂到背景几何上。
"""

import json
import os
import time

import numpy as np
import viser
import viser.transforms as vtf

from inference.geo_color import source_palette
from inference.labels import cloud_label

DEFAULT_CONF_PERCENTILE = 0.0  # 默认不筛, 与「导出不筛点」一致: 先让人看到未筛的真相
GT_COLOR = np.array((100, 160, 220), np.uint8)  # 统一蓝灰, 不套观测 RGB (见模块说明)


def _read_manifest(path: str) -> dict:
    p = os.path.join(os.path.dirname(os.path.abspath(path)), "manifest.json")
    if not os.path.isfile(p):
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return {}


class ArmCloud:
    """一个 npz 的内容 + 派生的显示状态。"""

    def __init__(self, path: str):
        self.path = path
        # 标签优先读同目录 manifest 的 arm/condition/video/run; 无 manifest 才退回目录名。
        # 这样 Arm 下拉不会只剩 run-2026... 这类无法辨认的选项。
        self.name = cloud_label(path)
        self.manifest = _read_manifest(path)
        self.scene = str(self.manifest.get("video") or self.manifest.get("name")
                         or os.path.basename(os.path.dirname(os.path.abspath(path))))
        z = np.load(path)
        self.norm_center = (np.asarray(z["norm_center"], np.float32)
                            if "norm_center" in z.files else np.zeros(3, np.float32))
        self.norm_scale = (float(z["norm_scale"]) if "norm_scale" in z.files else 1.0)
        self.xyz = z["xyz"]
        self.conf = z["conf"]
        self.rgb = {"input": z["rgb_input"]}
        for label, key in (("geo", "rgb_geo"), ("geo_blend", "rgb_geo_blend"),
                           ("head", "rgb_head"), ("geo+head", "rgb_hybrid")):
            if key in z.files:
                self.rgb[label] = z[key]
        self.occ_flag = z["occ_flag"].astype(bool)
        self.geo_valid = z["geo_valid"].astype(bool) if "geo_valid" in z.files else None
        self.geo_source = z["geo_source"].astype(np.int16) if "geo_source" in z.files else None
        self.frame_ids = z["frame_ids"] if "frame_ids" in z.files else None
        self.frame_idx = z["frame_idx"]
        self.cam_to_world = z["cam_to_world"]
        self.intri = z["intri"]
        self.hw = z["hw"]
        self.n_frames = int(self.frame_idx.max()) + 1 if self.frame_idx.size else 0
        # 可选 GT 静态背景点云: 与 cloud.npz 同一显示坐标系与归一化。
        gt_path = os.path.join(os.path.dirname(os.path.abspath(path)), "gt_cloud.npz")
        self.gt_xyz = self.gt_frame_idx = None
        self.gt_norm_center = self.norm_center
        self.gt_norm_scale = self.norm_scale
        if os.path.exists(gt_path):
            gz = np.load(gt_path)
            self.gt_xyz = gz["xyz"]
            self.gt_frame_idx = gz["frame_idx"]
            if "norm_center" in gz.files:
                self.gt_norm_center = np.asarray(gz["norm_center"], np.float32)
            if "norm_scale" in gz.files:
                self.gt_norm_scale = float(gz["norm_scale"])
        self.n_gt = 0 if self.gt_xyz is None else int(self.gt_xyz.shape[0])

    def apply_shared_display(self, center, scale) -> None:
        """把本云从自己的显示归一化换到同场景参考云的显示归一化。

        cloud.npz 的 xyz / camera 是 (model - norm_center) / norm_scale；先还原到
        model 尺度, 再套参考的 center/scale。只改显示副本, 不动 npz。
        """
        center = np.asarray(center, np.float32)
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0:
            return
        self.xyz = ((self.xyz.astype(np.float32) * self.norm_scale
                     + self.norm_center - center) / scale).astype(np.float32)
        c2w = self.cam_to_world.astype(np.float32).copy()
        c2w[:, :, 3] = ((c2w[:, :, 3] * self.norm_scale
                         + self.norm_center - center) / scale)
        self.cam_to_world = c2w
        if self.gt_xyz is not None:
            self.gt_xyz = ((self.gt_xyz.astype(np.float32) * self.gt_norm_scale
                            + self.gt_norm_center - center) / scale).astype(np.float32)

    def color_sources(self) -> list:
        out = list(self.rgb.keys())
        if self.geo_source is not None:
            out.append("source")
        return out

    def default_color(self) -> str:
        """有 geo 时默认 geo; 切臂时也按这个顺序回退, 不悄悄退回 input。"""
        for c in ("geo", "geo_blend", "input"):
            if c in self.rgb:
                return c
        return "input"

    def coverage(self):
        if self.geo_valid is None or int(self.occ_flag.sum()) == 0:
            return None
        return float((self.geo_valid & self.occ_flag).sum() / int(self.occ_flag.sum()))

    def unfilled_count(self) -> int:
        if self.geo_valid is None:
            return 0
        return int((self.occ_flag & ~self.geo_valid).sum())

    def source_colors(self) -> np.ndarray:
        """按来源帧下标上色; 无效来源为黑。"""
        pal = np.asarray(source_palette(max(self.n_frames, 1)), np.uint8)
        src = self.geo_source
        out = np.zeros((src.shape[0], 3), np.uint8)
        ok = src >= 0
        if self.geo_valid is not None:
            ok &= self.geo_valid
        idx = src.copy()
        idx[~ok] = 0
        out[ok] = pal[idx[ok] % len(pal)]
        return out

    def colors(self, src: str, mask: np.ndarray) -> np.ndarray:
        if src == "source":
            return self.source_colors()[mask]
        return self.rgb[src][mask]

    def gt_select(self, frame: str) -> np.ndarray:
        """GT 点云没有 conf/occ 语义, 只按 Frame 过滤。"""
        if self.gt_xyz is None:
            return np.zeros(0, bool)
        m = np.ones(self.gt_xyz.shape[0], dtype=bool)
        if frame != "all":
            m &= self.gt_frame_idx == int(frame)
        return m

    def select(self, conf_pct: float, occ_only: bool, frame: str,
               geo_missing_only: bool = False) -> np.ndarray:
        m = np.ones(self.xyz.shape[0], dtype=bool)
        if conf_pct > 0:
            m &= self.conf >= np.percentile(self.conf, conf_pct)
        if occ_only:
            m &= self.occ_flag
        if geo_missing_only:
            if self.geo_valid is None:
                m &= False
            else:
                m &= self.occ_flag & ~self.geo_valid
        if frame != "all":
            m &= self.frame_idx == int(frame)
        return m


def _fov_aspect(intri: np.ndarray, hw) -> tuple:
    h, w = int(hw[0]), int(hw[1])
    fy = float(intri[1, 1])
    return 2.0 * np.arctan2(h / 2.0, fy), w / h


def serve(npz_paths, port: int = 8080, point_size: float = 0.002, host="0.0.0.0",
          selftest: bool = False, shared_scale: bool = True,
          default_colors=None, remember_per_arm: bool = False):
    arms = [ArmCloud(p) for p in npz_paths]
    assert arms, "至少要给一个 npz"
    default_colors = default_colors or {}
    seen = {}
    for a in arms:  # 同名兜底 (例如两个不同 out-dir 下同名的运行目录)
        seen[a.name] = seen.get(a.name, 0) + 1
        if seen[a.name] > 1:
            a.name = f"{a.name}#{seen[a.name]}"

    def preferred_color(arm) -> str:
        """入口可选的默认色; 不可用时退回该云自己的惯例默认。"""
        for key in (arm.path, arm.name):
            c = default_colors.get(key)
            if c and c in arm.color_sources():
                return c
        return arm.default_color()

    if shared_scale:
        groups = {}
        for a in arms:
            groups.setdefault(a.scene, []).append(a)
        for scene, group in groups.items():
            ref = group[0]
            if len(group) > 1 and np.isfinite(ref.norm_scale) and ref.norm_scale > 0:
                for a in group[1:]:
                    a.apply_shared_display(ref.norm_center, ref.norm_scale)
                print(f"[view] shared display scale: {scene} <- {ref.name} "
                      f"(norm_scale={ref.norm_scale:.4g}, {len(group)} runs)")
    for a in arms:
        print(f"[view] {a.name}: {a.xyz.shape[0]} 点, {a.n_frames} 帧, "
              f"遮挡区 {int(a.occ_flag.sum())} 点, 着色源 {a.color_sources()}")

    server = viser.ViserServer(host=host, port=port, label="OCCAM point cloud")
    server.scene.set_up_direction("-y")

    gui_arm = server.gui.add_dropdown("Arm", options=[a.name for a in arms],
                                      initial_value=arms[0].name)
    gui_conf = server.gui.add_slider("Conf percentile (filter out below)", min=0, max=99,
                                     step=0.5, initial_value=DEFAULT_CONF_PERCENTILE)
    gui_occ = server.gui.add_checkbox("Occluded region only", initial_value=False)
    gui_geo_missing = server.gui.add_checkbox("Geo-missing only (no cross-view source)",
                                              initial_value=False)
    gui_color = server.gui.add_dropdown("Color", options=arms[0].color_sources(),
                                        initial_value=preferred_color(arms[0]))
    gui_frame = server.gui.add_dropdown(
        "Frame", options=["all"] + [str(i) for i in range(arms[0].n_frames)],
        initial_value="all")
    gui_size = server.gui.add_slider("Point size", min=0.0002, max=0.02, step=0.0002,
                                     initial_value=point_size)
    gui_cams = server.gui.add_checkbox("Show cameras", initial_value=True)
    gui_gt = server.gui.add_checkbox("Show GT background", initial_value=False)
    gui_gt_only = server.gui.add_checkbox("GT only (hide prediction)", initial_value=False)
    gui_count = server.gui.add_text("Visible points", initial_value="-", disabled=True)
    gui_info = server.gui.add_text("Color info", initial_value="-", disabled=True)

    state = {"cloud": None, "gt": None, "frustums": [],
             "last_arm": arms[0].name, "color_by_arm": {}}

    def current() -> ArmCloud:
        return next(a for a in arms if a.name == gui_arm.value)

    def redraw_cloud(_=None):
        arm = current()
        src = gui_color.value if gui_color.value in arm.color_sources() else "input"
        m = arm.select(gui_conf.value, gui_occ.value, gui_frame.value, gui_geo_missing.value)
        pts, cols = arm.xyz[m], arm.colors(src, m)
        gt_only = gui_gt.value and gui_gt_only.value and arm.gt_xyz is not None
        gui_count.value = (f"prediction hidden | GT {arm.n_gt} pts" if gt_only
                           else f"{int(m.sum())} / {arm.xyz.shape[0]}")
        cov = arm.coverage()
        unfilled = arm.unfilled_count()
        if cov is None:
            info = f"{src} | no geo color"
        else:
            info = (f"{src} | geo coverage {cov:.1%} of mask | "
                    f"unfilled {unfilled} pts")
        info += (f" | GT {arm.n_gt} pts" if arm.gt_xyz is not None else " | no GT cloud")
        gui_info.value = info
        if state["cloud"] is not None:
            state["cloud"].remove()
            state["cloud"] = None
        if gt_only:
            return
        state["cloud"] = server.scene.add_point_cloud(
            name="/cloud", points=pts, colors=cols,
            point_size=gui_size.value, point_shape="circle",
        )

    def redraw_gt(_=None):
        if state["gt"] is not None:
            state["gt"].remove()
            state["gt"] = None
        arm = current()
        if not gui_gt.value or arm.gt_xyz is None:
            return
        m = arm.gt_select(gui_frame.value)
        pts = arm.gt_xyz[m]
        cols = np.tile(GT_COLOR, (pts.shape[0], 1))
        state["gt"] = server.scene.add_point_cloud(
            name="/gt_bg", points=pts, colors=cols,
            point_size=gui_size.value, point_shape="circle",
        )

    def redraw_both(_=None):
        redraw_cloud()
        redraw_gt()

    def redraw_cams(_=None):
        for f in state["frustums"]:
            f.remove()
        state["frustums"] = []
        if not gui_cams.value:
            return
        arm = current()
        fov, aspect = _fov_aspect(arm.intri[0], arm.hw)
        for i, c2w in enumerate(arm.cam_to_world):
            state["frustums"].append(server.scene.add_camera_frustum(
                name=f"/cams/{i}", fov=fov, aspect=aspect, scale=0.08,
                wxyz=vtf.SO3.from_matrix(c2w[:, :3]).wxyz, position=c2w[:, 3],
                color=(200, 60, 60),
            ))

    def on_arm_change(_=None):
        arm = current()
        prev_name = state.get("last_arm")
        if remember_per_arm and prev_name and prev_name != arm.name:
            prev = next(a for a in arms if a.name == prev_name)
            if gui_color.value in prev.color_sources():
                state["color_by_arm"][prev_name] = gui_color.value
        # 切臂时选项集合可能变 (无 head / 无 geo 的 npz 少几路颜色, 帧数也可能不同)
        gui_color.options = arm.color_sources()
        if remember_per_arm:
            want = state["color_by_arm"].get(arm.name)
            if want not in arm.color_sources():
                want = preferred_color(arm)
            gui_color.value = want
        elif gui_color.value not in arm.color_sources():
            gui_color.value = arm.default_color()
        state["last_arm"] = arm.name
        gui_frame.options = ["all"] + [str(i) for i in range(arm.n_frames)]
        if gui_frame.value != "all" and int(gui_frame.value) >= arm.n_frames:
            gui_frame.value = "all"
        redraw_cloud()
        redraw_gt()
        redraw_cams()

    gui_arm.on_update(on_arm_change)
    for g in (gui_conf, gui_occ, gui_geo_missing, gui_color, gui_frame, gui_size,
              gui_gt, gui_gt_only):
        g.on_update(redraw_both)
    gui_cams.on_update(redraw_cams)

    redraw_both()
    redraw_cams()

    if selftest:
        assert gui_color.value == preferred_color(arms[0]), (
            gui_color.value, preferred_color(arms[0]))
        # 没有浏览器连上来时 on_update 永不触发, 这里直接把每个控件翻一遍并手调回调,
        # 让「换臂 / 筛 conf / 只看遮挡区 / 换着色 / 挑单帧 / 隐藏相机」这些分支真的执行到。
        for arm in arms:
            gui_arm.value = arm.name
            on_arm_change()
            if remember_per_arm:
                assert gui_color.value == preferred_color(arm), (
                    arm.name, gui_color.value, preferred_color(arm))
            for pct in (0.0, 50.0, 95.0):
                gui_conf.value = pct
                redraw_cloud()
            gui_occ.value = True
            redraw_cloud()
            gui_occ.value = False
            gui_geo_missing.value = True
            redraw_cloud()
            gui_geo_missing.value = False
            for src in arm.color_sources():
                gui_color.value = src
                redraw_cloud()
            gui_frame.value = "0"
            redraw_cloud()
            gui_occ.value = False
            gui_frame.value = "all"
            gui_cams.value = False
            redraw_cams()
            gui_cams.value = True
            redraw_cams()
            gui_gt.value = True
            redraw_both()
            gui_gt_only.value = True
            redraw_both()
            gui_gt_only.value = False
            gui_gt.value = False
            redraw_both()
            print(f"[selftest] {arm.name}: 全部控件分支通过 (GT "
                  f"{arm.n_gt} 点; 最后一次可见点数 {gui_count.value})")
        if remember_per_arm and len(arms) > 1:
            first = arms[0]
            remembered = state["color_by_arm"].get(first.name)
            assert remembered in first.color_sources(), (
                first.name, remembered, first.color_sources())
            gui_arm.value = first.name
            on_arm_change()
            assert gui_color.value == remembered, (
                first.name, gui_color.value, remembered)
        server.stop()
        return

    print(f"[view] http://localhost:{port}  (Ctrl-C 退出)")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()
