"""Structured MesherParams, size-adaptive spacing helper, and GUI-ready ParamSpec registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Sequence

TopologyMode = Literal["cdt", "concentric", "strand", "quad"]
InteriorMode = Literal["auto_texture", "minimal_core", "uniform_fill"]
RgbMode = Literal["off", "density_weight", "edge_snap", "hybrid"]
QuadAlignMode = Literal["obb", "axis"]
QuadDiagonalMode = Literal["alternating", "uniform", "diamond"]
StrandTipCap = Literal["pointed", "blunt"]


@dataclass(frozen=True)
class ParamSpec:
    """Declarative UI/validation specification for a single MesherParams field."""

    name: str
    label: str
    group: str
    dtype: str  # "int", "float", "bool", "enum"
    default: Any
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    choices: tuple[str, ...] = ()
    modes: tuple[str, ...] = ("cdt", "concentric", "strand", "quad")
    description: str = ""
    ui_tier: str = "legacy"  # "primary", "advanced", "legacy"


PARAM_SPECS: tuple[ParamSpec, ...] = (
    # --- Shell / Primary Controls ---
    ParamSpec(
        name="alpha_threshold",
        label="Alpha 阈值",
        group="外壳控制",
        dtype="int",
        min_val=1,
        max_val=255,
        step=1,
        default=2,
        description="主轮廓识别最小 Alpha 值（支持低至 1 保护极淡柔边）",
        ui_tier="primary",
    ),
    ParamSpec(
        name="enable_outer_rim",
        label="启用外包边保护环",
        group="Alpha 与边界",
        dtype="bool",
        default=False,
        description="开启后在紧贴边界外侧额外生成一圈稀疏保护环；关闭时保持单层紧贴边界",
    ),
    ParamSpec(
        name="auto_rim_on_soft_alpha",
        label="柔边自动启用外包边",
        group="Alpha 与边界",
        dtype="bool",
        default=True,
        description="批量/默认模式下检测到明显低 Alpha 羽化柔边时自动开启外包边",
    ),
    ParamSpec(
        name="outer_margin_px",
        label="外扩包边 (px)",
        group="外壳控制",
        dtype="float",
        min_val=0.0,
        max_val=80.0,
        step=0.5,
        default=8.0,
        description="外轮廓向外扩展的欧氏安全余量（px），保证 100% 零切图",
        ui_tier="primary",
    ),
    ParamSpec(
        name="inner_margin_px",
        label="内缩双环 (px)",
        group="外壳控制",
        dtype="float",
        min_val=0.0,
        max_val=40.0,
        step=0.5,
        default=0.0,
        modes=("cdt",),
        description="0=单环紧贴边界；>0=自动生成顶点半步长交错的内缩防锯齿双环",
        ui_tier="primary",
    ),
    ParamSpec(
        name="min_boundary_margin_px",
        label="最小清距 (px)",
        group="高级设置",
        dtype="float",
        min_val=0.5,
        max_val=10.0,
        step=0.25,
        default=1.0,
        description="简化弦段距有效 Alpha 像素的最小允许距离（防硬切柔边）",
        ui_tier="advanced",
    ),
    ParamSpec(
        name="auto_spacing",
        label="尺寸自适应点距",
        group="高级设置",
        dtype="bool",
        default=True,
        description="按部件有效包围盒尺度自动缩放轮廓步距，避免小件过疏或大件过密",
        ui_tier="advanced",
    ),
    ParamSpec(
        name="outline_spacing_px",
        label="轮廓点距 (px)",
        group="外壳控制",
        dtype="float",
        min_val=6.0,
        max_val=160.0,
        step=1.0,
        default=24.0,
        modes=("cdt", "concentric"),
        description="外轮廓顶点间距基准（支持尺寸自适应或绝对 px）",
        ui_tier="primary",
    ),
    ParamSpec(
        name="outline_simplify_tol_px",
        label="轮廓简化容差 (px)",
        group="Alpha 与边界",
        dtype="float",
        min_val=0.2,
        max_val=12.0,
        step=0.2,
        default=1.4,
        modes=("cdt", "concentric", "strand"),
        description="外轮廓角点保护 Douglas-Peucker 简化容差",
    ),
    ParamSpec(
        name="fill_holes",
        label="填充内孔",
        group="外壳控制",
        dtype="bool",
        default=True,
        modes=("cdt", "concentric"),
        description="开启时仅保留最外轮廓；关闭时保留镂空内环",
        ui_tier="primary",
    ),
    ParamSpec(
        name="min_hole_area_px",
        label="最小保留孔洞面积 (px²)",
        group="Alpha 与边界",
        dtype="int",
        min_val=0,
        max_val=2000,
        step=10,
        default=120,
        modes=("cdt", "concentric"),
        description="fill_holes 关闭时过滤小于该面积的微小孔洞",
    ),
    ParamSpec(
        name="min_island_area_px",
        label="最小孤岛面积 (px²)",
        group="Alpha 与边界",
        dtype="int",
        min_val=0,
        max_val=500,
        step=4,
        default=48,
        description="过滤小于该面积的橡皮擦残留碎像素孤岛",
    ),
    # --- Streamlined Interior Primary Controls ---
    ParamSpec(
        name="interior_mode",
        label="内部模式",
        group="内部控制",
        dtype="enum",
        choices=("auto_texture", "minimal_core", "uniform_fill"),
        default="auto_texture",
        description="auto_texture=自动宏观纹理骨线(无纹理自动回退极简芯), minimal_core=极简芯, uniform_fill=均布填充",
        ui_tier="primary",
    ),
    ParamSpec(
        name="strand_rungs",
        label="细长横档",
        group="内部控制",
        dtype="bool",
        default=False,
        description="为细长发丝/飘带生成沿中轴成对横档（严格防平头切角与外包边兜底）",
        ui_tier="primary",
    ),
    ParamSpec(
        name="texture_strength",
        label="纹理识别强度",
        group="内部控制",
        dtype="float",
        min_val=0.0,
        max_val=1.0,
        step=0.05,
        default=0.50,
        description="0%=仅纯几何；调高可识别更轻微的色块阴影与衣褶/发丝明暗线",
        ui_tier="primary",
    ),
    ParamSpec(
        name="texture_simplify",
        label="纹理线简化度",
        group="内部控制",
        dtype="float",
        min_val=0.0,
        max_val=1.0,
        step=0.05,
        default=0.50,
        description="0%=更贴合细节；100%=极简概括（少顶点干净主结构线）",
        ui_tier="primary",
    ),
    ParamSpec(
        name="interior_density",
        label="内部疏密 / 环数",
        group="内部控制",
        dtype="float",
        min_val=0.25,
        max_val=3.0,
        step=0.05,
        default=1.0,
        description="控制极简芯环数/中轴节点密度与均布填充点距倍率",
        ui_tier="primary",
    ),
    # --- Topology Mode & Interior Density ---
    ParamSpec(
        name="topology_mode",
        label="拓扑模式",
        group="拓扑与内部密度",
        dtype="enum",
        choices=("cdt", "concentric", "strand", "quad"),
        default="cdt",
        description="cdt=结构线直连稀疏网, concentric=同心缩环, strand=顺流多轨条带, quad=贴合网格",
    ),
    ParamSpec(
        name="density_scale",
        label="整体密度倍率",
        group="拓扑与内部密度",
        dtype="float",
        min_val=0.25,
        max_val=3.0,
        step=0.05,
        default=1.0,
        description="全局疏密倍率：>1.0 更密，<1.0 更疏；开启尺寸自适应时依然实时生效",
    ),
    ParamSpec(
        name="interior_refinement",
        label="内部空白区细化强度",
        group="拓扑与内部密度",
        dtype="float",
        min_val=0.0,
        max_val=1.0,
        step=0.05,
        default=0.0,
        modes=("cdt",),
        description="0=仅沿结构线直连桥接（不撒废点）；>0 按需向空白内部追加采样点",
    ),
    ParamSpec(
        name="interior_spacing_px",
        label="内部点距 (px)",
        group="拓扑与内部密度",
        dtype="float",
        min_val=6.0,
        max_val=200.0,
        step=2.0,
        default=36.0,
        modes=("cdt",),
        description="开启内部细化或密度加权时内部基准点距",
    ),
    ParamSpec(
        name="min_angle_deg",
        label="最小内角 (°)",
        group="高级设置",
        dtype="float",
        min_val=0.0,
        max_val=33.0,
        step=1.0,
        default=0.0,
        modes=("cdt",),
        description="0=允许结构线之间干净长三角直连；>=10° 强制等角细化（上限 33°）",
        ui_tier="advanced",
    ),
    ParamSpec(
        name="max_area_factor",
        label="最大三角形面积倍率",
        group="拓扑与内部密度",
        dtype="float",
        min_val=0.5,
        max_val=6.0,
        step=0.1,
        default=2.0,
        modes=("cdt",),
        description="开启内部细化时相对 interior_spacing_px²×0.5 的最大面积倍数",
    ),
    ParamSpec(
        name="vertex_budget",
        label="顶点预算 (0=不限)",
        group="高级设置",
        dtype="int",
        min_val=0,
        max_val=4096,
        step=16,
        default=0,
        modes=("cdt",),
        description="超出该顶点数时自动按比例放宽步长重新剖分",
        ui_tier="advanced",
    ),
    # --- Concentric Mode ---
    ParamSpec(
        name="concentric_rings",
        label="同心缩环层数",
        group="同心缩环",
        dtype="int",
        min_val=1,
        max_val=10,
        step=1,
        default=3,
        modes=("concentric",),
        description="由外向内生成的规整同心缩环层数",
    ),
    ParamSpec(
        name="ring_spacing_px",
        label="缩环间距 (px, 0=自动)",
        group="同心缩环",
        dtype="float",
        min_val=0.0,
        max_val=120.0,
        step=1.0,
        default=0.0,
        modes=("concentric",),
        description="0 表示按部件半径与环数均分；>0 指定每层固定内缩像素",
    ),
    ParamSpec(
        name="center_point",
        label="生成中心顶点",
        group="同心缩环",
        dtype="bool",
        default=True,
        modes=("concentric",),
        description="在最内层 SDF 峰值处放置中心极点并与最内环放射桥接",
    ),
    # --- Strand Multi-Track Mode ---
    ParamSpec(
        name="strand_tracks",
        label="横档内轨数",
        group="高级设置",
        dtype="int",
        min_val=0,
        max_val=3,
        step=1,
        default=1,
        modes=("strand",),
        description="条带内部纵向流线轨数：0=单排梯形, 1=中心脊线, 2-3=多轨顺流网",
        ui_tier="advanced",
    ),
    ParamSpec(
        name="strand_segments",
        label="条带纵向分段数 (0=自动)",
        group="顺流条带",
        dtype="int",
        min_val=0,
        max_val=64,
        step=1,
        default=0,
        modes=("strand",),
        description="0 表示按长宽比自适应疏朗分段；>0 强制分段数",
    ),
    ParamSpec(
        name="strand_rung_spacing_px",
        label="发丝横档基准步距 (px)",
        group="顺流条带",
        dtype="float",
        min_val=6.0,
        max_val=200.0,
        step=2.0,
        default=32.0,
        modes=("strand",),
        description="沿条带中轴线生成的横档纵向参考间距",
    ),
    ParamSpec(
        name="strand_centerline",
        label="启用中轴脊线 (兼容开关)",
        group="顺流条带",
        dtype="bool",
        default=True,
        modes=("strand",),
        description="关闭时等价于 strand_tracks=0；开启时遵循 strand_tracks",
    ),
    ParamSpec(
        name="strand_tip_cap",
        label="条带末端收口",
        group="顺流条带",
        dtype="enum",
        choices=("pointed", "blunt"),
        default="pointed",
        modes=("strand",),
        description="pointed=收尖成单顶点, blunt=保留窄平端横档",
    ),
    # --- Quad Mode ---
    ParamSpec(
        name="quad_step_px",
        label="网格单元步长 (px)",
        group="规整网格",
        dtype="float",
        min_val=6.0,
        max_val=160.0,
        step=2.0,
        default=32.0,
        modes=("quad",),
        description="Quad/Grid 模式下单个矩形单元的基准边长",
    ),
    ParamSpec(
        name="quad_align_mode",
        label="网格朝向",
        group="规整网格",
        dtype="enum",
        choices=("obb", "axis"),
        default="obb",
        modes=("quad",),
        description="obb=按最小外接矩形主轴旋转对齐, axis=画布水平垂直对齐",
    ),
    ParamSpec(
        name="quad_clip_to_envelope",
        label="贴合轮廓裁剪空单元",
        group="规整网格",
        dtype="bool",
        default=True,
        modes=("quad",),
        description="默认剔除包络外空四边形单元；关闭则输出纯外接矩形网格",
    ),
    ParamSpec(
        name="quad_diagonal_mode",
        label="四边形对角拆分方式",
        group="规整网格",
        dtype="enum",
        choices=("alternating", "uniform", "diamond"),
        default="alternating",
        modes=("quad",),
        description="控制每个四边形如何拆分为两个三角形",
    ),
    # --- RGB Texture Channel ---
    ParamSpec(
        name="rgb_mode",
        label="RGB 纹理模式",
        group="RGB 纹理通道",
        dtype="enum",
        choices=("off", "density_weight", "edge_snap", "hybrid"),
        default="hybrid",
        modes=("cdt",),
        description="off=仅Alpha边界, density_weight=梯度区局部加点, edge_snap=结构线硬贴合, hybrid=结构线+按需梯度加点",
    ),
    ParamSpec(
        name="rgb_sensitivity",
        label="RGB 特征敏感度",
        group="RGB 纹理通道",
        dtype="float",
        min_val=0.05,
        max_val=1.0,
        step=0.05,
        default=0.45,
        modes=("cdt",),
        description="控制 CIELAB 明暗与色彩梯度响应阈值及对比增益",
    ),
    ParamSpec(
        name="rgb_denoise_strength",
        label="保边去噪强度",
        group="RGB 纹理通道",
        dtype="float",
        min_val=0.0,
        max_val=1.0,
        step=0.05,
        default=0.45,
        modes=("cdt",),
        description="双边滤波抹平细碎笔触噪点并保留结构折痕",
    ),
    ParamSpec(
        name="min_feature_length_px",
        label="最小特征线长度 (px)",
        group="RGB 纹理通道",
        dtype="float",
        min_val=5.0,
        max_val=200.0,
        step=2.0,
        default=24.0,
        modes=("cdt",),
        description="edge_snap / hybrid 模式下过滤短于该长度的碎线",
    ),
    ParamSpec(
        name="rgb_density_boost",
        label="梯度加密倍率",
        group="RGB 纹理通道",
        dtype="float",
        min_val=0.0,
        max_val=4.0,
        step=0.1,
        default=1.5,
        modes=("cdt",),
        description="density_weight / hybrid 模式下高梯度区域点距缩短倍率",
    ),
    ParamSpec(
        name="safe_alpha_erode_px",
        label="安全区向内腐蚀 (px)",
        group="RGB 纹理通道",
        dtype="int",
        min_val=1,
        max_val=12,
        step=1,
        default=3,
        modes=("cdt",),
        description="避开预乘 Alpha 边缘抗锯齿伪色带的内缩像素数",
    ),
    ParamSpec(
        name="feature_simplify_tol_px",
        label="特征线简化容差 (px)",
        group="RGB 纹理通道",
        dtype="float",
        min_val=0.5,
        max_val=12.0,
        step=0.5,
        default=2.4,
        modes=("cdt",),
        description="矢量特征折线 Douglas-Peucker 简化容差",
    ),
    ParamSpec(
        name="smart_auto_preset",
        label="智能全模型自适应",
        group="内部状态",
        dtype="bool",
        default=False,
        description="启用基于全角色尺度的跨部件自适应密度与双环开关",
        ui_tier="legacy",
    ),
    ParamSpec(
        name="character_ref_side_px",
        label="角色参考尺度 (px)",
        group="内部状态",
        dtype="float",
        min_val=0.0,
        max_val=100000.0,
        step=1.0,
        default=0.0,
        description="全模型可见部件包围盒最大边像素尺度（0 表示单图自动推算）",
        ui_tier="legacy",
    ),
)

PARAM_SPEC_MAP: dict[str, ParamSpec] = {spec.name: spec for spec in PARAM_SPECS}


@dataclass
class MesherParams:
    """Full parameter set controlling Alpha envelope, topology, RGB channel, and guide lines."""

    # Alpha & Boundary
    alpha_threshold: int = 2
    enable_outer_rim: bool = False
    auto_rim_on_soft_alpha: bool = True
    outer_margin_px: float = 8.0
    inner_margin_px: float = 0.0
    min_boundary_margin_px: float = 1.0
    auto_spacing: bool = True
    outline_spacing_px: float = 24.0
    outline_simplify_tol_px: float = 1.4
    fill_holes: bool = True
    min_hole_area_px: int = 120
    min_island_area_px: int = 48

    # Streamlined Primary Interior Controls
    interior_mode: InteriorMode = "auto_texture"
    strand_rungs: bool = False
    texture_strength: float = 0.50
    texture_simplify: float = 0.50
    interior_density: float = 1.0

    # Topology Mode & Interior Density
    topology_mode: TopologyMode = "cdt"
    density_scale: float = 1.0
    interior_refinement: float = 0.0
    interior_spacing_px: float = 36.0
    min_angle_deg: float = 0.0
    max_area_factor: float = 2.0
    vertex_budget: int = 0

    # Concentric Mode
    concentric_rings: int = 3
    ring_spacing_px: float = 0.0
    center_point: bool = True

    # Strand Multi-Track Mode
    strand_tracks: int = 1
    strand_segments: int = 0
    strand_rung_spacing_px: float = 32.0
    strand_centerline: bool = True
    strand_tip_cap: StrandTipCap = "pointed"

    # Quad Mode
    quad_step_px: float = 32.0
    quad_align_mode: QuadAlignMode = "obb"
    quad_clip_to_envelope: bool = True
    quad_diagonal_mode: QuadDiagonalMode = "alternating"

    # RGB Texture Channel
    rgb_mode: RgbMode = "hybrid"
    rgb_sensitivity: float = 0.45
    rgb_denoise_strength: float = 0.45
    min_feature_length_px: float = 24.0
    rgb_density_boost: float = 1.5
    safe_alpha_erode_px: int = 3
    feature_simplify_tol_px: float = 2.4

    # Internal character-scale adaptive flags (legacy UI tier -> no extra panel widgets)
    smart_auto_preset: bool = False
    character_ref_side_px: float = 0.0

    # Manual Guide Lines (Raster pixel polylines)
    guide_lines: list[list[tuple[float, float]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate parameter types, ranges, and enumerations."""
        for spec in PARAM_SPECS:
            val = getattr(self, spec.name)
            if spec.dtype == "int":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"{spec.name} must be an integer, got {val!r}")
                ival = int(val)
                if spec.min_val is not None and ival < int(spec.min_val):
                    raise ValueError(f"{spec.name}={ival} < min {int(spec.min_val)}")
                if spec.max_val is not None and ival > int(spec.max_val):
                    raise ValueError(f"{spec.name}={ival} > max {int(spec.max_val)}")
                setattr(self, spec.name, ival)
            elif spec.dtype == "float":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"{spec.name} must be a number, got {val!r}")
                fval = float(val)
                if spec.min_val is not None and fval < float(spec.min_val):
                    raise ValueError(f"{spec.name}={fval} < min {float(spec.min_val)}")
                if spec.max_val is not None and fval > float(spec.max_val):
                    raise ValueError(f"{spec.name}={fval} > max {float(spec.max_val)}")
                setattr(self, spec.name, fval)
            elif spec.dtype == "bool":
                if not isinstance(val, bool):
                    raise ValueError(f"{spec.name} must be a bool, got {val!r}")
            elif spec.dtype == "enum":
                if val not in spec.choices:
                    raise ValueError(
                        f"{spec.name}={val!r} not in allowed choices {spec.choices}"
                    )

        if self.vertex_budget != 0 and self.vertex_budget < 24:
            raise ValueError(
                f"vertex_budget must be 0 (unlimited) or >= 24, got {self.vertex_budget}"
            )

        cleaned_guides: list[list[tuple[float, float]]] = []
        for poly in self.guide_lines:
            pts = [(float(p[0]), float(p[1])) for p in poly]
            if len(pts) >= 2:
                cleaned_guides.append(pts)
        self.guide_lines = cleaned_guides

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to a JSON-compatible dictionary."""
        data = asdict(self)
        data["guide_lines"] = [
            [[float(x), float(y)] for x, y in poly] for poly in self.guide_lines
        ]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MesherParams":
        """Reconstruct MesherParams from a dictionary."""
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        if "guide_lines" in filtered and filtered["guide_lines"] is not None:
            guides: list[list[tuple[float, float]]] = []
            for poly in filtered["guide_lines"]:
                guides.append([(float(p[0]), float(p[1])) for p in poly])
            filtered["guide_lines"] = guides
        return cls(**filtered)

    def with_overrides(self, **kwargs: Any) -> "MesherParams":
        """Return a validated copy with selected parameters overridden."""
        data = self.to_dict()
        data.update(kwargs)
        return MesherParams.from_dict(data)


def resolve_effective_spacing(bbox_max_side: float, params: MesherParams) -> tuple[float, float]:
    """Return size-adaptive ``(eff_outline_spacing_px, eff_interior_spacing_px)``.

    Calibrated to keep ~100px parts around 20-45 vertices, ~250px parts around 40-80
    vertices, and large sheets balanced without dense yellow boundary walls.
    """
    density = max(0.25, float(params.density_scale))
    if not params.auto_spacing:
        eff_out = min(260.0, max(4.0, float(params.outline_spacing_px) / density))
        eff_int = min(320.0, max(6.0, float(params.interior_spacing_px) / density))
        return eff_out, eff_int

    d = max(24.0, float(bbox_max_side))
    if params.smart_auto_preset:
        char_ref = (
            float(params.character_ref_side_px)
            if float(params.character_ref_side_px) > 128.0
            else max(4096.0, d * 2.2)
        )
        rel = d / max(512.0, char_ref)
        user_out_scale = max(0.35, float(params.outline_spacing_px) / 26.0)
        user_int_scale = max(0.35, float(params.interior_spacing_px) / 38.0)
        if rel < 0.065:
            # Tiny/small sub-parts relative to character (fingers, small flowers, feathers -> ~12-35 verts)
            t_s = min(1.0, max(0.0, rel / 0.065))
            relax = 1.48 - 0.36 * t_s
            base_outline = min(95.0, max(24.0, 2.95 * (d ** 0.52) * relax))
        else:
            base_outline = min(185.0, max(24.0, 3.05 * (d ** 0.52)))
        base_interior = min(220.0, max(base_outline * 1.15, 4.4 * (d ** 0.50)))
        eff_outline = min(260.0, max(6.0, (base_outline * user_out_scale) / density))
        eff_interior = min(320.0, max(eff_outline, (base_interior * user_int_scale) / density))
        return eff_outline, eff_interior

    outline_scale = float(params.outline_spacing_px) / 24.0
    interior_scale = float(params.interior_spacing_px) / 36.0

    base_outline = min(150.0, max(16.0, 2.65 * (d ** 0.50)))
    base_interior = min(220.0, max(20.0, base_outline * 1.45))

    eff_outline = min(260.0, max(4.0, (base_outline * outline_scale) / density))
    eff_interior = min(320.0, max(6.0, (base_interior * interior_scale) / density))
    return eff_outline, eff_interior


def normalize_guide_lines(
    guide_lines: Sequence[Sequence[tuple[float, float]]] | None,
) -> list[list[tuple[float, float]]]:
    """Convert arbitrary polyline sequences to validated float tuple lists."""
    if not guide_lines:
        return []
    out: list[list[tuple[float, float]]] = []
    for poly in guide_lines:
        pts = [(float(p[0]), float(p[1])) for p in poly]
        if len(pts) >= 2:
            out.append(pts)
    return out
