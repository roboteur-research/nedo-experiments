from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml

from ..config import Material, NetworkConfig, PhysicsConfig, SolverConfig, load_config

DEFAULT_MATERIAL_RANGES = {
    "density": (0.1, 1.0),
    "tri_ke": (5.0, 25.0),
    "tri_ka": (10.0, 50.0),
    "edge_ke": (1e-6, 0.005),
    "friction": (0.1, 1.5),
}


@dataclass(frozen=True)
class DataConfig:
    smpl_root: str = "../datasets/SMPL_python_v.1.1.0"
    hood_root: str = "../datasets/hood_data"
    ccraft_root: str = "../datasets/ccraft_data"
    vto_root: str = "../datasets/vto-dataset/dress"
    motion_root: str = "../datasets/vto-dataset/motions_dress_shape01_30hz"
    hood_garments: list[str] = field(default_factory=lambda: [
        "tshirt", "dress", "longsleeve", "pants", "shorts", "tank", "tshirt_unzipped"])
    ccraft_garments: list[str] = field(default_factory=list)
    body_shape_range: list[float] = field(default_factory=lambda: [-3.0, 3.0])


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 500000
    pool_size: int = 12
    batch_size: int = 8
    dt_subdivisions: list[int] = field(default_factory=lambda: [10])
    iteration_budgets: list[int] | None = field(default_factory=lambda: [10, 20, 30])
    optimizer: str = "muon"
    weight_decay: float = 1e-6
    lr_schedule: list = field(default_factory=lambda: [
        {"step": 0, "rate": 1e-4, "interpolation": "linear"},
        {"step": 500000, "rate": 1e-7, "interpolation": "cosine"},
    ])
    horizons: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64, 128])
    horizon_caps: dict[int, int] = field(default_factory=lambda: {32: 2, 64: 2, 128: 2})
    horizon_unlock_steps: int = 5000
    horizon_max_active: int = 6
    contact_scale_start: float = 1 / 300
    contact_ramp_steps: int = 100000
    cloth_contact_prob: float = 1.0
    material_ranges: dict[str, list[float]] = field(default_factory=lambda: {
        name: list(bounds) for name, bounds in DEFAULT_MATERIAL_RANGES.items()})
    # Names in material_ranges sampled log-uniformly (the rest uniformly).
    material_log: list[str] = field(default_factory=lambda: ["edge_ke"])
    # [lo, hi]: tri_ka = tri_ke * ratio, ratio uniform in [lo, hi]; then tri_ka must not be in material_ranges.
    tri_ka_ratio: list[float] | None = None
    # Learning-rate multiplier for parameters a resumed checkpoint lacks (`runner.build_optimizers`).
    new_parameter_lr_scale: float = 1.0
    # Inference physics in the training step (default off = upstream; CODE.md "Training on the solver we run"):
    # the collider barrier (swept planes, start guess and proposals held outside, held load released from the
    # network's gradient, its friction), static friction (with physics.friction_stick; committed per frame), and
    # Kelvin-Voigt damping (material.damping, bend_damping) in the gradient.
    barrier: bool = False
    stick: bool = False
    damping: bool = False
    # DAT (solver.query_radius, dat_gamma): every proposal truncated as the inference solver does it, the step scale
    # capped at log(DAT ball), contacts re-detected when the ball is left, and the frame's start guess reached by
    # inference's walk (detection at the frame start, re-detections ahead). `solver.dat` stays off in training.
    dat: bool = False
    max_edge_ratio: float = 4.0
    max_bad_edge_fraction: float = 0.05
    log_every: int = 100
    save_every: int = 10000


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 317
    data: DataConfig = field(default_factory=DataConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return asdict(self)


_DATA_PATH_FIELDS = ("smpl_root", "hood_root", "ccraft_root", "vto_root", "motion_root")


def load_train_config(path: str | Path) -> TrainingConfig:
    path = Path(path).resolve()
    root = path.parent
    raw = yaml.safe_load(path.read_text()) or {}

    is_train_parent = False
    if "base_config" in raw:
        base_path = (root / raw["base_config"]).resolve()
        base_raw = yaml.safe_load(base_path.read_text()) or {}
        is_train_parent = any(k in base_raw for k in ("data", "train", "base_config"))
        if is_train_parent:
            parent = load_train_config(base_path)
        else:
            base = load_config(base_path)
            parent = TrainingConfig(
                network=base.network, material=base.material,
                physics=base.physics, solver=base.solver,
            )
    else:
        parent = TrainingConfig()

    raw_data = dict(raw.get("data") or {})
    for key in _DATA_PATH_FIELDS:
        if key in raw_data:
            raw_data[key] = str((root / raw_data[key]).resolve())
    data = replace(parent.data, **raw_data)
    if not is_train_parent:
        data = replace(data, **{key: str((root / getattr(data, key)).resolve()) for key in _DATA_PATH_FIELDS})

    physics = replace(parent.physics, **(raw.get("physics") or {}))
    if physics.integrator != "euler":
        raise NotImplementedError(f"training supports physics.integrator=euler only, not {physics.integrator!r}")
    return TrainingConfig(
        seed=raw.get("seed", parent.seed),
        data=data,
        network=replace(parent.network, **(raw.get("network") or {})),
        material=replace(parent.material, **(raw.get("material") or {})),
        physics=physics,
        solver=replace(parent.solver, **(raw.get("solver") or {})),
        train=replace(parent.train, **(raw.get("train") or {})),
    )
