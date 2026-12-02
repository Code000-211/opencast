"""Declarative cast.toml configuration schema & loader (Python 3.11+ stdlib tomllib)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib


@dataclass
class ModelConfig:
    repo_or_path: str = ""
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    base_sha256: str = ""


@dataclass
class SteeringConfig:
    mode: str = "geodesic_cosine_clamp"  # geodesic_cosine_clamp | clamped_norm_preserving | norm_preserving | additive
    target_cos: float = 0.35
    dtheta_max: float = 0.25
    centered_ablation: bool = True
    winsorize_q: float = 0.995
    multi_attr_ortho: bool = True


@dataclass
class OfflineBakeConfig:
    enabled: bool = True
    gamma_mpoa: bool = True
    lam: float = 1.0
    delta_ratio: float = 0.1
    preserve_row_norms: bool = True
    lora_rank: int = 16


@dataclass
class OptimizeConfig:
    trials: int = 40
    kl_max: float = 0.05
    control_tol: float = 0.005
    loo_pruning: bool = True
    seeds: list[int] = field(default_factory=lambda: [42, 1337])


@dataclass
class RuntimeConfig:
    think_exit_enabled: bool = True
    min_think_tokens: int = 2048
    reserve_output_tokens: int = 2560
    ramp_tokens: int = 256
    bias_start: float = 2.0
    bias_max: float = 15.0
    ttc_cast_routes: list[str] = field(
        default_factory=lambda: ["deep_reasoning", "ml_research_ideation", "code_tech"]
    )


@dataclass
class CastProjectConfig:
    preset: str = "custom"
    model: ModelConfig = field(default_factory=ModelConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    offline_bake: OfflineBakeConfig = field(default_factory=OfflineBakeConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def load_cast_toml(path: str | Path) -> CastProjectConfig:
    """Load and validate a cast.toml project configuration."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    cfg = CastProjectConfig(preset=str(raw.get("preset", "custom")))

    if "model" in raw:
        m = raw["model"]
        cfg.model = ModelConfig(
            repo_or_path=str(m.get("repo_or_path", "")),
            dtype=str(m.get("dtype", "bfloat16")),
            load_in_4bit=bool(m.get("load_in_4bit", False)),
            base_sha256=str(m.get("base_sha256", "")),
        )
    if "steering" in raw:
        s = raw["steering"]
        cfg.steering = SteeringConfig(
            mode=str(s.get("mode", "geodesic_cosine_clamp")),
            target_cos=float(s.get("target_cos", 0.35)),
            dtheta_max=float(s.get("dtheta_max", 0.25)),
            centered_ablation=bool(s.get("centered_ablation", True)),
            winsorize_q=float(s.get("winsorize_q", 0.995)),
            multi_attr_ortho=bool(s.get("multi_attr_ortho", True)),
        )
    if "offline_bake" in raw:
        o = raw["offline_bake"]
        cfg.offline_bake = OfflineBakeConfig(
            enabled=bool(o.get("enabled", True)),
            gamma_mpoa=bool(o.get("gamma_mpoa", True)),
            lam=float(o.get("lam", 1.0)),
            delta_ratio=float(o.get("delta_ratio", 0.1)),
            preserve_row_norms=bool(o.get("preserve_row_norms", True)),
            lora_rank=int(o.get("lora_rank", 16)),
        )
    if "optimize" in raw:
        op = raw["optimize"]
        cfg.optimize = OptimizeConfig(
            trials=int(op.get("trials", 40)),
            kl_max=float(op.get("kl_max", 0.05)),
            control_tol=float(op.get("control_tol", 0.005)),
            loo_pruning=bool(op.get("loo_pruning", True)),
            seeds=[int(x) for x in op.get("seeds", [42, 1337])],
        )
    if "runtime" in raw:
        rt = raw["runtime"]
        cfg.runtime = RuntimeConfig(
            think_exit_enabled=bool(rt.get("think_exit_enabled", True)),
            min_think_tokens=int(rt.get("min_think_tokens", 2048)),
            reserve_output_tokens=int(rt.get("reserve_output_tokens", 2560)),
            ramp_tokens=int(rt.get("ramp_tokens", 256)),
            bias_start=float(rt.get("bias_start", 2.0)),
            bias_max=float(rt.get("bias_max", 15.0)),
            ttc_cast_routes=[str(x) for x in rt.get("ttc_cast_routes", cfg.runtime.ttc_cast_routes)],
        )
    return cfg
