from pathlib import Path

from research_infra.hydra_compose import compose as compose_config


def compose(overrides=()):
    return compose_config(Path(__file__).resolve().parents[1] / "configs", overrides=overrides)
