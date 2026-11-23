import pytest

from spamshield import registry
from spamshield.synthetic import make_synthetic_sms
from spamshield.train import run_training


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic_sms(n=2500, seed=1)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic_df):
    """Train the full pipeline once on synthetic data into a temp directory."""
    root = tmp_path_factory.mktemp("artefacts")
    meta = run_training(
        synthetic_df,
        models_dir=root / "models",
        reports_dir=root / "reports",
        docs_dir=root / "docs",
        n_boot=30,
        data_info={"source": "synthetic"},
    )
    return {"root": root, "models_dir": root / "models", "meta": meta}


@pytest.fixture(scope="session")
def artefact(trained):
    return registry.load_artefact(trained["models_dir"])
