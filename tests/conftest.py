import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def samples(tmp_path_factory) -> Path:
    import make_samples

    out = tmp_path_factory.mktemp("samples")
    make_samples.pdf(out / "battery-bp7-bom.pdf")
    make_samples.eco_pdf(out / "battery-bp7-eco23.pdf")
    make_samples.incident_report(out / "incident-report-ir88.txt")
    make_samples.xlsx(out / "spares.xlsx")
    make_samples.docx(out / "service-kit-sk4.docx")
    make_samples.csv_file(out / "battery-bp7-bom.csv")
    return out


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ADL_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ADL_BEDROCK_STUB", "1")
    monkeypatch.delenv("ADL_S3_BUCKET", raising=False)
    from agentic_data_layer.config import load_settings

    return load_settings()
