import os
import sys
from pathlib import Path

import pytest

os.environ["LLM_USE_MOCK"] = "true"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apps.kb_cli import create_stack


@pytest.fixture(scope="session")
def stack():
    service = create_stack(use_mock=True)
    service.ingest()
    return service


@pytest.fixture()
def org(stack):
    return stack.org
