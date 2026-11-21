from datetime import datetime, timezone

import pytest

from parallax.data.pit_store import Doc
from parallax.research.analyst import AnalystAgent
from parallax.research.schemas import Citation, Thesis


def _thesis(passage):
    return Thesis(ticker="MBLY", direction="long", summary="s", variant_view="v",
                  catalysts=["c"], kill_criteria=["k"], horizon_days=90,
                  citations=[Citation(doc_id="d1", passage=passage)])


DOCS = [Doc("d1", "MBLY", "10-K", datetime(2026, 1, 1, tzinfo=timezone.utc), "revenue grew strongly in the period")]


def test_real_citation_passes():
    AnalystAgent._verify_citations(_thesis("revenue grew strongly"), DOCS)


def test_fabricated_citation_fails():
    with pytest.raises(ValueError):
        AnalystAgent._verify_citations(_thesis("margins doubled year over year"), DOCS)
