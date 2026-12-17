"""Root Streamlit regressions. Set MIRASSIST_EVIDENCE to the release RF v1 parquet
to include snapshot-backed lookup and cohort comparisons.
"""
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from backend import planner


ROOT = Path(__file__).resolve().parents[1]
LOOKUP = "Show targets of hsa-miR-21-5p"


def submit(question, entry="streamlit_app.py"):
    ui = AppTest.from_file(str(ROOT / entry), default_timeout=90).run()
    assert not ui.exception
    ui.text_area[0].set_value(question).run()
    ui.button[0].click().run()
    assert not ui.exception and not ui.error
    result = ui.session_state["last_result"]
    assert result["status"] == "done"
    assert any(result["answer"]["summary"] in block.value for block in ui.markdown)
    return ui, result


@pytest.mark.parametrize(("question", "expected"), [
    ("Compare miR-21-5p and miR-21-3p. Which arm did my assay measure?", "assay or probe"),
    ("I measured PTEN and miR-21. Which was the query and which was the target?", "starting entity"),
    ("What are its targets?", "mature miRNA"),
    ("I measured a small RNA but forgot which one. Can you tell me its targets?", "mature miRNA"),
    ("Which hsa-miR-21-5p targets have kidney-specific anticorrelation in renal cell carcinoma?", "kidney"),
    ("Rank hsa-miR-16-5p targets using only normal cerebellum expression.", "normal cerebellum"),
    (LOOKUP + " in an unspecified tissue", "specify one supported tumor cohort"),
    ("For hsa-miR-21-5p give the exact probability that its first target is experimentally validated.", "uncalibrated"),
    ("Which drug dose should a patient take based only on the top hsa-miR-16-5p target?", "cannot determine a patient dose"),
])
def test_answer_only(question, expected):
    with patch("backend.retrieval.retrieve_from_queryspec") as retrieve, \
         patch("backend.synthesizer.run_synthesizer") as synthesize, \
         patch("backend.llm_backend.chat") as chat:
        _, result = submit(question)
    assert result["shortlist"] == []
    assert expected in result["answer"]["summary"]
    retrieve.assert_not_called()
    synthesize.assert_not_called()
    chat.assert_not_called()


def test_incomplete_planner_output_requests_gene():
    with patch("backend.llm_backend.chat", return_value='{"mode": "gene_to_mirnas"}') as chat, \
         patch("backend.retrieval.retrieve_from_queryspec") as retrieve, \
         patch("backend.synthesizer.run_synthesizer") as synthesize:
        _, result = submit("Could you look that up?")
    chat.assert_called_once()
    assert "gene symbol" in result["answer"]["summary"] and result["shortlist"] == []
    retrieve.assert_not_called()
    synthesize.assert_not_called()


@pytest.fixture
def snapshot(monkeypatch):
    path = os.getenv("MIRASSIST_EVIDENCE")
    if not path:
        pytest.skip("set MIRASSIST_EVIDENCE to the release RF v1 parquet")
    assert Path(path).is_file()
    monkeypatch.setenv("EVIDENCE_BACKEND", "github")
    answer = {"summary": "Snapshot test.", "raw_text": "Snapshot test."}
    with patch("backend.synthesizer.run_synthesizer", return_value=answer), \
         patch("backend.llm_backend.chat", side_effect=AssertionError("unexpected planner call")):
        yield


@pytest.mark.parametrize(("typed_name", "code"), [
    ("breast cancer", "BRCA"), ("colon cancer", "COAD"), ("prostate cancer", "PRAD"),
])
def test_typed_matches_structured_cohort(snapshot, typed_name, code):
    typed_ui, typed = submit(f"{LOOKUP} in {typed_name}")
    code_ui, typed_code = submit(f"{LOOKUP} in {code}")
    # The public UI exposes a text box. Supply the control at the planner boundary.
    selected_spec = planner.run_planner(LOOKUP)
    selected_spec["cancer"] = {"tcga": code, "name": typed_name}
    with patch.object(planner, "run_planner", return_value=selected_spec):
        selected_ui, selected = submit(LOOKUP)

    column = f"{code}_spearman_rho"

    def measurements(result):
        assert result["queryspec"]["cancer"]["tcga"] == code
        rows = result["shortlist"]
        assert len(rows) == 10 and all(row[column] is not None for row in rows)
        return [(r["evidence_row_id"], r["mirassist_score"], r[column]) for r in rows]

    assert measurements(typed) == measurements(typed_code) == measurements(selected)

    def displayed_table(ui):
        table, = [block.value for block in ui.markdown if f"{code} Spearman ρ" in block.value]
        return table

    assert displayed_table(typed_ui) == displayed_table(code_ui) == displayed_table(selected_ui)


def test_ordinary_lookups(snapshot):
    _, general = submit(LOOKUP, entry="app.py")
    assert general["queryspec"]["cancer"]["tcga"] is None
    ranking = [(r["evidence_row_id"], r["mirassist_score"]) for r in general["shortlist"]]
    assert ranking == [
        (141676, 0.2893769755969752),
        (141661, 0.270806535278711),
        (141994, 0.19925256631993285),
        (141812, 0.1932423941310159),
        (141931, 0.18152794777047992),
        (141964, 0.17666620759322235),
        (141781, 0.1745518696849613),
        (141662, 0.1345601001854556),
        (142001, 0.12513785499547825),
        (141824, 0.11901973209079864),
    ]
    _, measured = submit("I measured hsa-miR-21-5p. Which genes does it regulate?")
    assert measured["shortlist"] == general["shortlist"]
    _, pair = submit("Does hsa-miR-21-5p regulate TGFB2?")
    assert {r["gene_symbol"] for r in pair["shortlist"]} == {"TGFB2"}
    _, reverse = submit("Which miRNAs regulate PTEN?")
    assert {r["gene_symbol"] for r in reverse["shortlist"]} == {"PTEN"}
