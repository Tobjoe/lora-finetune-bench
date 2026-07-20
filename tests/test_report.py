import json
import sys

from lora_bench.data.build import build_dataset
from lora_bench.report.benchmark import STUB_ACCURACIES, run_offline_benchmark, write_reports
from lora_bench.report.cost import CostComparison
from lora_bench.report.render import results_to_json, results_to_markdown


def test_report_never_imports_torch():
    assert "torch" not in sys.modules


def test_offline_benchmark_orders_lora_above_prompting(tmp_path):
    build_dataset(tmp_path, n_per_intent=12)
    results = run_offline_benchmark(str(tmp_path / "test.cls.jsonl"))
    by_name = {r.predictor: r.metrics.accuracy for r in results}
    assert by_name["lora_finetuned"] > by_name["base_few_shot"]
    assert by_name["base_few_shot"] > by_name["base_zero_shot"]


def test_stub_accuracies_cover_three_conditions():
    assert set(STUB_ACCURACIES) == {"base_zero_shot", "base_few_shot", "lora_finetuned"}


def test_write_reports_creates_files(tmp_path):
    build_dataset(tmp_path, n_per_intent=10)
    results = run_offline_benchmark(str(tmp_path / "test.cls.jsonl"))
    md, js = write_reports(results, tmp_path / "reports")
    assert md.exists() and js.exists()
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["is_stub"] is True
    assert len(payload["results"]) == 3


def test_markdown_contains_disclaimer_when_stub(tmp_path):
    build_dataset(tmp_path, n_per_intent=6)
    results = run_offline_benchmark(str(tmp_path / "test.cls.jsonl"))
    cost = CostComparison(monthly_tickets=10_000)
    md = results_to_markdown(results, cost, is_stub=True)
    assert "ILLUSTRATIVE" in md
    assert "Macro-F1" in md


def test_markdown_omits_disclaimer_when_real(tmp_path):
    build_dataset(tmp_path, n_per_intent=6)
    results = run_offline_benchmark(str(tmp_path / "test.cls.jsonl"))
    cost = CostComparison(monthly_tickets=10_000)
    md = results_to_markdown(results, cost, is_stub=False)
    assert "ILLUSTRATIVE placeholders" not in md


def test_cost_savings_factor():
    c = CostComparison(monthly_tickets=100_000)
    assert c.api_cost() > c.local_cost()
    assert c.savings_factor() > 1
    d = c.as_dict()
    assert d["monthly_tickets"] == 100_000


def test_json_is_parseable(tmp_path):
    build_dataset(tmp_path, n_per_intent=6)
    results = run_offline_benchmark(str(tmp_path / "test.cls.jsonl"))
    text = results_to_json(results, CostComparison(1000), is_stub=True)
    assert json.loads(text)["cost"]["monthly_tickets"] == 1000
