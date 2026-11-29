import pytest

import tools
from tools import calculator, select_tools


def test_hr_brief_does_not_attach_weather_tool(monkeypatch):
    class Choice:
        name = "http_api"
        justification = "A tool was suggested by the model."

    class Choices:
        choices = [Choice()]

    monkeypatch.setattr(tools, "json_call", lambda *args, **kwargs: Choices())
    selected = select_tools("Answer employee questions about leave and payroll.")
    assert all(tool["name"] != "http_api" for tool in selected)


def test_procurement_brief_with_catalog_attaches_csv_lookup(monkeypatch):
    class Choices:
        choices = []

    monkeypatch.setattr(tools, "json_call", lambda *args, **kwargs: Choices())
    selected = select_tools(
        "Help procurement find spare parts and compare supplier prices.",
        [{"doc": "catalog.csv", "text": "part_no,unit_price"}],
    )

    assert [tool["name"] for tool in selected] == ["csv_lookup"]


@pytest.mark.parametrize("expression", ["__import__('os').system('id')", "(1).__class__", "open('/etc/passwd')"])
def test_calculator_rejects_unsafe_input(expression):
    with pytest.raises(ValueError):
        calculator(expression)