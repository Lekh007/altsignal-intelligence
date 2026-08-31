import json
from pathlib import Path


def test_n8n_workflow_orchestrates_all_three_public_interfaces() -> None:
    workflow_path = (
        Path(__file__).resolve().parents[4]
        / "infra"
        / "n8n"
        / "altsignal-intelligence-cycle.json"
    )

    workflow = json.loads(workflow_path.read_text(encoding="utf-8"))
    nodes = {node["name"]: node for node in workflow["nodes"]}

    assert nodes["Scheduled Refresh"]["type"] == "n8n-nodes-base.scheduleTrigger"
    assert nodes["Manual Demo Run"]["type"] == "n8n-nodes-base.manualTrigger"
    assert nodes["Refresh Sources"]["parameters"]["url"].endswith("/api/altsignal/refresh")
    assert nodes["Evaluate PyTorch Model"]["parameters"]["url"].endswith(
        "/api/altsignal/evaluate"
    )
    assert nodes["Generate Verified Brief"]["parameters"]["url"].endswith(
        "/api/altsignal/brief"
    )
    assert "verified" in nodes["Evidence Gate"]["parameters"]["jsCode"]
    assert workflow["connections"]["Refresh Sources"]["main"][0][0]["node"] == (
        "Evaluate PyTorch Model"
    )
