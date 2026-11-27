import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def test_workflow_assets_have_no_embedded_credentials():
    for path in (ROOT / "workflows/n8n").glob("*.json"):
        workflow = json.loads(path.read_text())
        assert workflow["active"] is False
        for node in workflow["nodes"]:
            assert "credentials" not in node
            if node["type"] == "n8n-nodes-base.httpRequest":
                assert node["parameters"]["genericAuthType"] == "httpHeaderAuth"
        names = {node["name"] for node in workflow["nodes"]}
        for source, connection in workflow["connections"].items():
            assert source in names
            for branch in connection["main"]:
                for edge in branch:
                    assert edge["node"] in names

def test_docker_configuration_exists():
    assert (ROOT / "Dockerfile").is_file()
    assert (ROOT / "compose.yaml").is_file()
    assert ".env" in (ROOT / ".dockerignore").read_text().splitlines()
