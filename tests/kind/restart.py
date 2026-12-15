import json
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

kubectl = sys.argv[1:]
smoke_script = Path(__file__).with_name("check_api.py").read_text()


def run(*args: str, script: str | None = None) -> str:
    return subprocess.check_output([*kubectl, *args], input=script, text=True)


def pod_names() -> set[str]:
    result = json.loads(run("get", "pods", "-l", "app=retailai-api", "-o", "json"))
    return {pod["metadata"]["name"] for pod in result["items"]}


def predict(pod: str) -> dict:
    return json.loads(run("exec", "-i", pod, "--", "python", "-", script=smoke_script))


run("rollout", "status", "deployment/retailai-api", "--timeout=180s")
original = pod_names()
if not original:
    raise RuntimeError("Scale the RetailAI Deployment to at least one replica before testing")

victim = sorted(original)[0]
before = predict(victim)

run("delete", "pod", victim, "--timeout=60s")
survivors = original - {victim}

if survivors:
    assert predict(sorted(survivors)[0]) == before, "The surviving pod did not serve the same prediction"

deadline = monotonic() + 180

while not (new_pods := pod_names() - original):
    if monotonic() >= deadline:
        raise RuntimeError("The Deployment did not create a replacement pod")
    sleep(2)

replacement = sorted(new_pods)[0]
run("wait", "--for=condition=Ready", f"pod/{replacement}", "--timeout=180s")
run("rollout", "status", "deployment/retailai-api", "--timeout=180s")

assert predict(replacement) == before, "Prediction changed after pod replacement"
print(f"{replacement} replaced {victim} and served the same prediction for run {before['dataset_run_id']}")
