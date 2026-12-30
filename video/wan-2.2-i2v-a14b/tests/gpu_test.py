"""Real GPU test against a deployed RunPod endpoint. Standard library only.

    RUNPOD_API_KEY=... python tests/gpu_test.py <ENDPOINT_ID> [job.json] [out.mp4]

Submits the job (default: test_input.json), waits, saves the MP4 and prints the
measurements to record in the README. Fails if the result came from MOCK_MODE.
"""

import base64
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def call(path, body=None):
    request = urllib.request.Request(
        f"https://api.runpod.ai/v2/{path}",
        data=json.dumps(body).encode() if body else None,
        headers={"Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    endpoint = sys.argv[1]
    payload = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "test_input.json"
    target = Path(sys.argv[3] if len(sys.argv) > 3 else "gpu-test.mp4")

    job_id = call(f"{endpoint}/run", json.loads(payload.read_text()))["id"]
    print(f"Submitted {job_id}")
    status = None
    while True:
        job = call(f"{endpoint}/status/{job_id}")
        if job["status"] != status:
            status = job["status"]
            print(f"{time.strftime('%H:%M:%S')} {status}", flush=True)
        if status not in {"IN_QUEUE", "IN_PROGRESS"}:
            break
        time.sleep(10)
    if status != "COMPLETED":
        sys.exit(f"Job ended as {status}: {job.get('error')}")

    output = job["output"]
    if output["mock"]:
        sys.exit("The endpoint runs with MOCK_MODE=1; this is not a real test")
    if "video_base64" in output:
        data = base64.b64decode(output.pop("video_base64"))
    else:
        with urllib.request.urlopen(output.pop("video_url"), timeout=120) as response:
            data = response.read()
    if len(data) != output["size_bytes"] or data[4:8] != b"ftyp":
        sys.exit("The downloaded file is not the MP4 the worker reported")
    target.write_bytes(data)
    print(f"Saved {target} ({len(data)} bytes). Play it before recording the result.")
    print(json.dumps({"delay_ms": job.get("delayTime"), "execution_ms": job.get("executionTime"), **output}, indent=2))


if __name__ == "__main__":
    main()
