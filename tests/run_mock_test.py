"""Run the harness end to end against the mock model + mock evaluator.

Starts the mock model server (port 18080) and the harness (port 18765,
env pointing at the mock model), then runs the mock evaluator, which
connects to the harness, sends a mock task, and checks the deliverable
and the done frame. Exits 0 on PASS, 1 on FAIL.

Run from the harness repo root:  python3 tests/run_mock_test.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VENV = os.path.join(ROOT, ".mock-venv")


def main():
    # A venv with openai + websockets for the harness under test.
    if not os.path.exists(VENV):
        subprocess.run(
            [sys.executable, "-m", "venv", VENV], check=True
        )
        subprocess.run(
            [os.path.join(VENV, "bin", "pip"), "install", "-q",
             "openai==3.26.1", "websockets==15.0.1"],
            check=True,
        )
    env = dict(os.environ)
    env.update({
        "OPENAI_BASE_URL": "http://127.0.0.1:18080/v1",
        "OPENAI_API_KEY": "mock-key",
        "MODEL_NAME": "mock-model",
        "MODEL_API": "openai-compatible/mock-model",
        "PORT": "18765",
        "PYTHONPATH": ROOT,
    })
    model = subprocess.Popen(
        [sys.executable, os.path.join(HERE, "mock_model.py"), "18080"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    harness = subprocess.Popen(
        [os.path.join(VENV, "bin", "python"),
         os.path.join(ROOT, "serve.py")],
        env=env, cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        time.sleep(3)  # let both servers listen
        result = subprocess.run(
            [os.path.join(VENV, "bin", "python"),
             os.path.join(HERE, "mock_eval.py"), "18765"],
            capture_output=True, text=True, timeout=320,
        )
        print(result.stdout)
        if result.stderr:
            print("mock_eval stderr:", result.stderr[-2000:])
        return result.returncode
    finally:
        harness.terminate()
        model.terminate()
        try:
            out, _ = harness.communicate(timeout=10)
            print("--- harness stdout/stderr (tail) ---")
            print("\n".join(out.splitlines()[-30:]))
        except subprocess.TimeoutExpired:
            harness.kill()


if __name__ == "__main__":
    sys.exit(main())
