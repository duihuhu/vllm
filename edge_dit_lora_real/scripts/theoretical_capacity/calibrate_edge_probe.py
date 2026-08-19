#!/usr/bin/env python3
"""Record a real, read-only Jetson environment probe without model execution."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from common import OUTPUT_ROOT, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="100.119.106.3")
    parser.add_argument("--user", default="test")
    parser.add_argument("--password-env", default="EDGE_SSH_PASSWORD")
    args = parser.parse_args()
    password = os.environ.get(args.password_env)
    command = (
        "cd /mnt/ssd/cyn/vllm && "
        "source .venv-vllm-jetson/bin/activate && "
        "printf 'pwd='; pwd; printf 'python='; which python; python --version; "
        "printf 'memory\\n'; free -b; printf 'nvpmodel\\n'; "
        "nvpmodel -q 2>&1 | head -20; printf 'tegrastats\\n'; "
        "timeout 2 tegrastats --interval 500 2>&1 | head -4; "
        "printf 'disk\\n'; df -B1 /mnt/ssd | tail -1"
    )
    env = os.environ.copy()
    env["DISPLAY"] = ":99"
    env["SSH_ASKPASS_REQUIRE"] = "force"
    askpass = "/tmp/theoretical_capacity_askpass.sh"
    if password:
        with open(askpass, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\nprintf '%s\\n' \"$EDGE_SSH_PASSWORD\"\n")
        os.chmod(askpass, 0o700)
        env["SSH_ASKPASS"] = askpass
        env["EDGE_SSH_PASSWORD"] = password
    else:
        env["SSH_ASKPASS"] = "/nonexistent/theoretical_capacity_askpass"
    try:
        result = subprocess.run(
            [
                "setsid",
                "-w",
                "ssh",
                "-o",
                "PreferredAuthentications=password",
                "-o",
                "PubkeyAuthentication=no",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=10",
                f"{args.user}@{args.host}",
                command,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        Path(askpass).unlink(missing_ok=True)
    payload = {
        "host": args.host,
        "user": args.user,
        "command": command,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "authentication": "password_via_ssh_askpass" if password else "unavailable",
        "source": "measured" if result.returncode == 0 else "blocked",
        "scope": "read-only environment, memory, nvpmodel, and tegrastats probe",
        "formal_python_requirement": ".venv-vllm-jetson/bin/python",
    }
    write_json(OUTPUT_ROOT / "edge_probe.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
