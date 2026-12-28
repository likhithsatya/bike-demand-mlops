"""One turn of the maintenance loop, for a scheduler such as cron: check the running service, retrain if needed.

python -m demand.cycle http://127.0.0.1:8000
"""

import json
import os
import sys
import urllib.request


def call(base: str, path: str, method: str = "GET") -> dict:
    if not base.startswith(("http://", "https://")):
        raise ValueError("The address must start with http:// or https://")
    request = urllib.request.Request(base.rstrip("/") + path, method=method)  # noqa: S310
    request.add_header("X-API-Key", os.getenv("DEMAND_API_KEY", ""))
    with urllib.request.urlopen(request, timeout=600) as response:  # noqa: S310  # nosec B310: scheme checked above
        return json.load(response)


def main(base: str) -> dict:
    health = call(base, "/monitor")
    print(json.dumps(health))
    if health["status"] != "retrain":
        return health
    outcome = call(base, "/retrain", "POST")
    print(json.dumps(outcome))
    return outcome


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000")
