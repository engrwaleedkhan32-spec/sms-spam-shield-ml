"""Post-deployment smoke test: python scripts/smoke_url.py https://your-app-url"""

import sys
import time
import urllib.request


def main(url: str) -> int:
    url = url.rstrip("/")
    for attempt in range(12):
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=10) as r:  # noqa: S310
                if r.status == 200:
                    print(f"OK: {url} is healthy")
                    return 0
        except OSError as exc:
            print(f"attempt {attempt + 1}: {exc}")
        time.sleep(10)
    print("FAILED: app did not become healthy")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
