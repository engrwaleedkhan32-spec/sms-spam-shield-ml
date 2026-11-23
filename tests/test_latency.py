"""Project-specific CI gate: p95 single-message inference latency < 100 ms (pytest-benchmark).

Run with: pytest -m latency   (set SPAMSHIELD_REQUIRE_ARTEFACT=1 in CI so a missing model fails).
"""

import itertools
import os

import numpy as np
import pytest

from spamshield import config, registry, service

pytestmark = pytest.mark.latency

MESSAGES = [
    "ok see you at the station tonight",
    "WINNER!! You have won a 1000 pound prize. Call 09061701461 now to claim your reward",
    "Hi, I'm running 10 minutes late. Start without me and I'll grab the tickets on the way.",
    "FR33 c4sh pr1ze! Cl4im y0ur w1nnings n0w at www.claim-prize.example",
    "Your card ending 4417 was used for 23.50 pounds at Tesco. If this wasn't you, call us.",
    "Free entry in this week's competition! Text WIN to 80086 to enter. 18+ only " * 8,  # ~600 chars
]


@pytest.fixture(scope="module")
def real_artefact():
    try:
        return registry.load_artefact()
    except registry.ArtefactError as exc:
        if os.environ.get("SPAMSHIELD_REQUIRE_ARTEFACT") == "1":
            pytest.fail(f"Latency gate needs a committed model artefact: {exc}")
        pytest.skip(f"no model artefact available: {exc}")


@pytest.mark.parametrize("explain", [False, True], ids=["predict", "predict+explain"])
def test_p95_latency_under_budget(benchmark, real_artefact, explain):
    model, _ = real_artefact
    cycle = itertools.cycle(MESSAGES)

    def one_request():
        service.analyse(model, next(cycle), explain=explain, log=False)

    benchmark.pedantic(one_request, rounds=300, iterations=1, warmup_rounds=20)
    assert benchmark.stats is not None, "benchmark disabled: the latency gate must run"
    timings = np.asarray(benchmark.stats.stats.data)
    p95 = float(np.percentile(timings, 95))
    benchmark.extra_info["p95_ms"] = round(p95 * 1000, 3)
    assert p95 < config.LATENCY_BUDGET_S, f"p95 {p95 * 1000:.1f} ms exceeds the 100 ms budget"
