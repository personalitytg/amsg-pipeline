"""Minimal usage example: run the pipeline on synthetic data, no network.

Run from the repository root:
    python examples/quickstart.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from amsg.config import DEFAULT_CONFIG  # noqa: E402
from amsg.demo import generate_demo_series  # noqa: E402
from amsg.pipeline import make_run_dir, run_pipeline  # noqa: E402


def main() -> None:
    sources, expected_event_window = generate_demo_series(seed=7)

    config = dict(DEFAULT_CONFIG)
    config["top_p"] = max(config["top_p"], 0.1)
    config["null_shifts_count"] = min(config["null_shifts_count"], 30)

    run_dir = make_run_dir(REPO_ROOT / "runs")
    results, events = run_pipeline(sources, config, run_dir, return_events=True)

    print(f"Run directory: {run_dir}")
    print(f"Synthetic event was injected at index range: {expected_event_window}")

    if events:
        top = sorted(events, key=lambda evt: evt.event_score, reverse=True)[0]
        print(
            f"Top event: id={top.event_id} "
            f"score={top.event_score:.3f} "
            f"nms={top.best_nms:.3f} "
            f"p_value={top.best_p_value:.3f}"
        )
    elif results:
        top = results[0]
        print(
            f"Top candidate: {top.anchor_source_id} -> {top.other_source_id} "
            f"window={top.window_size} nms={top.nms:.3f} p_value={top.p_value:.3f}"
        )
    else:
        print("No candidates found.")


if __name__ == "__main__":
    main()
