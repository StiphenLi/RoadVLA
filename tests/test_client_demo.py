from pathlib import Path

from scripts.run_demo_examples import load_demo_examples


def test_client_demo_contains_three_valid_examples() -> None:
    examples = load_demo_examples(Path("data/demo-nuscenes/examples.json"), 12)

    assert [example["command"] for example in examples] == [
        "follow_lane",
        "turn_left",
        "turn_right",
    ]
