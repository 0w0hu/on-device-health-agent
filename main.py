import argparse
import json
from datetime import date, timedelta

from data_parser import parse_export
from aggregator import build_summary
from agent import analyze


def main():
    parser = argparse.ArgumentParser(
        description="Apple Watch Recovery Agent — local inference via mimOE"
    )
    parser.add_argument(
        "--date",
        default=(date.today() - timedelta(days=1)).isoformat(),
        help="Target date YYYY-MM-DD (default: yesterday)",
    )
    parser.add_argument(
        "--export",
        default="sample_data/sample_export.xml",
        help="Path to Apple Health export.xml (default: sample_data/sample_export.xml)",
    )
    args = parser.parse_args()
    target_date = date.fromisoformat(args.date)

    print(f"\nParsing Apple Watch data for {target_date}...")
    parsed = parse_export(args.export, target_date)

    print("Aggregating daily metrics and computing 7-day baseline...")
    summary = build_summary(parsed, target_date)

    print(f"Sending to local Qwen3-4B via mimOE...\n")
    try:
        insight = analyze(summary)
    except ConnectionError:
        print(
            "ERROR: Cannot connect to mimOE endpoint.\n"
            "Steps to fix:\n"
            "  1. Open mimOE Studio\n"
            "  2. Go to Model View → select Qwen3-4B → click Load\n"
            "  3. Click the API button and copy the base URL\n"
            "  4. Update MIMOE_BASE_URL in config.py to match\n"
        )
        return

    print("=" * 55)
    print(f"  RECOVERY ASSESSMENT — {target_date}")
    print("=" * 55)
    print(json.dumps(insight.model_dump(), indent=2, ensure_ascii=False))
    print()


if __name__ == "__main__":
    main()
