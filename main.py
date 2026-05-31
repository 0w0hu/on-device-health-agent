import argparse
import re
import sys

import openai

from agent import RecoveryAgent

_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks. If the tag was never closed (model hit
    max_tokens mid-thought), strip everything from <think> to end of string."""
    text = _THINK_RE.sub('', text)
    open_idx = text.find('<think>')
    if open_idx != -1:
        text = text[:open_idx]
    return text.strip()


def main():
    parser = argparse.ArgumentParser(
        description="Apple Watch Recovery Agent — conversational health advisor via mimOE"
    )
    parser.add_argument(
        "--export",
        default="sample_data/sample_export.xml",
        help="Path to Apple Health export.xml (default: sample_data/sample_export.xml)",
    )
    args = parser.parse_args()

    try:
        agent = RecoveryAgent(export_path=args.export)
    except FileNotFoundError:
        print(
            f"ERROR: Export file not found: {args.export}\n"
            "To export from Apple Health:\n"
            "  iPhone → Health app → Profile icon → Export All Health Data\n"
            "  Unzip → find apple_health_export/export.xml\n"
        )
        sys.exit(1)

    print("Apple Watch Recovery Agent")
    print("Ask about your health data, e.g. 'how was my sleep yesterday?'")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "bye"):
            print("Goodbye!")
            break

        try:
            response = agent.chat(user_input)
        except (openai.APIConnectionError, ConnectionError):
            print(
                "ERROR: Cannot connect to mimOE endpoint.\n"
                "  1. Open mimOE Studio\n"
                "  2. Model View → select Qwen3-4B → click Load\n"
            )
            continue

        display = _strip_think(response)
        print(f"\nAgent: {display}\n")


if __name__ == "__main__":
    main()
