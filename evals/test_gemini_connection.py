import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.llm_agent import interpret_with_llm_agent
from app.config import settings
from tests.test_grid_transformer import create_mock_grid


def main():
    api_key = settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    print("=" * 60)
    print("BEAT AGENT: GEMINI CONNECTION & TOOL-CALLING TEST")
    print("=" * 60)
    print(f"Provider: {settings.llm_provider}")
    print(f"Model:    {settings.llm_model}")
    print(f"API Key:  {'CONFIGURED (' + api_key[:6] + '...)' if api_key else 'NOT FOUND'}")
    print("-" * 60)

    if not api_key:
        print("❌ No GEMINI_API_KEY found in .env or environment!")
        print("👉 Open beat-agent/.env and add:")
        print("   GEMINI_API_KEY=AIzaSy...")
        print("=" * 60)
        sys.exit(1)

    print("Sending prompt: 'Cut beat 1-32 and repeat it twice.'")
    grid = create_mock_grid(num_bars=32, bpm=120.0)
    result = interpret_with_llm_agent("Cut beat 1-32 and repeat it twice.", grid)

    if result:
        op, err, special = result
        print("✔ Success! Live Gemini model returned:")
        print(f"   - Operation: {op}")
        print(f"   - Error/Pushback: {err}")
        print(f"   - Special: {special}")
    else:
        print("❌ LLM agent returned None (check API key validity or model name).")

    print("-" * 60)
    print("Sending pushback test: 'Chop out the boring part.'")
    result_pb = interpret_with_llm_agent("Chop out the boring part.", grid)
    if result_pb:
        op, err, special = result_pb
        print("✔ Success! Gemini correctly pushed back:")
        print(f"   - Pushback Reason: {err}")
    print("=" * 60)


if __name__ == "__main__":
    main()
