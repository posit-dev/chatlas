from chatlas._provider import match_model_id


def test_match_model_id_exact():
    assert match_model_id("gpt-5", ["gpt-5", "gpt-5-mini"]) == 0


def test_match_model_id_no_match():
    assert match_model_id("gpt-5", ["gpt-5-mini", "gpt-4"]) is None


def test_match_model_id_strips_ollama_latest_tag():
    assert match_model_id("llama3.2:latest", ["llama3.2", "qwen3"]) == 0


def test_match_model_id_exact_match_wins_over_stripping():
    ids = ["qwen3:latest", "qwen3"]
    assert match_model_id("qwen3:latest", ids) == 0


def test_match_model_id_matches_google_resource_prefix():
    ids = ["models/gemini-2.5-flash", "models/gemini-2.5-pro"]
    assert match_model_id("gemini-2.5-flash", ids) == 0


def test_match_model_id_ambiguous_prefix_match_returns_none():
    ids = ["openai/gpt-5", "anthropic/gpt-5"]
    assert match_model_id("gpt-5", ids) is None


def test_match_model_id_matches_dated_anthropic_snapshot():
    ids = ["claude-opus-4-1", "claude-sonnet-4-5-20250929", "claude-haiku-4-5"]
    assert match_model_id("claude-sonnet-4-5", ids) == 1


def test_match_model_id_picks_most_recent_snapshot():
    ids = [
        "claude-sonnet-4-5-20250101",
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-5-20250601",
    ]
    assert match_model_id("claude-sonnet-4-5", ids) == 1


def test_match_model_id_ignores_non_date_suffix():
    # `claude-sonnet-4-5-latest` doesn't look like a dated snapshot, so it's
    # not treated as a match for `claude-sonnet-4-5`.
    assert match_model_id("claude-sonnet-4-5", ["claude-sonnet-4-5-latest"]) is None
