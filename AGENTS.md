# AGENTS.md

This file provides guidance to coding agents (Claude Code, Codex, etc.) when working with code in this repository.

## Project Architecture

### Typing Best Practices

This project prioritizes strong typing that leverages provider SDK types directly:

- **Use provider SDK types**: Import and use types from `openai.types`, `anthropic.types`, `google.genai.types`, etc. rather than creating custom TypedDicts or dataclasses that mirror them. This ensures compatibility with SDK updates and provides better IDE support.
- **Use `@overload` for provider-specific returns**: When a method returns different types based on a provider argument, use `@overload` with `Literal` types to give callers precise return type information.
- **Explore SDK types interactively**: Use `python -c "from <sdk>.types import <Type>; print(<Type>.__annotations__)"` to inspect available fields and nested types when implementing provider-specific features.

## Pointers to lazily-loaded context

- Testing and VCR cassette workflow: `tests/CLAUDE.md`
- Building and publishing the docs: `docs/CLAUDE.md`
- Adding a new LLM provider: the `adding-a-provider` skill (`.claude/skills/adding-a-provider/`)

These files are part of the change, not afterthoughts. When a change makes any of them stale (e.g., new required arguments on `Provider` methods, a different way for `Chat*()` constructors to build a `Chat`, a renamed base class, a new test workflow), update them in the same PR. Before finishing such a change, grep `.claude/skills/` and the `CLAUDE.md`/`AGENTS.md` files for the names you touched.

## Writing docs, changelog entries, and PR descriptions

AI-written docs in this repo tend to over-explain. This is the most common review correction.

- Public docstrings describe the common case. When a change handles an edge case, don't let that case take over the docstring.
- Private helpers (and config files like `pyproject.toml`) get no docstrings or comments unless they explain a non-obvious why.
- Changelog: one or two sentences about the value to users, ending with `(#PR)`. Within each section (New features / Improvements / Changes / Bug fixes), order entries from most to least important. Never mention ellmer: each entry must make sense on its own. For a stack of related PRs, consider one combined entry.
- PR descriptions: a few sentences on the problem and what happens now. No probe tables, no list of every test case, nothing a reviewer can read off the diff.
- Keep diffs focused: no reordering, reformatting, or renaming that the change doesn't need.

## Aligning with ellmer

chatlas is the Python equivalent of the R package ellmer, whose source is in the sibling directory `../ellmer` (it has its own `CLAUDE.md` with a useful overview). Before implementing a feature or fix, check whether it already exists in ellmer and how it's done there.

- By default, match ellmer. Any deviation needs a stated reason. Known intentional deviations:
  - `chatlas.ChatOpenAI()` uses the Responses API, while `ellmer::chat_openai()` uses Completions. The counterparts are `ellmer::chat_openai_responses()` and `chatlas.ChatOpenAICompletions()`.
  - `.chat_structured()` sends registered tools by default (`include_tools=False` opts out).
- Any claim about what ellmer does, or used to do, must cite a file, function, or commit in `../ellmer`. Don't infer it from memory or code comments.
- Third-party packages must be able to write a provider using only chatlas's public API. Don't make the provider contract depend on private modules.

## Design principles

- Don't add niche or workaround parameters to every `Chat*()` constructor. Find a home on the model, the provider, or the method.
- Avoid workarounds that rely on SDK internals and will break silently. If one is unavoidable, keep it minimal and comment why.
- No persistent background event loops for bridging sync and async: Shiny runs its own loop. The one exception is a held MCP session (`LoopThread` in `_utils.py`): its loop belongs to that one session, closes with it, and nothing on it is used from another loop.
- Defaults should favor what works best on frontier models, with an opt-out, rather than the lowest common denominator.
- Before making something public, ask whether users really need it. Top-level `chatlas` exports are things users construct or call directly; types used for annotations go in `chatlas.types`.
- Keep provider-specific value conversions (e.g. reasoning effort to provider parameter) strongly typed and in that provider's module.

## Verifying provider behavior

Provider APIs change, and code comments and old PR text go stale. Before a decision that depends on what a provider supports:

- Run a small live probe the way a user would (a `Chat*()` plus a pydantic model), not a hand-built request.
- Report what you verified separately from what you inferred.
- Credentials: most API keys are in the environment. Bedrock needs the user to refresh AWS credentials, so ask. Ollama runs locally.
- A test that guards a provider limitation should fail with a clear message once the provider gains support.

## Downstream packages

shinychat (`../shinychat`) and querychat (`../querychat`) depend on chatlas, including some private attributes. Before removing or renaming attributes or changing behavior, grep both and report what would break.

## Workflow

- The full test suite takes 3+ minutes. Run targeted tests plus `ruff` and `pyright`, then push and let CI do the rest. Getting a clean draft up for review comes first.
- PRs are often stacked. When rebasing a stack onto `origin/main`, flag any conflict that wasn't mechanical and say why. Every PR in the stack must end up clean.
- To finish a PR: open it, then run a Copilot review loop (fix or push back, reply, re-request review until it comes back clean). Don't start your own review subagents or post review comments unless asked.
- On long autonomous runs, post short recaps of what's done and what's left.
- If ellmer or chatlas issues or PRs are referenced, use the `gh` CLI for context. They live at `tidyverse/ellmer` and `posit-dev/chatlas`.
