---
name: adding-a-provider
description: Use when adding a new LLM provider to chatlas (a new `Chat<Name>()` / `<Name>Provider` in `chatlas/_provider_*.py`) — covers the research phase, class and function structure, the standard test set, VCR cassette recording, and package integration.
---

# Adding New Providers

When implementing a new LLM provider, follow this systematic approach:

## 1. Research Phase
- **Check ellmer first**: Look in `../ellmer/R/provider-*.R` for existing implementations
- **Identify base provider**: Most providers inherit from either `OpenAICompletionsProvider` (for OpenAI-compatible APIs) or implement `Provider` directly
- **Check existing patterns**: Review similar providers in `chatlas/_provider_*.py`

## 2. Implementation Steps
1. **Create provider file**: `chatlas/_provider_[name].py`
   - Use PascalCase for class names (e.g., `MistralProvider`)
   - Use snake_case for function names (e.g., `ChatMistral`)
   - Follow existing docstring patterns with Prerequisites, Examples, Parameters, Returns sections

2. **Provider class structure**:
   ```python
   class [Name]Provider(OpenAICompletionsProvider):  # or Provider if custom
       def __init__(self, ...):  # no `model` argument
           super().__init__(...)
           # Provider-specific initialization

       def _chat_perform_args(
           self, stream, turns, tools, data_model=None, kwargs=None, *, model: Model
       ):
           kwargs = super()._chat_perform_args(
               stream, turns, tools, data_model, kwargs, model=model
           )
           # Apply provider-specific modifications
           return kwargs
   ```
   A provider is *who* you're talking to (endpoint, client, credentials); the
   `Model` is *what* you're asking for (name, params, extra request args), and
   it belongs to the `Chat`. Never store the model name on the provider:
   anything model-dependent (e.g., "is this a reasoning model?") reads
   `model.name` from the `model` argument on each call.

3. **Chat function**: the model goes to `Chat()`, not to the provider. Without
   `model=`, `Chat()` raises `ValueError`.
   ```python
   def Chat[Name](
       *,
       system_prompt: Optional[str] = None,
       model: Optional[str | Model] = None,
       api_key: Optional[str] = None,
       base_url: str = "https://...",
       seed: int | None | MISSING_TYPE = MISSING,
       kwargs: Optional["ChatClientArgs"] = None,
   ) -> Chat["SubmitInputArgs", ChatCompletion]:
       # A name, a `Model` (name plus settings), or None for the default.
       model = as_model(model, default="...")
       ...
       return Chat(
           provider=[Name]Provider(api_key=api_key, base_url=base_url, seed=seed, kwargs=kwargs),
           model=model,
           system_prompt=system_prompt,
       )
   ```

## 3. Testing Setup
1. **Create test file**: `tests/test_provider_[name].py`
2. **Add environment variable skip pattern**:
   ```python
   import os
   import pytest

   do_test = os.getenv("TEST_[NAME]", "true")
   if do_test.lower() == "false":
       pytest.skip("Skipping [Name] tests", allow_module_level=True)
   ```
3. **Add VCR support** (for most providers):
   ```python
   @pytest.mark.vcr
   def test_[name]_simple_request():
       ...
   ```
   For async tests, put `@pytest.mark.vcr` before `@pytest.mark.asyncio`.
4. **Use standard test patterns**:
   - `test_[name]_simple_request()`
   - `test_[name]_simple_streaming_request()`
   - `test_[name]_respects_turns_interface()`
   - `test_[name]_tool_variations()` (if supported)
   - `test_data_extraction()`
   - `test_[name]_images()` (if vision supported)
5. **Record VCR cassettes**:
   ```bash
   # Set real API key, then record
   export [PROVIDER]_API_KEY="..."
   uv run pytest tests/test_provider_[name].py -v --record-mode=rewrite
   ```

## 4. Package Integration
1. **Update `chatlas/__init__.py`**:
   - Add import: `from ._provider_[name] import Chat[Name]`
   - Add to `__all__` tuple: `"Chat[Name]"`

2. **Run validation**:
   ```bash
   uv run pyright chatlas/_provider_[name].py
   uv run pytest tests/test_provider_[name].py -v  # Replays VCR cassettes
   uv run python -c "from chatlas import Chat[Name]; print('Import successful')"
   make check-vcr-secrets  # Ensure no secrets leaked in cassettes
   ```

## 5. Provider-Specific Customizations

**OpenAI-Compatible Providers**:
- Inherit from `OpenAICompletionsProvider`
- Override `_chat_perform_args()` for API differences
- Common customizations: remove `stream_options`, adjust parameter names, modify headers

**Custom API Providers**:
- Inherit from `Provider` directly
- Implement all abstract methods: `chat_perform()`, `chat_perform_async()`, `stream_content()`, `stream_merge_chunks()`, etc.
- `chat_perform()`, `chat_perform_async()`, `value_cost()`, `token_count()`, `token_count_async()`, and `batch_submit()` receive the chat's `Model` as a keyword-only `model` argument; use it rather than any stored state
- Handle model-specific response formats
- If `data_model` uses a private tool call, still honor `stream=True`: `stream_turn()` must turn that call into `ContentJson`, as `value_turn()` does. `Chat` then yields the JSON as a single chunk at the end of the stream.

**Optional hooks (telemetry)**: a provider works without these, but its OpenTelemetry spans and metrics are thinner. OpenAI-compatible providers inherit most of them.
- `base_url`: pass the resolved endpoint to `Provider.__init__()` so spans get `server.address`/`server.port`.
- `value_reasoning_tokens()`: if the API reports reasoning tokens separately from output tokens.
- `value_reasoning_level()`: if the API takes a reasoning effort level; return the value exactly as the request sends it.
- `structured_output_tool()`: if `data_model` is implemented through a private tool call rather than native structured output.

**Model-dependent API flavors** (rare): if different models need different
APIs behind one `Chat[Name]()`, override `set_model()` to return the provider
instance to use for the new model name. See `ChatPosit()`.

## 6. Common Patterns
- **Environment variables**: Use `[PROVIDER]_API_KEY` format
- **Default models**: Use provider's recommended general-purpose model
- **Seed handling**: `seed = 1014 if is_testing() else None` when MISSING
- **Error handling**: Provider APIs often return different error formats
- **Rate limiting**: Consider implementing client-side throttling for providers that need it

## 7. Documentation Requirements
- Include provider description and prerequisites
- Document known limitations (tool calling, vision support, etc.)
- Provide working examples with environment variable usage
- Note any special model requirements (e.g., vision models for images)
