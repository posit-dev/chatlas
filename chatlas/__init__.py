from . import types
from ._auto import ChatAuto
from ._batch_chat import (
    batch_chat,
    batch_chat_completed,
    batch_chat_structured,
    batch_chat_text,
)
from ._chat import Chat
from ._content import (
    ContentToolRequest,
    ContentToolResult,
)
from ._content_document import content_document_file, content_document_url
from ._content_image import content_image_file, content_image_plot, content_image_url
from ._content_pdf import content_pdf_file, content_pdf_url
from ._content_video import content_video_file, content_video_youtube
from ._files import FileManager
from ._interpolate import interpolate, interpolate_file
from ._parallel import parallel_chat, parallel_chat_structured, parallel_chat_text
from ._prices import update_model_prices
from ._provider import Provider
from ._provider_anthropic import ChatAnthropic, ChatBedrockAnthropic
from ._provider_bedrock import ChatBedrock
from ._provider_cloudflare import ChatCloudflare
from ._provider_databricks import ChatDatabricks
from ._provider_deepseek import ChatDeepSeek
from ._provider_github import ChatGithub
from ._provider_google import ChatGoogle, ChatVertex
from ._provider_groq import ChatGroq
from ._provider_huggingface import ChatHuggingFace
from ._provider_llamacpp import ChatLlamaCpp
from ._provider_lmstudio import ChatLMStudio
from ._provider_mistral import ChatMistral
from ._provider_ollama import ChatOllama
from ._provider_openai import ChatOpenAI
from ._provider_openai_azure import ChatAzureOpenAI, ChatAzureOpenAICompletions
from ._provider_openai_completions import ChatOpenAICompletions
from ._provider_openrouter import ChatOpenRouter
from ._provider_perplexity import ChatPerplexity
from ._provider_portkey import ChatPortkey
from ._provider_posit import ChatPosit
from ._provider_snowflake import ChatSnowflake
from ._round import Round
from ._stream_controller import StreamController
from ._tokens import token_usage
from ._tool_context import tool_context, with_tool_context
from ._tools import Tool, ToolBuiltIn, ToolRejectError
from ._tools_builtin import tool_web_fetch, tool_web_search
from ._turn import AssistantTurn, SystemTurn, Turn, UserTurn

try:
    from ._version import version as __version__
except ImportError:  # pragma: no cover
    __version__ = "0.0.0"  # stub value for docs

__all__ = (
    "batch_chat",
    "batch_chat_completed",
    "batch_chat_structured",
    "batch_chat_text",
    "parallel_chat",
    "parallel_chat_structured",
    "parallel_chat_text",
    "ChatAnthropic",
    "ChatAuto",
    "ChatBedrock",
    "ChatBedrockAnthropic",
    "ChatCloudflare",
    "ChatDatabricks",
    "ChatDeepSeek",
    "ChatGithub",
    "ChatGoogle",
    "ChatGroq",
    "ChatHuggingFace",
    "ChatLlamaCpp",
    "ChatLMStudio",
    "ChatMistral",
    "ChatOllama",
    "ChatOpenAICompletions",
    "ChatOpenAI",
    "ChatOpenRouter",
    "ChatAzureOpenAI",
    "ChatAzureOpenAICompletions",
    "ChatPerplexity",
    "ChatPortkey",
    "ChatPosit",
    "ChatSnowflake",
    "ChatVertex",
    "Chat",
    "content_document_file",
    "content_document_url",
    "content_image_file",
    "content_image_plot",
    "content_image_url",
    "content_pdf_file",
    "content_pdf_url",
    "content_video_file",
    "content_video_youtube",
    "ContentToolRequest",
    "ContentToolResult",
    "FileManager",
    "interpolate",
    "interpolate_file",
    "Provider",
    "Round",
    "StreamController",
    "update_model_prices",
    "token_usage",
    "Tool",
    "ToolBuiltIn",
    "ToolRejectError",
    "tool_context",
    "with_tool_context",
    "tool_web_fetch",
    "tool_web_search",
    "Turn",
    "UserTurn",
    "SystemTurn",
    "AssistantTurn",
    "types",
)

# Rebuild content models to resolve forward references to ToolAnnotation
ContentToolRequest.model_rebuild()
ContentToolResult.model_rebuild()
