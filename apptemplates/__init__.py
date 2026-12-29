"""Four small, working templates for AI application code.

    from apptemplates import Chatbot, VectorIndex, answer, classify, extract, get_llm

Every template runs offline with the mock provider and switches to a real
model when ``AI_PROVIDER`` and the matching key are set.
"""

from .chatbot import Chatbot
from .classify import Classification, classify, classify_rules
from .extract import extract
from .llm import AnthropicChat, LLM, LLMError, Message, MockChat, OpenAIChat, get_llm
from .rag import Chunk, Hit, VectorIndex, answer, chunk_text, embed, load_documents

__all__ = [
    "AnthropicChat",
    "Chatbot",
    "Chunk",
    "Classification",
    "Hit",
    "LLM",
    "LLMError",
    "Message",
    "MockChat",
    "OpenAIChat",
    "VectorIndex",
    "answer",
    "chunk_text",
    "classify",
    "classify_rules",
    "embed",
    "extract",
    "get_llm",
    "load_documents",
]

__version__ = "0.1.0"
