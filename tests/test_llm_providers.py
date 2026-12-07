"""LLM provider tests (LangChain OpenAI / Cohere).

Unit tests use fake LangChain models, so no network or API keys are needed.
Live tests run only when OPENAI_API_KEY / COHERE_API_KEY are set.
"""
import asyncio
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from helpers import Settings
from stores.llm.LLMEnums import DocumentTypeEnum, RoleEnums
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.llm.providers.CohereProvider import CohereProvider
from stores.llm.providers.LangChainProvider import LangChainProvider
from stores.llm.providers.OpenAIProvider import OpenAIProvider


def run(coro):
    return asyncio.run(coro)


# ───────────────────────────── fakes ─────────────────────────────

class FakeChat:
    def __init__(self, model_id, temperature, max_tokens, content="pong"):
        self.model_id, self.temperature, self.max_tokens = model_id, temperature, max_tokens
        self.content = content
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.content)

    async def ainvoke(self, messages):
        return self.invoke(messages)


class FakeEmbeddings:
    """Vector = [len(text), 0, 0]; records which method / batch was used."""

    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(("documents", list(texts)))
        return [[float(len(t)), 0.0, 0.0] for t in texts]

    def embed_query(self, text):
        self.calls.append(("query", text))
        return [float(len(text)), 1.0, 0.0]

    async def aembed_documents(self, texts):
        return self.embed_documents(texts)

    async def aembed_query(self, text):
        return self.embed_query(text)


class FakeProvider(LangChainProvider):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.built_chats = []
        self.fake_embeddings = FakeEmbeddings()
        self.chat_content = "pong"

    def _build_chat(self, model_id, temperature, max_tokens):
        chat = FakeChat(model_id, temperature, max_tokens, self.chat_content)
        self.built_chats.append(chat)
        return chat

    def _build_embeddings(self, model_id):
        return self.fake_embeddings


def provider(**kw):
    p = FakeProvider(**kw)
    p.set_generation_model("gen-1")
    p.set_embedding_model("emb-1", 3)
    return p


# ───────────────────────────── generation ─────────────────────────────

def test_generate_text_returns_the_reply_and_applies_defaults():
    p = provider(default_generation_max_output_tokens=300, default_generation_temperature=0.4)
    assert p.generate_text("ping") == "pong"
    chat = p.built_chats[0]
    assert (chat.model_id, chat.temperature, chat.max_tokens) == ("gen-1", 0.4, 300)


def test_generate_text_per_call_overrides_and_zero_temperature():
    p = provider(default_generation_temperature=0.9)
    p.generate_text("ping", temperature=0.0, max_output_tokens=50)
    chat = p.built_chats[0]
    assert chat.temperature == 0.0                 # 0.0 is a real value, not "unset"
    assert chat.max_tokens == 50


def test_chat_history_becomes_langchain_messages_in_order():
    p = provider()
    history = [
        {"role": RoleEnums.SYSTEM.value, "content": "be brief"},
        {"role": RoleEnums.USER.value, "content": "hi"},
        {"role": RoleEnums.ASSISTANT.value, "content": "hello"},
    ]
    p.generate_text("who is Ross?", chat_history=history)

    sent = p.built_chats[0].calls[0]
    assert [type(m) for m in sent] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert [m.content for m in sent] == ["be brief", "hi", "hello", "who is Ross?"]


def test_chat_history_is_not_mutated():
    p = provider()
    history = [{"role": "user", "content": "hi"}]
    p.generate_text("again", chat_history=history)
    assert history == [{"role": "user", "content": "hi"}]


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError, match="Unknown chat role"):
        provider().generate_text("x", chat_history=[{"role": "tool", "content": "?"}])


def test_generation_requires_a_model():
    with pytest.raises(RuntimeError, match="generation model is not set"):
        FakeProvider().generate_text("x")


def test_chat_models_are_cached_and_cleared_on_model_change():
    p = provider()
    p.generate_text("a")
    p.generate_text("b")
    assert len(p.built_chats) == 1                         # same settings -> reused
    p.generate_text("c", temperature=0.7)
    assert len(p.built_chats) == 2                         # different settings -> new model
    p.set_generation_model("gen-2")
    p.generate_text("d")
    assert p.built_chats[-1].model_id == "gen-2"


def test_block_style_responses_are_flattened_to_text():
    p = provider()
    p.chat_content = ["Hello ", {"type": "text", "text": "world"}]
    assert p.generate_text("x") == "Hello world"


def test_async_generation():
    assert run(provider().agenerate_text("ping")) == "pong"


def test_construct_prompt():
    assert provider().construct_prompt("hi", RoleEnums.USER.value) == {"role": "user", "content": "hi"}


# ───────────────────────────── embeddings ─────────────────────────────

def test_embed_text_uses_the_document_path_by_default():
    p = provider()
    assert p.embed_text("hello") == [5.0, 0.0, 0.0]
    assert p.fake_embeddings.calls == [("documents", ["hello"])]


def test_embed_text_uses_the_query_path_for_queries():
    p = provider()
    assert p.embed_text("hello", DocumentTypeEnum.QUERY.value) == [5.0, 1.0, 0.0]
    assert p.fake_embeddings.calls == [("query", "hello")]


def test_embed_texts_batches_and_preserves_order():
    p = provider(embedding_batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    out = p.embed_texts(texts)

    assert [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [c[1] for c in p.fake_embeddings.calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]


def test_embed_texts_as_queries_embeds_each_one():
    p = provider()
    out = p.embed_texts(["a", "bb"], DocumentTypeEnum.QUERY.value)
    assert out == [[1.0, 1.0, 0.0], [2.0, 1.0, 0.0]]
    assert [c[0] for c in p.fake_embeddings.calls] == ["query", "query"]


def test_embed_texts_empty_input_makes_no_calls():
    p = provider()
    assert p.embed_texts([]) == []
    assert run(p.aembed_texts([])) == []
    assert p.fake_embeddings.calls == []


def test_async_embeddings_match_sync():
    p = provider(embedding_batch_size=2)
    assert run(p.aembed_texts(["a", "bb", "ccc"])) == p.embed_texts(["a", "bb", "ccc"])


def test_embedding_requires_a_model():
    with pytest.raises(RuntimeError, match="embedding model is not set"):
        FakeProvider().embed_text("x")


def test_embeddings_object_is_rebuilt_after_model_change():
    p = provider()
    p.embed_text("x")
    first = p._embeddings
    p.set_embedding_model("emb-2", 3)
    assert p._embeddings is None
    p.embed_text("x")
    assert p._embeddings is not None and first is not None


# ───────────────────────────── real LangChain wiring (no network) ─────────────────────────────

def test_openai_provider_configures_langchain_correctly():
    p = OpenAIProvider(api_key="k", api_url="http://llm.local/v1")
    p.set_generation_model("my-model")
    p.set_embedding_model("my-embed", 8)

    chat = p._chat_model(0.3, 99)
    assert (chat.model_name, chat.temperature, chat.max_tokens) == ("my-model", 0.3, 99)
    assert chat.openai_api_base == "http://llm.local/v1"

    emb = p._embedding_model()
    assert emb.model == "my-embed" and emb.openai_api_base == "http://llm.local/v1"
    assert emb.check_embedding_ctx_length is False         # custom server: skip OpenAI-only check


def test_openai_provider_keeps_the_context_check_for_openai_itself():
    p = OpenAIProvider(api_key="k")
    p.set_embedding_model("text-embedding-3-small", 1536)
    assert p._embedding_model().check_embedding_ctx_length is True


def test_cohere_provider_configures_langchain_correctly():
    p = CohereProvider(api_key="k")
    p.set_generation_model("command-r")
    p.set_embedding_model("embed-x", 8)

    chat = p._chat_model(0.2, 100)
    assert chat.kwargs == {"max_tokens": 100}              # bound onto each request
    assert chat.bound.model == "command-r" and chat.bound.temperature == 0.2
    assert p._embedding_model().model == "embed-x"


def test_cohere_max_tokens_is_capped_at_the_api_limit():
    p = CohereProvider(api_key="k")
    p.set_generation_model("command-r")
    assert p._chat_model(0.1, 1_000_000).kwargs == {"max_tokens": 8192}


def test_cohere_max_tokens_really_reaches_the_request():
    """Regression: ChatCohere silently ignores max_tokens given to its constructor."""
    p = CohereProvider(api_key="k")
    p.set_generation_model("command-r")
    chat = p._chat_model(0.1, 123)
    params = chat.bound._get_invocation_params(**chat.kwargs)
    assert params["max_tokens"] == 123


# ───────────────────────────── factory ─────────────────────────────

def test_factory_builds_each_backend_case_insensitively():
    f = LLMProviderFactory(Settings(OPENAI_API_KEY="k", COHERE_API_KEY="k"))
    assert isinstance(f.create("openai"), OpenAIProvider)
    assert isinstance(f.create("COHERE"), CohereProvider)


def test_factory_passes_defaults_from_settings():
    f = LLMProviderFactory(Settings(OPENAI_API_KEY="k", GENERATION_DAFAULT_MAX_TOKENS=77,
                                    GENERATION_DAFAULT_TEMPERATURE=0.55, EMBEDDING_BATCH_SIZE=9))
    p = f.create("OPENAI")
    assert (p.default_generation_max_output_tokens, p.default_generation_temperature,
            p.embedding_batch_size) == (77, 0.55, 9)


@pytest.mark.parametrize("backend, setting", [("OPENAI", "OPENAI_API_KEY"), ("COHERE", "COHERE_API_KEY")])
def test_factory_requires_the_api_key(backend, setting):
    with pytest.raises(ValueError, match=setting):
        LLMProviderFactory(Settings(OPENAI_API_KEY="", COHERE_API_KEY="")).create(backend)


def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unsupported"):
        LLMProviderFactory(Settings()).create("GEMINI")


def test_factory_create_generation_and_embedding_use_separate_backends():
    s = Settings(OPENAI_API_KEY="k", COHERE_API_KEY="k", GENERATION_BACKEND="OPENAI",
                 EMBEDDING_BACKEND="COHERE", GENERATION_MODEL_ID="gpt-x",
                 EMBEDDING_MODEL_ID="embed-y", EMBEDDING_MODEL_SIZE=384)
    f = LLMProviderFactory(s)

    gen, emb = f.create_generation(), f.create_embedding()
    assert isinstance(gen, OpenAIProvider) and gen.generation_model_id == "gpt-x"
    assert isinstance(emb, CohereProvider)
    assert (emb.embedding_model_id, emb.embedding_size) == ("embed-y", 384)


# ───────────────────────────── live (optional) ─────────────────────────────

@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="set OPENAI_API_KEY to run")
def test_live_openai():
    s = Settings(OPENAI_API_KEY=os.environ["OPENAI_API_KEY"],
                 OPENAI_API_URL=os.getenv("OPENAI_API_URL", ""),
                 GENERATION_MODEL_ID=os.getenv("TEST_OPENAI_MODEL", "gpt-4o-mini"))
    p = LLMProviderFactory(s).create("OPENAI")
    p.set_generation_model(s.GENERATION_MODEL_ID)
    assert p.generate_text("Reply with the single word: ok", max_output_tokens=16).strip()


@pytest.mark.skipif(not os.getenv("COHERE_API_KEY"), reason="set COHERE_API_KEY to run")
def test_live_cohere_embeddings_match_configured_size():
    s = Settings(COHERE_API_KEY=os.environ["COHERE_API_KEY"])
    p = LLMProviderFactory(s).create_embedding() if s.EMBEDDING_BACKEND == "COHERE" \
        else LLMProviderFactory(s).create("COHERE")
    p.set_embedding_model(s.EMBEDDING_MODEL_ID, s.EMBEDDING_MODEL_SIZE)
    doc = p.embed_text("hello world")
    query = p.embed_text("hello world", DocumentTypeEnum.QUERY.value)
    assert len(doc) == len(query) == s.EMBEDDING_MODEL_SIZE
    assert doc != query                                   # search_document vs search_query
