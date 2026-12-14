"""Generation limits for complete training replies."""

LEGACY_REPLY_TOKENS = 96
TRAINING_REPLY_TOKENS = 4096
REPLY_LIMIT_ERROR = "A text training reply reached the token limit before stopping. Complete replies are required for scoring."


def training_reply_limit(model):
    """A long-context backend can opt in without changing other models' budgets."""
    from .text_backend import text_backend

    backend = text_backend(model)
    tokens = getattr(backend, "reply_tokens", None)
    if tokens is None:
        return TRAINING_REPLY_TOKENS
    if type(tokens) is not int or tokens < 1:
        raise ValueError("Invalid text backend reply budget")
    return tokens


def full_replies(host):
    return getattr(host, "max_tokens", LEGACY_REPLY_TOKENS) > LEGACY_REPLY_TOKENS


def require_complete(reply):
    if reply.get("finish_reason") == "length":
        raise ValueError(REPLY_LIMIT_ERROR)


def reply_budget(model, tokenizer, prompt_tokens, requested):
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", None) or config
    budget = requested
    for limit in (
        getattr(text_config, "max_position_embeddings", None),
        getattr(text_config, "model_max_length", None),
        getattr(tokenizer, "model_max_length", None),
    ):
        if isinstance(limit, int) and limit > 0:
            budget = min(budget, limit - prompt_tokens)
    if budget < 1:
        raise ValueError("The formatted prompt leaves no room for a reply in the model's context window")
    return budget
