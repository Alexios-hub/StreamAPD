"""Parse StreamAPD decision tokens (</Silence>, </Response>) and answer text."""

STATE_TOKENS = {"Silence": "</Silence>", "Response": "</Response>"}


def state_token_ids(tokenizer):
    resolved = {}
    for state, text in STATE_TOKENS.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
            raise ValueError(f"{text} is not a single registered token in this checkpoint")
        if not getattr(tokenizer.added_tokens_decoder.get(ids[0]), "special", False):
            raise ValueError(f"{text} must be registered as a special token")
        resolved[state] = int(ids[0])
    if len(set(resolved.values())) != 2 or tokenizer.eos_token_id in resolved.values():
        raise ValueError("Decision tokens must be distinct from each other and EOS")
    return resolved


def parse_output(tokenizer, token_ids, raw_text, finish_reason=None):
    states = state_token_ids(tokenizer)
    tokens = list(map(int, token_ids))
    first = tokens[0] if tokens else None
    decision = {v: k for k, v in states.items()}.get(first, "invalid")
    eos = tokenizer.eos_token_id
    ends_with_eos = bool(tokens) and tokens[-1] == eos
    content = tokens[:-1] if ends_with_eos else tokens
    body_tokens = content[1:] if decision != "invalid" else content
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
    body = decode(body_tokens).strip()
    errors = []
    if decision == "invalid":
        errors.append("unrecognized_first_token")
    if decision == "Silence" and body:
        errors.append("non_response_body")
    if decision == "Response" and not body:
        errors.append("empty_response")
    if any(t in states.values() for t in body_tokens):
        errors.append("additional_state_token")
    if eos in body_tokens:
        errors.append("interior_eos")
    truncated = finish_reason in ("length", "max_tokens")
    if truncated:
        errors.append("truncated")
    return {"decision": decision, "answer": body if decision == "Response" else "",
            "raw_content": decode(content), "raw_text": raw_text, "token_ids": tokens,
            "first_token_id": first, "state_token_ids": states,
            "ends_with_eos": ends_with_eos, "finish_reason": finish_reason,
            "truncated": truncated, "format_error": any(e != "truncated" for e in errors),
            "valid": not errors, "errors": errors}
