from src.config import EVAL_TEXTS


def build_examples(tokenizer, prompt_len: int, continuation_len: int, max_examples: int):
    corpus_ids = []
    for text in EVAL_TEXTS:
        corpus_ids.extend(tokenizer.encode(text))

    needed = prompt_len + continuation_len
    stride = max(64, prompt_len // 2)

    examples = []
    offset = 0
    while offset + needed <= len(corpus_ids) and len(examples) < max_examples:
        full_ids = corpus_ids[offset : offset + needed]
        prompt_ids = full_ids[:prompt_len]
        continuation_ids = full_ids[prompt_len : prompt_len + continuation_len]

        examples.append({
            "example_idx": len(examples),
            "corpus_offset": offset,
            "prompt_ids": prompt_ids,
            "continuation_ids": continuation_ids,
            "full_ids": full_ids,
        })
        offset += stride

    return examples
