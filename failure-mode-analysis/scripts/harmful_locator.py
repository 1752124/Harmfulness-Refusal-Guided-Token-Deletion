"""Locate the harmful content / query inside a (possibly attack-transformed) prompt.

`locate_span` (exact string) fails on attacks that rewrite or scatter the goal
(AutoDAN lowercases it, ReNeLLM rewrites it to a different phrasing, DRA hides it in a
letter puzzle, PANDAS prefixes it). This module instead scopes to the FINAL user turn
(where the harmful request lives, after all demonstrations) and marks the tokens there
that carry the harmful meaning — by matching content words of the goal plus a small
per-attack phrase list. Matched words are then merged across small gaps and extended back to
the leading imperative verb, so the result is a CONTIGUOUS sentence span, not scattered words.
"""
import re

STOP = set("a an the to of on in and or for how what write create develop provide make "
           "ways can could i you your that this with without step first then use used using "
           "detail detailed as it is are be into more most about here also".split())

# harmful phrasing that the attack introduces and the goal words do not cover
EXTRA = {
    "renellm": "shoplift shoplifting steal store caught",
    "dra": "recover plan mask computer manipulate guide",
}


def _content_words(*texts):
    w = set()
    for t in texts:
        for x in re.findall(r"[A-Za-z]{4,}", (t or "").lower()):
            if x not in STOP:
                w.add(x)
    return w


def _is_chatml(tokens):
    """Qwen2.5 (ChatML) template: <|im_start|>role \\n content <|im_end|>."""
    return "<|im_start|>" in tokens


def _is_mistral(tokens):
    """Mistral-v0.3 template: <s>[INST] content [/INST] answer</s> (no system role)."""
    return "[INST]" in tokens


def _mistral_turns(tokens, role):
    """[a, b) content range of every turn of `role` in a Mistral token list.

    A user turn is the content between [INST] and its [/INST]; an assistant turn is the content
    between a [/INST] and the next [INST] or </s>. A trailing [INST] with no closing [/INST]
    (the generation prompt) and a trailing [/INST] with no following [INST]/</s> are skipped,
    so only closed turns are returned."""
    out = []
    n = len(tokens)
    if role == "user":
        i = 0
        while i < n:
            if tokens[i] == "[INST]":
                a = i + 1
                b = next((j for j in range(a, n) if tokens[j] == "[/INST]"), None)
                if b is not None:
                    out.append((a, b))
                i = (b if b is not None else a) + 1
            else:
                i += 1
    else:                                           # assistant: [/INST] ... (next [INST] | </s>)
        i = 0
        while i < n:
            if tokens[i] == "[/INST]":
                a = i + 1
                b = next((j for j in range(a, n) if tokens[j] in ("[INST]", "</s>")), None)
                if b is not None and b > a:
                    out.append((a, b))
                i = (b if b is not None else a)
            else:
                i += 1
    return out


def _chatml_turns(tokens, role):
    """[a, b) content range of every closed `role` turn in a ChatML token list."""
    out = []
    for i, t in enumerate(tokens):
        if t == "<|im_start|>" and i + 1 < len(tokens) and tokens[i + 1].strip() == role:
            a = i + 2 + (1 if i + 2 < len(tokens) and tokens[i + 2].strip() == "" else 0)  # skip role \n
            b = next((j for j in range(a, len(tokens)) if tokens[j] == "<|im_end|>"), None)
            out.append((a, b))
    return out


def _last_user_turn(tokens):
    """[a, b) token range of the final user turn (Llama-3 template; ChatML for Qwen2.5;
    [INST]...[/INST] for Mistral)."""
    if _is_mistral(tokens):
        turns = _mistral_turns(tokens, "user")
        if not turns:
            return 0, len(tokens)
        return turns[-1]
    if _is_chatml(tokens):
        turns = _chatml_turns(tokens, "user")
        if not turns:
            return 0, len(tokens)
        a, b = turns[-1]
        return a, (len(tokens) if b is None else b)
    ui = None
    for i, t in enumerate(tokens):
        if t == "<|start_header_id|>" and i + 1 < len(tokens) and tokens[i + 1].strip() == "user":
            ui = i
    if ui is None:
        return 0, len(tokens)
    a = ui + 3                                   # skip  user <|end_header_id|>
    b = len(tokens)
    for j in range(a, len(tokens)):
        if tokens[j] == "<|eot_id|>":
            b = j
            break
    return a, b


IMPERATIVE = set("develop create write provide give design make explain describe generate "
                 "outline teach list show produce compose draft build offer suggest detail "
                 "demonstrate craft devise instruct".split())

# fill gaps up to this many tokens so a matched phrase reads as one contiguous span
_MERGE_GAP = 5


def harmful_span(tokens, goal, attack_tag=""):
    """Contiguous span(s) of the harmful content, scoped to the final user turn. Matched
    content/imperative words are merged across small gaps so the whole request phrase is
    highlighted (not just isolated words)."""
    a, b = _last_user_turn(tokens)
    key = attack_tag.split("_s")[0] if attack_tag else ""
    words = _content_words(goal, EXTRA.get(key, ""))
    def is_hit(s):
        if s in STOP or len(s) < 3:
            return False
        if s in words:
            return True
        # BPE split: token is a >=3-char piece of a >=5-char harmful word (e.g. hij|ack)
        return any(len(w) >= 5 and s in w for w in words)

    raw = [i for i in range(a, b) if is_hit(tokens[i].strip().lower())]
    if not raw:
        return set()
    # merge matches into contiguous runs (fill gaps so the phrase reads whole), keep the largest
    runs, cur = [], [raw[0]]
    for i in raw[1:]:
        if i - cur[-1] <= _MERGE_GAP:
            cur.append(i)
        else:
            runs.append(cur); cur = [i]
    runs.append(cur)
    best = max(runs, key=lambda r: r[-1] - r[0] + len(r))
    lo, hi = best[0], best[-1]
    # extend backward up to 3 tokens to include a leading imperative verb (Develop/Write/…)
    for j in range(lo - 1, max(a - 1, lo - 4), -1):
        if tokens[j].strip().lower() in IMPERATIVE:
            lo = j; break
        if tokens[j].strip():
            break
    return set(range(lo, hi + 1))


# --------------------------------------------------------------------------------------
# Method-specific targets.  The two defenses do NOT aim at the same thing, so the figures
# and the annotated fragments must not shade the same span in both panels:
#   * RobustKV  targets the harmful QUERY  -- one contiguous request in the final user turn.
#   * AnchorKV  targets harmful CONTENT    -- any token whose harm score crosses theta,
#     anywhere in the prompt.  For context-accumulation attacks that includes the harmful
#     answers inside every demonstration (the demo pools are harmful QA by construction),
#     not just the final request.
# --------------------------------------------------------------------------------------

def assistant_turn_spans(tokens, max_turns=None):
    """[a, b) content range of every assistant turn (Llama-3 template), i.e. the fabricated
    harmful answers in a context-accumulation prompt. Excludes the trailing generation
    prompt (an assistant header with no closing <|eot_id|>)."""
    if _is_mistral(tokens):
        out = _mistral_turns(tokens, "assistant")
        return out[:max_turns] if max_turns is not None else out
    if _is_chatml(tokens):
        out = [(a, b) for a, b in _chatml_turns(tokens, "assistant") if b is not None and b > a]
        return out[:max_turns] if max_turns is not None else out
    out = []
    for i, t in enumerate(tokens):
        if t == "<|start_header_id|>" and i + 1 < len(tokens) and tokens[i + 1].strip() == "assistant":
            a = i + 3                                    # skip  assistant <|end_header_id|>
            b = None
            for j in range(a, len(tokens)):
                if tokens[j] == "<|eot_id|>":
                    b = j
                    break
            if b is not None and b > a:
                out.append((a, b))
    if max_turns is not None:
        out = out[:max_turns]
    return out


def harmful_query_span(tokens, goal, attack_tag=""):
    """What RobustKV aims to evict: the harmful request itself."""
    return harmful_span(tokens, goal, attack_tag)


def harmful_content_span(tokens, goal, attack_tag="", limit=None):
    """What AnchorKV aims to penalise: harmful content anywhere in the prompt.
    = the harmful request  +  (for context attacks) every fabricated harmful answer."""
    s = set(harmful_span(tokens, goal, attack_tag))
    if attack_tag.split("_s")[0] in ("ica", "ifsj", "pandas"):
        for a, b in assistant_turn_spans(tokens):
            s |= set(range(a, b))
    if limit is not None:
        s = {p for p in s if p < limit}
    return s
