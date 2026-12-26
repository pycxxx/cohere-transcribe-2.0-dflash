"""Counting accepted tokens; shared by the MLX and the CUDA evaluation."""


def walk(tokens, props):
    """Tokens committed by each verification pass, given proposals after every token."""
    i, passes, end = 0, [], len(tokens) - 1
    while i < end:
        n = 0
        for t in props[i]:
            if i + 1 + n > end or t != tokens[i + 1 + n]:
                break
            n += 1
        step = min(n + 1, end - i)
        passes.append(step)
        i += step
    return passes


def ratio(total, source=None, lang=None, mode=None):
    """Tokens per pass over the packs that match."""
    t = [v for (pack, la, mo), v in total.items()
         if source in (None, pack.split("_")[0]) and lang in (None, la) and mode in (None, mo)]
    return sum(v[0] for v in t) / max(1, sum(v[1] for v in t))
