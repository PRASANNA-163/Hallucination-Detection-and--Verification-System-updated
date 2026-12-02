import math
def extract(answer, context, spans):
    c = [float(s["confidence"]) for s in spans]
    L = max(len(answer), 1)
    cov = set()
    for s in spans: cov.update(range(s["start"], s["end"]))
    longest = max([s["end"] - s["start"] for s in spans], default=0)
    return {"lettuce_trust": 1 - (sum(c) / len(c)) if c else 1.0, "n_spans": len(spans),
            "max_conf": max(c, default=0.0), "sum_conf": sum(c), "frac_flagged": len(cov) / L,
            "max_span_frac": longest / L, "log_ans_words": math.log1p(len(answer.split())),
            "log_ctx_words": math.log1p(len(context.split()))}
