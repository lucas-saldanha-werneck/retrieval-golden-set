def recall_at_k(ranked, relevant, k):
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def mrr_at_k(ranked, relevant, k):
    for pos, i in enumerate(ranked[:k], 1):
        if i in relevant:
            return 1.0 / pos
    return 0.0
