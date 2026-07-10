def rrf_fusion(lists: list[list[dict]], top_k: int, k: int = 60):
    rrf_scores = {}
    doc_store = {}

    for ranked_list in lists:
        for item in ranked_list:
            doc_id = item["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (
                k + item["rank"] + 1
            )
            if doc_id not in doc_store:
                doc_store[doc_id] = item

    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    results = []
    for doc_id in sorted_ids[:top_k]:
        doc = doc_store[doc_id].copy()
        doc["score"] = round(rrf_scores[doc_id], 6)
        doc["method"] = "hybrid"
        results.append(doc)
    return results
