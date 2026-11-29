from sklearn.metrics import ndcg_score
from agent.agent_tools import semantic_retrieve, bm25_retriever, vector_store
import pandas as pd 
from langchain_classic.retrievers import EnsembleRetriever

import numpy as np
from tqdm import tqdm

import json

benchmark_dataset = pd.read_csv('evaluation/benchmark.csv')

# semantic_retriever = vector_store.as_retriever(search_kwargs={"k":10})
# hybrid_retriever = EnsembleRetriever(
#     retrievers = [semantic_retriever, bm25_retriever],
#     weights = [0.5, 0.5]
# )


ndcg_scores = []
ndcg_scores_with_rerank = []
# ndcg_scores_hybrid = []

print("Evaluating...")
for _, entry in tqdm(benchmark_dataset.iterrows()):

    query = entry["question"]
    source_file = entry["source_file"]
    keywords = entry["keywords"].split("; ")

    y_true = []
    y_score = []
    y_score_with_rerank = []
    retrieved = semantic_retrieve(query, limit=10)
    # retrieved_hybrid = hybrid_retriever.invoke(query)


    for doc, semantic_score, reranked_score in retrieved:

        matched_document = doc.metadata["source_file"] == source_file
        matched_keywords = True in [True if k in doc.page_content else False for k in keywords]
        if (matched_document and matched_keywords):
            y_true.append(1)
        else:
            y_true.append(0)

        y_score.append(semantic_score)
        y_score_with_rerank.append(reranked_score)

    y_true_with_rerank = [y for _, y in sorted(zip(y_score_with_rerank, y_true), reverse=True)]

    # y_true_hybrid = []
    # y_score_hybrid = []
       
    # for doc, hybrid_score in retrieved_hybrid:

    #     matched_document = doc.metadata["source_file"] == source_file
    #     matched_keywords = True in [True if k in doc.page_content else False for k in keywords]
    #     if (matched_document and matched_keywords):
    #         y_true_hybrid.append(1)
    #     else:
    #         y_true_hybrid.append(0)

    #     y_score_hybrid.append(hybrid_score)


    y_true = np.asarray(y_true).reshape(1, -1)
    y_score = np.asarray(y_score).reshape(1, -1)
    y_true_with_rerank = np.asarray(y_true_with_rerank).reshape(1, -1)
    y_score_with_rerank = np.asarray(y_score_with_rerank).reshape(1, -1)
    # y_true_hybrid = np.asarray(y_true_hybrid).reshape(1, -1)
    # y_score_hybrid = np.asarray(y_score_hybrid).reshape(1, -1)


    score = ndcg_score(y_true, y_score, k=10)
    score_with_rerank = ndcg_score(y_true_with_rerank, y_score_with_rerank, k=10)
    # score_hybrid = ndcg_score(y_true_hybrid, y_score_hybrid, k=10)


    ndcg_scores.append(score)
    ndcg_scores_with_rerank.append(score_with_rerank)
    # ndcg_scores_hybrid.append(score_hybrid)

ndcg_scores = np.asarray(ndcg_scores)
ndcg_scores_with_rerank = np.asarray(ndcg_scores_with_rerank)
# ndcg_scores_hybrid = np.asarray(ndcg_scores_hybrid)

print(ndcg_scores.mean())
print(ndcg_scores_with_rerank.mean())
# print(ndcg_scores_hybrid.mean())

metrics = {
    "ndcg": ndcg_scores.mean(),
    "ndcg_rerank": ndcg_scores_with_rerank.mean()
}
with open("evaluation/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4, ensure_ascii=False)