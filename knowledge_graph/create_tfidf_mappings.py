import json 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import pickle as pkl
import numpy as np
import re

with open('knowledge_graph/entities_mapped.json', 'r') as f:
    entities_mapped = json.load(f)

grouped_entities = dict()

for chunk in entities_mapped:
    for entity_type in chunk["entity_dict"]:
        if entity_type not in grouped_entities:
            grouped_entities[entity_type] = []

        grouped_entities[entity_type] += chunk["entity_dict"][entity_type]

print("Entities:")
for entity_type in grouped_entities:
    print(f"{entity_type} -> {len(grouped_entities[entity_type])} -> Deduped: {len(set(grouped_entities[entity_type]))}")

THRESHOLD = 0.80

tfidf_entity_mappings = dict()

for entity_type in tqdm(grouped_entities):

    if entity_type not in tfidf_entity_mappings:
        tfidf_entity_mappings[entity_type] = []

    documents = grouped_entities[entity_type]
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
    tfidf_matrix = vectorizer.fit_transform(documents)


    deduped_entity_list = list(set(grouped_entities[entity_type]))
    entity_features = vectorizer.transform(deduped_entity_list)
    similarity_matrix = cosine_similarity(entity_features, entity_features)

    similarity_matrix = np.tril(similarity_matrix, k=-1)

    candidate_pairs_indices = np.argwhere(similarity_matrix > THRESHOLD)

    for pair in candidate_pairs_indices:
        tfidf_entity_mappings[entity_type].append(
            [deduped_entity_list[pair[0]].replace('\n', ' '), deduped_entity_list[pair[1]].replace('\n', ' ')]
        )


def get_digits(text: str):
    return [int(d) for d in re.findall(r'\d+', text)]

filtered_count = 0
tfidf_entity_mappings_filtered = dict()
for entity_type in tfidf_entity_mappings:
    if entity_type not in tfidf_entity_mappings_filtered:
        tfidf_entity_mappings_filtered[entity_type] = []

    for pair in tfidf_entity_mappings[entity_type]:
        digits_0 = get_digits(pair[0])
        digits_1 = get_digits(pair[1])

        if (len(digits_0) == 1) and (len(digits_1) == 1):
            if digits_0[0] != digits_1[0]:
                filtered_count += 1
                continue
        

        tfidf_entity_mappings_filtered[entity_type].append(pair)

print(f"Filtered different digits: {filtered_count}")

with open("knowledge_graph/tfidf_entity_mappings.json", "w", encoding="utf-8") as f:
    json.dump(tfidf_entity_mappings_filtered, f, ensure_ascii=False, indent=4)

print('------')
for entity_type in tfidf_entity_mappings_filtered:
    print(f"{entity_type} -> {len(tfidf_entity_mappings_filtered[entity_type])} mappings.")