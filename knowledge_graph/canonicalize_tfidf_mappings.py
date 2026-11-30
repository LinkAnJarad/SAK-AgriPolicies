import networkx as nx 
from networkx.algorithms import community

from tqdm import tqdm
import json

with open("knowledge_graph/tfidf_entity_mappings.json", "r") as f:
    tfidf_entity_mappings = json.load(f)

entity_graph = nx.Graph()

for entity_type in tfidf_entity_mappings:
    edges = [(pair[0], pair[1]) for pair in tfidf_entity_mappings[entity_type]]
    entity_graph.add_edges_from(edges)

entity_groups = list(nx.connected_components(entity_graph))

canonicalized_tfidf_mappings = dict()

for group in tqdm(entity_groups):
    group = list(group)
    str_lens = [len(s) for s in group]
    longest_str_idx = str_lens.index(max(str_lens))
    canonicalized = group[longest_str_idx]

    for entity in group:
        canonicalized_tfidf_mappings[entity] = canonicalized

with open("knowledge_graph/canonicalized_tfidf_mappings.json", "w", encoding="utf-8") as f:
    json.dump(canonicalized_tfidf_mappings, f, indent=4, ensure_ascii=False)

with open("knowledge_graph/entities_mapped.json", "r") as f:
    entities_mapped = json.load(f)

entities_mapped_canonicalized = []

print("Canonicalizing...")
for chunk in tqdm(entities_mapped):
    entity_dict = dict()

    for entity_type in chunk["entity_dict"]:
        if entity_type not in entity_dict:
            entity_dict[entity_type] = []
        
        for entity in chunk["entity_dict"][entity_type]:
            if entity in canonicalized_tfidf_mappings:
                entity_dict[entity_type].append(canonicalized_tfidf_mappings[entity])
            else:
                entity_dict[entity_type].append(entity)

    entities_mapped_canonicalized.append(
        {
            "entity_dict": entity_dict,
            "source_file": chunk["source_file"],
            "chunk_id": chunk["chunk_id"]
        }
    )


with open("knowledge_graph/entities_mapped_canonicalized.json", "w", encoding="utf-8") as f:
    json.dump(entities_mapped_canonicalized, f, indent=4, ensure_ascii=False)
