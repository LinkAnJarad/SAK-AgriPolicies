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

canonnicalized_tfidf_mappings = dict()

for group in tqdm(entity_groups):
    group = list(group)
    str_lens = [len(s) for s in group]
    longest_str_idx = str_lens.index(max(str_lens))
    canonnicalized = group[longest_str_idx]

    for entity in group:
        canonnicalized_tfidf_mappings[entity] = canonnicalized

with open("knowledge_graph/canonnicalized_tfidf_mappings.json", "w", encoding="utf-8") as f:
    json.dump(canonnicalized_tfidf_mappings, f, indent=4, ensure_ascii=False)

