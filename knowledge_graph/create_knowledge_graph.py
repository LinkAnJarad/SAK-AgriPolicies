import networkx as nx
import json
from itertools import combinations
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import textwrap
import pickle as pkl

with open("knowledge_graph/entities_mapped_canonicalized.json", "r", encoding="utf-8") as f:
    entities_mapped_canonicalized = json.load(f)

entity_groups = []

for group in entities_mapped_canonicalized:

    entity_list = []
    for entity_type in group["entity_dict"]:
        entity_list += group["entity_dict"][entity_type]

    entity_groups.append(entity_list)

entity_edges_combinations = [list(combinations(g, 2)) for g in entity_groups]
entity_edges = []

for group in entity_edges_combinations:
    for c in group:
        entity_edges.append(c)

knowledge_graph = nx.Graph()

for edge in tqdm(entity_edges):
    e1, e2 = edge
    if e1 == e2:
        continue
    if edge in knowledge_graph.edges:
        knowledge_graph.edges[e1, e2]["weight"] += 1
        knowledge_graph.nodes[e1]["weight"] += 1
        knowledge_graph.nodes[e2]["weight"] += 1
    else:
        knowledge_graph.add_edge(e1, e2, weight=1)
        knowledge_graph.nodes[e1]["weight"] = 1
        knowledge_graph.nodes[e2]["weight"] = 1


nx.write_graphml(knowledge_graph, "knowledge_graph/graph_full.graphml")

node_sizes = [knowledge_graph.nodes[n]["weight"] for n in knowledge_graph.nodes()]
edge_widths = [knowledge_graph.edges[u, v]["weight"] for u, v in knowledge_graph.edges()]

node_sizes = np.asarray(node_sizes)
edge_widths = np.asarray(node_sizes)
node_degrees = np.asarray([d for _, d in knowledge_graph.degree()])
top_n_nodes_degrees = sorted(knowledge_graph.degree(), key=lambda x: x[1], reverse=True)[:10]

print(f"Stats:\n")
print(f"Node sizes:")
print(f"Count: {knowledge_graph.number_of_nodes()}")
print(f"Max: {node_sizes.max():.2f}")
print(f"Min: {node_sizes.min():.2f}")
print(f"Mean: {node_sizes.mean():.2f}")
print(f"Std: {node_sizes.std():.2f}")
q1, q2, q3 = np.quantile(node_sizes, [0.25, 0.5, 0.75])
print(f"Quartiles: {q1}, {q2}, {q3}")
print("-"*40)

print(f"Edge widths:")
print(f"Count: {knowledge_graph.number_of_edges()}")
print(f"Max: {edge_widths.max():.2f}")
print(f"Min: {edge_widths.min():.2f}")
print(f"Mean: {edge_widths.mean():.2f}")
print(f"Std: {edge_widths.std():.2f}")
q1, q2, q3 = np.quantile(edge_widths, [0.25, 0.5, 0.75])
print(f"Quartiles: {q1}, {q2}, {q3}")
print("-"*40)

print(f"Node degrees:")
print(f"Max: {node_degrees.max():.2f}")
print(f"Min: {node_degrees.min():.2f}")
print(f"Mean: {node_degrees.mean():.2f}")
print(f"Std: {node_degrees.std():.2f}")
q1, q2, q3 = np.quantile(node_degrees, [0.25, 0.5, 0.75])
print(f"Quartiles: {q1}, {q2}, {q3}")
print("-"*40)

print(f"Top nodes on degree:")
for node, degree in top_n_nodes_degrees:
    print(f"{node} -> {degree}")


DEGREE_THRESHOLD = 150
high_degree_nodes = [node for node, deg in knowledge_graph.degree() if deg > DEGREE_THRESHOLD]
knowledge_graph_pruned = knowledge_graph.subgraph(high_degree_nodes)

nx.write_graphml(knowledge_graph, "knowledge_graph/graph_pruned.graphml")

print("-"*40)
print(f"Pruned knowledge graph: nodes with degree > {DEGREE_THRESHOLD}:")
print(f"Node count: {knowledge_graph_pruned.number_of_nodes()}")
print(f"Edge count: {knowledge_graph_pruned.number_of_edges()}")

pos = nx.spring_layout(knowledge_graph_pruned, seed=42)
edge_labels = nx.get_edge_attributes(knowledge_graph_pruned, "weight")
node_sizes = [knowledge_graph_pruned.nodes[n]["weight"] * 200 for n in knowledge_graph_pruned.nodes()]
# node_sizes = [d * 50 for _, d in knowledge_graph_pruned.degree()]
edge_widths = [knowledge_graph_pruned.edges[u, v]["weight"]**1.5 * 0.02 for u, v in knowledge_graph_pruned.edges()]

wrapped_labels = {
    node: textwrap.fill(str(node), width=20)
    for node in knowledge_graph_pruned.nodes()
}

fig, ax = plt.subplots(figsize=(24, 19), facecolor="#000000")
ax.set_facecolor("#000000")

nx.draw(
    knowledge_graph_pruned,
    pos,
    ax = ax,
    node_size = node_sizes,
    width = edge_widths,
    with_labels = False,
    node_color = "tomato",
    edge_color = "#FFFFFF"
)


nx.draw_networkx_labels(
    knowledge_graph_pruned,
    pos,
    ax = ax,
    labels = wrapped_labels,
    font_color = "navy",
    font_size = 5,
    bbox = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.8),
)

# nx.draw_networkx_edge_labels(knowledge_graph_pruned, pos, edge_labels=edge_labels)

plt.tight_layout()
plt.savefig("knowledge_graph/knowledge_graph.png", dpi=500, facecolor="#000000", bbox_inches="tight")

with open("knowledge_graph/knowledge_graph_pruned.pkl", "wb") as f:
    pkl.dump(knowledge_graph_pruned, f)

with open("knowledge_graph/knowledge_graph.pkl", "wb") as f:
    pkl.dump(knowledge_graph, f)