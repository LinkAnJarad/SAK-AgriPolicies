import streamlit as st
import networkx as nx
from tqdm import tqdm
import plotly.graph_objects as go
import pickle as pkl

with open("knowledge_graph/knowledge_graph_pruned.pkl", "rb") as f:
    knowledge_graph = pkl.load(f)
pos = nx.spring_layout(knowledge_graph, seed=42)

st.title("Knowledge Graph Viz")

fig = go.Figure()

for u, v, d in knowledge_graph.edges(data=True):
    x0, y0 = pos[u]; x1, y1 = pos[v]
    fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
                             line=dict(width=d["weight"]*0.1, color="#999"),
                             hoverinfo="none", showlegend=False))

fig.add_trace(go.Scatter(
    x=[pos[n][0] for n in knowledge_graph.nodes], y=[pos[n][1] for n in knowledge_graph.nodes],
    mode="markers+text", text=list(knowledge_graph.nodes), textposition="top center",
    marker=dict(size=[knowledge_graph.nodes[n]["weight"]*3 for n in knowledge_graph.nodes], color="#4C78A8"),
    showlegend=False))
fig.update_layout(xaxis=dict(visible=False), yaxis=dict(visible=False))

st.plotly_chart(fig, width=1300, height=1000)
