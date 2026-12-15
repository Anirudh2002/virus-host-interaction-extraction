import pandas as pd
import networkx as nx

print("libraries imported")

INPUT_PATH = (
    "outputs/tables/"
    "network_ready_dataset.csv"
)

print("\nLoading:", INPUT_PATH)

df = pd.read_csv(INPUT_PATH)

print("\nDataset loaded")
print("Rows:", len(df))


network_df = df[
    df["relation_type"] == "infection"
]

print("\nBiological relations:")
print(len(network_df))


G = nx.Graph()

for _, row in network_df.iterrows():

    v = row["virus"]
    h = row["host"]
    w = row["evidence_count"]

    if G.has_edge(v, h):
        G[v][h]["weight"] += w
    else:
        G.add_edge(
            v,
            h,
            weight=w
        )

print("\nNetwork created")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())


degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G)


virus_nodes = sorted(
    network_df["virus"]
    .unique()
)

host_nodes = sorted(
    network_df["host"]
    .unique()
)


virus_res = []

for x in virus_nodes:

    virus_res.append({
        "virus": x,
        "number_of_hosts": G.degree(x),
        "degree_centrality": degree_centrality[x],
        "betweenness_centrality": betweenness_centrality[x]
    })

virus_df = pd.DataFrame(virus_res)


virus_df = virus_df.sort_values(
    by=[
        "number_of_hosts",
        "virus"
    ],
    ascending=[
        False,
        True
    ]
)

print("\n=== Top Viruses ===")
print(
    virus_df.head(10)
)


host_res = []

for x in host_nodes:

    host_res.append({
        "host": x,
        "number_of_viruses": G.degree(x),
        "degree_centrality": degree_centrality[x],
        "betweenness_centrality": betweenness_centrality[x]
    })

host_df = pd.DataFrame(host_res)


host_df = host_df.sort_values(
    by=[
        "number_of_viruses",
        "host"
    ],
    ascending=[
        False,
        True
    ]
)

print("\n=== Top Hosts ===")
print(
    host_df.head(10)
)


avg_degree = (
    sum(dict(G.degree()).values())
    / G.number_of_nodes()
)

network_statistics = pd.DataFrame({
    "metric": [
        "Number of nodes",
        "Number of edges",
        "Network density",
        "Average degree"
    ],

    "value": [
        G.number_of_nodes(),
        G.number_of_edges(),
        nx.density(G),
        avg_degree
    ]
})

print("\n=== Network Statistics ===")
print(network_statistics)


virus_output = (
    "outputs/tables/"
    "virus_network_analysis.csv"
)

host_output = (
    "outputs/tables/"
    "host_network_analysis.csv"
)

stats_output = (
    "outputs/tables/"
    "network_statistics.csv"
)

virus_df.to_csv(
    virus_output,
    index=False
)

host_df.to_csv(
    host_output,
    index=False
)

network_statistics.to_csv(
    stats_output,
    index=False
)

print("\ndone!")

print("\nSaved:")
print(virus_output)
print(host_output)
print(stats_output)
