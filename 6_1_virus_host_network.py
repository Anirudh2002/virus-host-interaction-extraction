import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

print("libraries loaded")


INPUT_PATH = (
    "outputs/tables/"
    "network_ready_dataset.csv"
)


print("\nchecking input...")
print("loading:", INPUT_PATH)


if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError("something went wrong - network file missing")


df = pd.read_csv(INPUT_PATH)


print("\nloaded!")
print("Rows:", len(df))
print("Columns:", len(df.columns))


print("\ncolumns:")
print(df.columns.tolist())


network_df = df[
    df["relation_type"] == "infection"
]


print("\nconfirmed relations:")
print(len(network_df))


TOP_VIRUSES = 20
TOP_HOSTS = 20


top_viruses = (
    network_df
    .groupby("virus")["evidence_count"]
    .sum()
    .sort_values(ascending=False)
    .head(TOP_VIRUSES)
    .index
)


top_hosts = (
    network_df
    .groupby("host")["evidence_count"]
    .sum()
    .sort_values(ascending=False)
    .head(TOP_HOSTS)
    .index
)


filtered_df = network_df[
    network_df["virus"].isin(top_viruses)
    &
    network_df["host"].isin(top_hosts)
]


print("\nfiltered network")

print(
    "Relations:",
    len(filtered_df)
)

print(
    "Viruses:",
    filtered_df["virus"].nunique()
)

print(
    "Hosts:",
    filtered_df["host"].nunique()
)


G = nx.Graph()


for _, row in filtered_df.iterrows():

    virus = row["virus"]
    host = row["host"]
    weight = row["evidence_count"]


    G.add_node(
        virus,
        type="virus"
    )

    G.add_node(
        host,
        type="host"
    )


    if G.has_edge(virus, host):

        G[virus][host]["weight"] += weight

    else:

        G.add_edge(
            virus,
            host,
            weight=weight
        )


print("\ngraph created")

print(
    "Nodes:",
    G.number_of_nodes()
)

print(
    "Edges:",
    G.number_of_edges()
)


virus_nodes = sorted(
    [
        n for n, data in G.nodes(data=True)
        if data["type"] == "virus"
    ],
    key=lambda x: G.degree(x),
    reverse=True
)


host_nodes = sorted(
    [
        n for n, data in G.nodes(data=True)
        if data["type"] == "host"
    ],
    key=lambda x: G.degree(x),
    reverse=True
)


pos = {}


for i, node in enumerate(virus_nodes):

    pos[node] = (
        0,
        -i
    )


for i, node in enumerate(host_nodes):

    pos[node] = (
        1,
        -i
    )


virus_sizes = [
    400 + G.degree(n) * 250
    for n in virus_nodes
]


host_sizes = [
    400 + G.degree(n) * 250
    for n in host_nodes
]


plt.figure(
    figsize=(18, 14)
)


nx.draw_networkx_edges(
    G,
    pos,
    width=[
        max(
            1,
            G[u][v]["weight"] / 25
        )
        for u, v in G.edges()
    ],
    alpha=0.35
)


nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=virus_nodes,
    node_size=virus_sizes
)


nx.draw_networkx_nodes(
    G,
    pos,
    nodelist=host_nodes,
    node_size=host_sizes
)


nx.draw_networkx_labels(
    G,
    pos,
    font_size=8
)


plt.title(
    "Virus-Host Interaction Network",
    fontsize=18
)


plt.axis("off")


OUTPUT_PATH = (
    "outputs/figures/"
    "virus_host_network_final.png"
)


plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print("\nfigure saved")
print(OUTPUT_PATH)
