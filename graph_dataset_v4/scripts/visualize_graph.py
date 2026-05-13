"""
IHL Knowledge Graph Visualizer
Generates two plots:
  1. Full graph overview (principle + rule group + scenario/actor layers)
  2. Zoomed rule-dependency subgraph (rules 1-24, key dependency edges)
Saves to C:/Users/lts/Downloads/
"""

import json, pathlib, sys
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

GRAPH_PATH = "C:/Users/lts/Downloads/ihl_rule_graph.graphml"
OUT        = pathlib.Path("C:/Users/lts/Downloads")

# ── Color scheme ──────────────────────────────────────────────────────────────
PRINCIPLE_COLORS = {
    "distinction":        "#E63946",
    "proportionality":    "#F4A261",
    "precaution":         "#2A9D8F",
    "military_necessity": "#264653",
    "humanity":           "#A8DADC",
    "ai_human_control":   "#9B5DE5",
    "ai_predictability":  "#C77DFF",
    "ai_accountability":  "#7B2D8B",
    "ai_explainability":  "#B57BEE",
}

NODE_TYPE_COLORS = {
    "principle":   "#1D3557",
    "rule_group":  "#457B9D",
    "rule":        "#A8DADC",
    "scenario":    "#E9C46A",
    "actor":       "#F4A261",
}

NODE_TYPE_SIZES = {
    "principle":   1800,
    "rule_group":  900,
    "rule":        120,
    "scenario":    500,
    "actor":       500,
}


def load_graph() -> nx.DiGraph:
    return nx.read_graphml(GRAPH_PATH)


def node_color(attrs: dict) -> str:
    ntype = attrs.get("node_type", "rule")
    return NODE_TYPE_COLORS.get(ntype, "#cccccc")


def node_size(attrs: dict) -> int:
    ntype = attrs.get("node_type", "rule")
    return NODE_TYPE_SIZES.get(ntype, 120)


# ── Plot 1: Full layered overview ─────────────────────────────────────────────
def plot_overview(G: nx.DiGraph):
    fig, ax = plt.subplots(figsize=(24, 18))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # Separate nodes by type for layered layout
    principles  = [n for n, d in G.nodes(data=True) if d.get("node_type") == "principle"]
    rule_groups = [n for n, d in G.nodes(data=True) if d.get("node_type") == "rule_group"]
    rules       = [n for n, d in G.nodes(data=True) if d.get("node_type") == "rule"]
    scenarios   = [n for n, d in G.nodes(data=True) if d.get("node_type") == "scenario"]
    actors      = [n for n, d in G.nodes(data=True) if d.get("node_type") == "actor"]

    pos = {}

    # Layer 0: principles — top row
    for i, n in enumerate(principles):
        pos[n] = (i * 3.2 - (len(principles) * 3.2 / 2), 8.0)

    # Layer 1: rule groups — second row
    for i, n in enumerate(rule_groups):
        pos[n] = (i * 2.5 - (len(rule_groups) * 2.5 / 2), 5.0)

    # Layer 2: rules — middle band (spread across width)
    import math
    cols = 23
    for i, n in enumerate(rules):
        row = i // cols
        col = i % cols
        pos[n] = (col * 1.3 - 14.5, 2.5 - row * 0.8)

    # Layer 3: scenarios — below rules
    for i, n in enumerate(scenarios):
        pos[n] = (i * 2.2 - (len(scenarios) * 2.2 / 2), -3.2)

    # Layer 4: actors — bottom row
    for i, n in enumerate(actors):
        pos[n] = (i * 3.0 - (len(actors) * 3.0 / 2), -5.5)

    # Draw edges by type with different alpha/color
    edge_styles = {
        "implements_principle": ("#E63946", 0.25, 0.5),
        "belongs_to_group":     ("#457B9D", 0.15, 0.3),
        "depends_on":           ("#FFD700", 0.9,  1.5),
        "related_to":           ("#A8DADC", 0.3,  0.5),
        "restricts":            ("#F4A261", 0.7,  1.2),
        "ai_governs":           ("#9B5DE5", 0.8,  1.5),
        "covers_scenario":      ("#E9C46A", 0.25, 0.5),
        "applies_to_actor":     ("#F4A261", 0.2,  0.4),
    }

    for etype, (color, alpha, width) in edge_styles.items():
        edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_type") == etype]
        if edges:
            # Only draw edges where both nodes have positions (all should)
            valid = [(u, v) for u, v in edges if u in pos and v in pos]
            nx.draw_networkx_edges(
                G, pos, edgelist=valid, ax=ax,
                edge_color=color, alpha=alpha, width=width,
                arrows=False, style="solid"
            )

    # Draw dependency edges with arrows (key semantic edges)
    dep_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_type") == "depends_on"]
    valid_dep = [(u, v) for u, v in dep_edges if u in pos and v in pos]
    nx.draw_networkx_edges(
        G, pos, edgelist=valid_dep, ax=ax,
        edge_color="#FFD700", alpha=0.9, width=1.8,
        arrows=True, arrowsize=12, arrowstyle="-|>",
        connectionstyle="arc3,rad=0.15"
    )

    # Draw nodes
    for ntype, node_list, size in [
        ("principle",  principles,  1800),
        ("rule_group", rule_groups, 700),
        ("rule",       rules,       80),
        ("scenario",   scenarios,   400),
        ("actor",      actors,      400),
    ]:
        colors = [node_color(G.nodes[n]) for n in node_list]
        nx.draw_networkx_nodes(
            G, pos, nodelist=node_list, ax=ax,
            node_color=colors, node_size=size,
            alpha=0.95, linewidths=0.5, edgecolors="#ffffff"
        )

    # Labels for principles and rule groups only
    principle_labels = {n: G.nodes[n].get("label", n)[:18] for n in principles}
    group_labels     = {n: G.nodes[n].get("label", n)[:22] for n in rule_groups}

    nx.draw_networkx_labels(G, pos, labels=principle_labels, ax=ax,
                            font_size=8, font_color="white", font_weight="bold")
    nx.draw_networkx_labels(G, pos, labels=group_labels, ax=ax,
                            font_size=6, font_color="#cccccc")

    # Legend
    legend_handles = [
        mpatches.Patch(color=NODE_TYPE_COLORS["principle"],  label="Principle (8)"),
        mpatches.Patch(color=NODE_TYPE_COLORS["rule_group"], label="Rule Group (12)"),
        mpatches.Patch(color=NODE_TYPE_COLORS["rule"],       label="Rule (161)"),
        mpatches.Patch(color=NODE_TYPE_COLORS["scenario"],   label="Scenario (15)"),
        mpatches.Patch(color=NODE_TYPE_COLORS["actor"],      label="Actor (10)"),
        mpatches.Patch(color="#FFD700",  label="depends_on edge"),
        mpatches.Patch(color="#9B5DE5",  label="ai_governs edge"),
        mpatches.Patch(color="#F4A261",  label="restricts edge"),
    ]
    ax.legend(handles=legend_handles, loc="lower right",
              facecolor="#1a1a2e", edgecolor="#444", labelcolor="white",
              fontsize=9, framealpha=0.9)

    ax.set_title("IHL Knowledge Graph — Full Overview (206 nodes, 485 edges)",
                 color="white", fontsize=16, fontweight="bold", pad=20)
    ax.axis("off")
    plt.tight_layout()

    out_path = OUT / "ihl_graph_overview.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"Overview saved -> {out_path}")


# ── Plot 2: Rule dependency subgraph (Rules 1-24 + principles) ────────────────
def plot_dependency_subgraph(G: nx.DiGraph):
    # Extract subgraph: rules 1-24, their principle nodes, and dependency edges
    rule_nodes = [f"rule_{i}" for i in range(1, 25)]
    principle_nodes = list(PRINCIPLE_COLORS.keys())
    keep = set(rule_nodes + principle_nodes)
    keep = {n for n in keep if n in G}

    sub = G.subgraph(keep).copy()

    fig, ax = plt.subplots(figsize=(20, 14))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # Layout: principles on outer ring, rules in inner cluster
    pos = {}
    import math

    # Principles — outer circle
    p_list = [n for n in principle_nodes if n in sub]
    for i, n in enumerate(p_list):
        angle = 2 * math.pi * i / len(p_list)
        pos[n] = (5.5 * math.cos(angle), 5.5 * math.sin(angle))

    # Rules 1-13 (distinction cluster) — left
    for i in range(1, 14):
        n = f"rule_{i}"
        if n in sub:
            col = (i - 1) % 7
            row = (i - 1) // 7
            pos[n] = (-5.5 + col * 1.6, 2.5 - row * 1.8)

    # Rule 14 (proportionality) — center
    if "rule_14" in sub:
        pos["rule_14"] = (0, 0)

    # Rules 15-24 (precautions) — right
    for i in range(15, 25):
        n = f"rule_{i}"
        if n in sub:
            col = (i - 15) % 5
            row = (i - 15) // 5
            pos[n] = (2.5 + col * 1.6, 2.5 - row * 1.8)

    # Fill in any missing positions
    for n in sub.nodes():
        if n not in pos:
            pos[n] = (0, -6)

    # Draw edges
    dep_edges    = [(u, v) for u, v, d in sub.edges(data=True) if d.get("edge_type") == "depends_on"]
    related_edges = [(u, v) for u, v, d in sub.edges(data=True) if d.get("edge_type") == "related_to"]
    impl_edges   = [(u, v) for u, v, d in sub.edges(data=True) if d.get("edge_type") == "implements_principle"]

    nx.draw_networkx_edges(sub, pos, edgelist=impl_edges, ax=ax,
                           edge_color="#457B9D", alpha=0.3, width=0.8, arrows=False)
    nx.draw_networkx_edges(sub, pos, edgelist=related_edges, ax=ax,
                           edge_color="#A8DADC", alpha=0.4, width=0.8, arrows=False,
                           style="dashed")
    nx.draw_networkx_edges(sub, pos, edgelist=dep_edges, ax=ax,
                           edge_color="#FFD700", alpha=1.0, width=2.5,
                           arrows=True, arrowsize=16, arrowstyle="-|>",
                           connectionstyle="arc3,rad=0.2", min_target_margin=18)

    # Draw rule nodes — colored by principle
    for n in rule_nodes:
        if n not in sub:
            continue
        rule_id  = int(n.split("_")[1])
        principle = G.nodes[n].get("principle", "distinction")
        color = PRINCIPLE_COLORS.get(principle, "#cccccc")
        size  = 900 if rule_id == 14 else 400
        nx.draw_networkx_nodes(sub, pos, nodelist=[n], ax=ax,
                               node_color=[color], node_size=size,
                               alpha=0.95, linewidths=1.0, edgecolors="white")

    # Draw principle nodes
    for n in p_list:
        color = PRINCIPLE_COLORS.get(n, "#cccccc")
        nx.draw_networkx_nodes(sub, pos, nodelist=[n], ax=ax,
                               node_color=[color], node_size=2200,
                               alpha=0.9, linewidths=1.5, edgecolors="white")

    # Labels
    rule_labels = {f"rule_{i}": str(i) for i in range(1, 25) if f"rule_{i}" in sub}
    p_labels    = {n: n.replace("_", "\n")[:18] for n in p_list}

    nx.draw_networkx_labels(sub, pos, labels=rule_labels, ax=ax,
                            font_size=7, font_color="black", font_weight="bold")
    nx.draw_networkx_labels(sub, pos, labels=p_labels, ax=ax,
                            font_size=7, font_color="white", font_weight="bold")

    # Legend
    legend_handles = [
        mpatches.Patch(color=PRINCIPLE_COLORS["distinction"],     label="Distinction (R1-13)"),
        mpatches.Patch(color=PRINCIPLE_COLORS["proportionality"], label="Proportionality (R14)"),
        mpatches.Patch(color=PRINCIPLE_COLORS["precaution"],      label="Precaution (R15-24)"),
        mpatches.Patch(color="#FFD700",  label="depends_on (directed)"),
        mpatches.Patch(color="#A8DADC",  label="related_to (dashed)"),
        mpatches.Patch(color="#457B9D",  label="implements_principle"),
    ]
    ax.legend(handles=legend_handles, loc="lower right",
              facecolor="#1a1a2e", edgecolor="#444", labelcolor="white",
              fontsize=10, framealpha=0.9)

    ax.set_title("IHL Rule Dependency Subgraph — Rules 1-24 (Distinction / Proportionality / Precaution)",
                 color="white", fontsize=14, fontweight="bold", pad=16)
    ax.axis("off")
    plt.tight_layout()

    out_path = OUT / "ihl_graph_dependency.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"Dependency subgraph saved -> {out_path}")


if __name__ == "__main__":
    print("Loading graph...")
    G = load_graph()
    print(f"Loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print("Rendering overview...")
    plot_overview(G)
    print("Rendering dependency subgraph...")
    plot_dependency_subgraph(G)
    print("\nDone. Open the PNGs in Downloads:")
    print("  ihl_graph_overview.png   -- full 206-node graph by layer")
    print("  ihl_graph_dependency.png -- rules 1-24 dependency structure")
