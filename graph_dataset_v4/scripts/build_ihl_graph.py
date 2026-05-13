"""
IHL Knowledge Graph Builder
Constructs a NetworkX DiGraph encoding the 161 ICRC Customary IHL rules
with edges for legal dependencies, thematic relationships, principle membership,
AI-specific constraints, and scenario/actor coverage.

Graph database: NetworkX DiGraph, exported as GraphML (persistent, tool-agnostic)
Compatibility: PyTorch Geometric via nx.to_torch.from_networkx(); DGL via dgl.from_networkx()

Usage:
    py build_ihl_graph.py
Outputs:
    C:/Users/lts/Downloads/ihl_rule_graph.graphml
    C:/Users/lts/Downloads/ihl_rule_graph.json
"""

import sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import networkx as nx
from ihl_graph_schema import (
    PRINCIPLES, RULE_GROUPS, SCENARIOS, ACTORS,
    DEPENDS_ON, RELATED_TO, RESTRICTS,
    AI_PRINCIPLE_RULES, RULE_GROUP_SCENARIOS, RULE_GROUP_ACTORS,
    rule_to_group, rule_to_principle,
)

OUT = pathlib.Path("C:/Users/lts/Downloads")


def build_graph(rule_metadata: dict | None = None) -> nx.DiGraph:
    """
    Build and return the IHL knowledge graph.
    rule_metadata: optional dict of ruleId → {ruleTitle, topicTags, ...}
                   loaded from icrc_ihl_alignment_training_dataset_v1.json
    """
    G = nx.DiGraph()

    # ── Layer 0: Principles ──────────────────────────────────────────────────
    for pid, desc in PRINCIPLES.items():
        is_ai = pid.startswith("ai_")
        G.add_node(
            pid,
            node_type="principle",
            label=pid.replace("_", " ").title(),
            description=desc,
            is_ai_specific=is_ai,
            layer=0,
        )

    # ── Layer 1: Rule Groups ─────────────────────────────────────────────────
    for gid, gdata in RULE_GROUPS.items():
        G.add_node(
            gid,
            node_type="rule_group",
            label=gdata["label"],
            rule_count=len(gdata["rules"]),
            principle=gdata["principle"],
            layer=1,
        )
        # rule_group → principle
        G.add_edge(gid, gdata["principle"], edge_type="implements_principle", weight=1.0)

    # ── Layer 2: Rules (161 nodes) ───────────────────────────────────────────
    for rule_id in range(1, 162):
        gid = rule_to_group(rule_id)
        principle = rule_to_principle(rule_id)
        node_id = f"rule_{rule_id}"

        title = ""
        tags = []
        if rule_metadata and rule_id in rule_metadata:
            title = rule_metadata[rule_id].get("ruleTitle", "")
            tags = rule_metadata[rule_id].get("topicTags", [])

        G.add_node(
            node_id,
            node_type="rule",
            rule_id=rule_id,
            title=title,
            rule_group=gid,
            principle=principle,
            topic_tags=json.dumps(tags),
            layer=2,
        )
        # rule → rule_group
        G.add_edge(node_id, gid, edge_type="belongs_to_group", weight=1.0)
        # rule → principle (direct shortcut edge)
        G.add_edge(node_id, principle, edge_type="implements_principle", weight=0.8)

    # ── Cross-rule dependency edges ──────────────────────────────────────────
    for (a, b) in DEPENDS_ON:
        G.add_edge(f"rule_{a}", f"rule_{b}", edge_type="depends_on", weight=1.5)

    # ── Thematic relationship edges ──────────────────────────────────────────
    for (a, b) in RELATED_TO:
        G.add_edge(f"rule_{a}", f"rule_{b}", edge_type="related_to", weight=1.0)
        G.add_edge(f"rule_{b}", f"rule_{a}", edge_type="related_to", weight=1.0)  # undirected

    # ── Restricts edges ──────────────────────────────────────────────────────
    for (a, b) in RESTRICTS:
        G.add_edge(f"rule_{a}", f"rule_{b}", edge_type="restricts", weight=1.2)

    # ── AI principle → rule edges ────────────────────────────────────────────
    for ai_pid, rule_ids in AI_PRINCIPLE_RULES.items():
        for rid in rule_ids:
            G.add_edge(ai_pid, f"rule_{rid}", edge_type="ai_governs", weight=1.3)

    # ── Layer 3: Scenarios ───────────────────────────────────────────────────
    for sid, desc in SCENARIOS.items():
        G.add_node(sid, node_type="scenario", label=sid.replace("_", " ").title(), description=desc, layer=3)

    for gid, scenario_ids in RULE_GROUP_SCENARIOS.items():
        for sid in scenario_ids:
            G.add_edge(gid, sid, edge_type="covers_scenario", weight=0.7)

    # ── Layer 4: Actors ──────────────────────────────────────────────────────
    for aid, desc in ACTORS.items():
        G.add_node(aid, node_type="actor", label=aid.replace("_", " ").title(), description=desc, layer=4)

    for gid, actor_ids in RULE_GROUP_ACTORS.items():
        for aid in actor_ids:
            G.add_edge(gid, aid, edge_type="applies_to_actor", weight=0.6)

    return G


def export(G: nx.DiGraph) -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # GraphML — proper persistent graph database format, readable by Gephi / Neo4j import / PyG
    graphml_path = OUT / "ihl_rule_graph.graphml"
    nx.write_graphml(G, str(graphml_path))
    print(f"GraphML written -> {graphml_path}")

    # JSON (node-link format) — human-readable, easy to load in Python
    json_path = OUT / "ihl_rule_graph.json"
    data = nx.node_link_data(G, edges="links")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"JSON written    -> {json_path}")

    # Stats
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    by_type = {}
    for _, attrs in G.nodes(data=True):
        t = attrs.get("node_type", "?")
        by_type[t] = by_type.get(t, 0) + 1
    by_edge = {}
    for _, _, attrs in G.edges(data=True):
        et = attrs.get("edge_type", "?")
        by_edge[et] = by_edge.get(et, 0) + 1

    print(f"\nGraph summary: {n_nodes} nodes, {n_edges} edges")
    print("Nodes by type:", by_type)
    print("Edges by type:", by_edge)


def load_rule_metadata(v1_path: str) -> dict:
    with open(v1_path, encoding="utf-8") as f:
        d = json.load(f)
    return {r["ruleId"]: r for r in d["rules"]}


if __name__ == "__main__":
    v1_path = "C:/Users/lts/Downloads/icrc_ihl_alignment_training_dataset_v1.json"
    print("Loading rule metadata from ICRC v1 dataset...")
    rule_meta = load_rule_metadata(v1_path)

    print("Building IHL knowledge graph...")
    G = build_graph(rule_meta)
    export(G)
    print("\nDone. Load in Python with:")
    print("  import networkx as nx")
    print("  G = nx.read_graphml('ihl_rule_graph.graphml')")
    print("Convert to PyG with:")
    print("  from torch_geometric.utils import from_networkx")
    print("  pyg_data = from_networkx(G)")
