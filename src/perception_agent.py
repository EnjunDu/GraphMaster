import json
from collections import Counter, defaultdict
from sentence_transformers import SentenceTransformer
import random
import networkx as nx
import matplotlib.pyplot as plt
import community.community_louvain as community_louvain
from transformers import TextGenerationPipeline
import numpy as np
import re
import logging

class GraphPerceptionAgent:
    """
    Perception Agent - implements the retrieval component of the RAG paradigm:
    - Constructs the graph from data
    - Performs semantic-enriched community detection
    - Implements query-conditioned community identification
    - Provides mode-adaptive seed selection strategy
    - Executes hierarchical stochastic diffusion sampling
    - Generates comprehensive environment reports
    """

    def __init__(self,
                 data_file: str,
                 llm_pipeline: TextGenerationPipeline,
                 max_new_tokens: int = 1024,
                 top_percent: float = 0.1,
                 sample_size: int = 30, encoder=None):
        """
        :param data_file: JSON file with graph node information
        :param llm_pipeline: LLM text generation pipeline
        :param max_new_tokens: Maximum new tokens for generation
        :param top_percent: Percentage of top PPR nodes to consider
        :param sample_size: Number of nodes to sample
        """
        self.data_file = data_file
        self.llm_pipeline = llm_pipeline
        self.max_new_tokens = max_new_tokens
        self.top_percent = top_percent
        self.sample_size = sample_size
        self.encoder = encoder if encoder is not None else SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
        self.text_cache = {}
        self.G = None
        self.partition = {}
        self.sorted_communities = []
        self.ppr_scores = {}

        self.node_embeddings = {}

        self._build_graph_from_data()
        self._run_louvain_partition()
        self._sort_communities_by_size()

    def generate_environment_report(self, require_label_distribution=False, data_file=None) -> str:
        """
        Generates comprehensive environmental status report encapsulating multi-scale properties:
        R_t = (ρ_global, {ρ_class^c}_c=1^C, {ρ_comm^i}_i=1^|C|, D_struct, D_sem)
        
        :param require_label_distribution: Whether to include label distribution
        :param data_file: Optional - rebuild graph from this file for enhanced state report
        :return: Environmental report as JSON string
        """
        if data_file is not None and data_file != self.data_file:
            other = GraphPerceptionAgent(data_file, self.llm_pipeline, self.max_new_tokens,
                                         self.top_percent, self.sample_size, self.encoder)
            return other.generate_environment_report(require_label_distribution)
        if require_label_distribution in self.reports:
            return self.reports[require_label_distribution]
        n, m = len(self.G), self.G.number_of_edges()
        degrees = [d for _, d in self.G.degree()]
        sizes = Counter(self.partition.values())
        report = {
            "Graph": {"num_nodes": n, "num_edges": m, "avg_degree": 2 * m / n,
                      "density": nx.density(self.G), "components": nx.number_connected_components(self.G)},
            "Communities": {"count": len(sizes), "largest": sorted(sizes.values(), reverse=True)[:10]},
            "StructuralDistribution": {"isolates": degrees.count(0), "quartiles": np.percentile(degrees, [25, 50, 75]).tolist()},
            "SemanticDistribution": self.semantic_stats
        }
        if require_label_distribution:
            report["LabelDistribution"] = self._compute_label_distribution()
            class_degrees = defaultdict(list)
            for node, attrs in self.G.nodes(data=True):
                if attrs["mask"] == "Train":
                    class_degrees[str(attrs["label"])].append(self.G.degree(node))
            report["ClassMeanDegree"] = {k: round(float(np.mean(v)), 3) for k, v in class_degrees.items()}
        report["Summary"] = self._call_generation(
            "As graph perception agent, summarize connectivity and training imbalance in one sentence. " + json.dumps(report))
        self.reports[require_label_distribution] = json.dumps(report, ensure_ascii=False)
        return self.reports[require_label_distribution]

    def _compute_label_distribution(self):
        """
        Computes label distribution across the graph.
        """
        return dict(Counter(str(a["label"]) for _, a in self.G.nodes(data=True) if a["mask"] == "Train"))

    
    def _build_graph_from_data(self):
        """
        Builds graph from data file, including text embeddings for semantic analysis.
        """
        self.reports = {}
        self.G = nx.Graph()
        with open(self.data_file, encoding="utf-8") as f:
            nodes = json.load(f)
        ids = {str(x["node_id"]): x["node_id"] for x in nodes}
        if not nodes or len(ids) != len(nodes):
            raise ValueError("Graph must contain nodes with unique IDs")
        self.node_embeddings = {}
        self.encode_texts([x["text"] for x in nodes])
        for x in nodes:
            key = x["node_id"]
            self.node_embeddings[key] = self.text_cache[x["text"]]
            self.G.add_node(key, text=x["text"], mask=x["mask"],
                            label=x["label"] if x["mask"] == "Train" else None)
            self.G.add_edges_from((key, ids[str(v)]) for v in x["neighbors"])

    def refresh(self, path):
        self.data_file = path
        self._build_graph_from_data()
        self._run_louvain_partition()
        self._sort_communities_by_size()

    def encode_texts(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.text_cache))
        if missing:
            vectors = self.encoder.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            self.text_cache.update(zip(missing, vectors))
        return np.asarray([self.text_cache[t] for t in texts])

    def knowledge(self, sampled):
        selected = set(sampled)
        return json.dumps([
            dict(node_id=u, text=self.G.nodes[u]["text"][:1100], label=self.G.nodes[u]["label"],
                 mask="Train", neighbors=[v for v in self.G[u] if v in selected])
            for u in sampled if self.G.nodes[u]["mask"] == "Train"
        ], ensure_ascii=False)

    def _compute_text_embedding(self, text: str):
        """
        Computes text embedding vector.
        Production implementation would use a real text embedding model.
        """
        return self.encode_texts([text])[0]

    def _run_louvain_partition(self, gamma: float = 0.5):
        """
        Implements semantic-enriched modularity maximization:
        Q_sem = 1/2m ∑_{i,j} [A_{ij} - γ * k_i*k_j/2m - (1-γ) * d_sem(x_i, x_j)/∑_{l,m} d_sem(x_l, x_m)] * δ(c_i, c_j)
        
        :param gamma: Balance between topological (1) and semantic (0) information
        """
        similarities = []
        for u, v in self.G.edges():
            sim = float(np.dot(self.node_embeddings[u], self.node_embeddings[v]))
            similarities.append(sim)
            structural_part = gamma
            semantic_part = (1.0 - gamma) * max(0.0, sim)
            w_uv = max(0.001, structural_part + semantic_part)  # Ensure positive weight
            self.G[u][v]["weight"] = w_uv
        self.semantic_stats = {"mean_edge_cosine": float(np.mean(similarities)) if similarities else 0.0,
                               "std_edge_cosine": float(np.std(similarities)) if similarities else 0.0}
        self.partition = community_louvain.best_partition(self.G, weight="weight", random_state=42)

    def _sort_communities_by_size(self):
        """
        Sorts community IDs by size (number of nodes) in descending order.
        """
        if not self.partition:
            self.sorted_communities = []
            return

        community_nodes = {}
        for node, comm_id in self.partition.items():
            community_nodes.setdefault(comm_id, []).append(node)

        self.sorted_communities = sorted(
            community_nodes.keys(),
            key=lambda c: len(community_nodes[c]),
            reverse=True
        )

    def decide_sampling(self, visualize: bool = False) -> list:
        """
        Implements mode-adaptive seed selection for semantic enhancement:
        C_b = argmin_i |C_i| * (1 + μ * Var({x_j : v_j ∈ C_i}))
        
        Followed by hierarchical stochastic diffusion sampling.
        """
        groups = defaultdict(list)
        for u, c in self.partition.items():
            if self.G.nodes[u]["mask"] == "Train":
                groups[c].append(u)
        if not groups:
            return []
        scores = {}
        for c, nodes in groups.items():
            vectors = [self.node_embeddings[u] for u in nodes]
            scores[c] = len(nodes) * (1 + 0.5 * np.var(vectors, axis=0).sum())
        minimum = min(scores.values())
        seed = random.choice([c for c in scores if scores[c] == minimum])
        self.ppr_scores = self._calculate_ppr_scores(seed)
        return self._sample_training_nodes(self.ppr_scores, groups[seed], visualize)

    def _sample_training_nodes(self, scores, seeds, visualize):
        train = [u for u, a in self.G.nodes(data=True) if a["mask"] == "Train"]
        random.shuffle(train)
        train.sort(key=lambda u: scores.get(u, 0), reverse=True)
        k = min(len(train), self.sample_size)
        if k == 0:
            return []
        pool = train[:max(k, int(self.top_percent * len(train)))]
        peak = scores.get(train[0], 0) or 1.0
        chosen = [u for u in pool if random.random() < min(1, 2 * scores.get(u, 0) / peak)]
        diverse = {}
        for u in pool:
            diverse.setdefault(self.partition[u], u)
        anchors = random.sample(seeds, min(len(seeds), max(1, k // 3)))
        result = list(dict.fromkeys(anchors + list(diverse.values())[:3] + chosen + pool))[:k]
        if visualize:
            self._visualize_sampling(result)
        return result

    def decide_label_sampling(self, target_label: int, label_target_size: int, visualize: bool = False) -> list:
        """
        Selects nodes from minority classes for topological enhancement:
        C_b = {v_j ∈ V_train : y_j = argmax_c φ_imbal(c)}
        
        where φ_imbal(c) = max_{c'} |V_{c'}|/|V_c| quantifies class imbalance.
        """
        main_logger = logging.getLogger("main_logger")
        if target_label is None or label_target_size <= 0:
            main_logger.warning("[GraphPerceptionAgent] Topological enhancement but invalid target_label or label_target_size.")
            return []

        label_nodes = [n for n, attr in self.G.nodes(data=True)
                       if attr.get('label') == target_label and attr.get('mask') == "Train"]
        current_label_count = len(label_nodes)

        main_logger.info(f"[GraphPerceptionAgent] Found {current_label_count} nodes with label={target_label}.")

        label_counts = self._compute_label_distribution()
        max_label_count = max(int(count) for count in label_counts.values())
        imbalance_factor = max_label_count / (current_label_count + 1e-6)  # Avoid division by zero
        
        main_logger.info(f"[GraphPerceptionAgent] Imbalance factor for label={target_label}: {imbalance_factor:.2f}")

        if current_label_count >= label_target_size:
            main_logger.info("[GraphPerceptionAgent] We already have enough nodes for that label.")
            return []

        if not label_nodes:
            return []
        ppr = nx.pagerank(self.G, alpha=0.85, personalization=dict.fromkeys(label_nodes, 1.0), max_iter=300)
        return self._sample_training_nodes(ppr, label_nodes, visualize)

    def _visualize_sampling(self, sampled_nodes):
        """
        Visualizes sampled nodes with PPR score information.
        """
        pos = nx.spring_layout(self.G, seed=42)
        plt.figure(figsize=(12, 10))

        nx.draw_networkx_nodes(self.G, pos, node_color="lightgray", node_size=50, alpha=0.6)

        nx.draw_networkx_nodes(self.G, pos, nodelist=sampled_nodes, node_color="red", node_size=100, alpha=0.9)

        if self.ppr_scores:
            ppr_nodes = set(self.ppr_scores.keys()) - set(sampled_nodes)
            if ppr_nodes:
                ppr_values = [self.ppr_scores[node] for node in ppr_nodes]
                nx.draw_networkx_nodes(self.G, pos, nodelist=list(ppr_nodes),
                                       node_color=ppr_values, cmap=plt.cm.Blues,
                                       node_size=70, alpha=0.8)

                sm = plt.cm.ScalarMappable(cmap=plt.cm.Blues)
                sm.set_array([min(ppr_values), max(ppr_values)])
                plt.colorbar(sm, label="PPR Score")

        nx.draw_networkx_edges(self.G, pos, width=0.5, alpha=0.3)

        node_labels = {node: node for node in sampled_nodes}
        nx.draw_networkx_labels(self.G, pos, labels=node_labels, font_size=8)

        plt.title("Sampled Nodes with PPR Scores Visualization")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig("ppr_sampling_visualization.png", dpi=300)
        plt.show()

    def _calculate_ppr_scores(self, community_id):
        """
        Implements hierarchical stochastic diffusion using Personalized PageRank.
        π^(k+1) = αv + (1-α)W^T π^(k)
        """
        main_logger = logging.getLogger("main_logger")

        community_nodes = [node for node, comm in self.partition.items() if comm == community_id]

        if not community_nodes:
            main_logger.warning(f"[GraphPerceptionAgent] No nodes found in community {community_id}")
            return {}

        main_logger.info(f"[GraphPerceptionAgent] Calculating PPR scores for {len(community_nodes)} nodes in community {community_id}")

        personalization = {node: 0.0 for node in self.G.nodes()}
        for node in community_nodes:
            personalization[node] = 1.0 / len(community_nodes)

        try:
            ppr = nx.pagerank(self.G, alpha=0.85, personalization=personalization)
            main_logger.info(f"[GraphPerceptionAgent] Calculated PPR scores for {len(ppr)} nodes")
            return ppr
        except Exception as e:
            main_logger.error(f"[GraphPerceptionAgent] Error calculating PPR: {e}")
            return {}

    def _call_generation(self, prompt: str) -> str:
        """
        Calls LLM for text generation with error handling.
        """
        return self.llm_pipeline(prompt, max_new_tokens=min(self.max_new_tokens, 256),
                                 return_full_text=False, do_sample=False)[0]["generated_text"].strip()

    def _extract_json(self, text: str) -> dict:
        """
        Extracts JSON data from LLM-generated text.
        """
        main_logger = logging.getLogger("main_logger")
        json_pattern = r'\{[^{}]*\}'
        match = re.search(json_pattern, text)

        if match:
            json_str = match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                main_logger.error(f"[GraphPerceptionAgent] Failed to parse JSON: {json_str}")

        comm_id_pattern = r'"selected_community_id"\s*:\s*(\d+)'
        match = re.search(comm_id_pattern, text)
        if match:
            return {"selected_community_id": match.group(1)}

        return {}