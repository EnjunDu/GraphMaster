import json
import logging
import os
import tempfile
import re
from typing import Tuple
from transformers import TextGenerationPipeline
from perception_agent import GraphPerceptionAgent
from enhancement_agent import GraphEnhancementAgent
from evaluation_agent import GraphEvaluationAgent


def save_enhanced_data_to_file(enhanced_file_path, enhanced_json_str):
    with open(enhanced_file_path, encoding="utf-8") as src:
        data = json.load(src)
    by_id = {str(x["node_id"]): x for x in data}
    seen = {x["text"].strip().casefold() for x in data}
    labels = {x["label"] for x in data if x["mask"] == "Train"}
    accepted = []
    next_id = max((int(k) for k in by_id if k.isdecimal()), default=-1) + 1
    for node in json.loads(enhanced_json_str):
        text = node["text"].strip().casefold()
        if not text or text in seen or node["label"] not in labels:
            continue
        neighbors = list(dict.fromkeys(by_id[str(v)]["node_id"] for v in node["neighbors"] if str(v) in by_id))
        if not neighbors:
            continue
        seen.add(text)
        new = dict(node, node_id=next_id, mask="Train", neighbors=neighbors)
        for v in neighbors:
            by_id[str(v)]["neighbors"].append(next_id)
        accepted.append(new)
        next_id += 1
    if accepted:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                         dir=os.path.dirname(os.path.abspath(enhanced_file_path))) as tmp:
            json.dump(data + accepted, tmp, ensure_ascii=False)
        os.replace(tmp.name, enhanced_file_path)
    return accepted


class ManagerAgent:
    """
    Manager Agent - orchestrates the RAG-based enhancement pipeline
    Coordinates retrieval (perception), generation (enhancement), and verification (evaluation)
    """

    def __init__(
        self,
        text_generation_pipeline: TextGenerationPipeline,
        perception_agent: GraphPerceptionAgent,
        enhancement_agent: GraphEnhancementAgent,
        evaluation_agent: GraphEvaluationAgent,
        data_file: str,
        enhancement_mode: str = None,
        target_label: int = None,
        label_target_size: int = 0,
        coverage: bool = False,
    ):
        self.text_generation = text_generation_pipeline
        self.perception_agent = perception_agent
        self.enhancement_agent = enhancement_agent
        self.evaluation_agent = evaluation_agent
        self.data_file = data_file
        self.coverage = coverage
        self.attempts = {}
        if coverage:
            if enhancement_mode == "semantic":
                raise ValueError("Coverage sampling requires topological enhancement")
            enhancement_mode = "topological"
            with open(data_file, encoding="utf-8") as src:
                self.reference_ids = {x["node_id"] for x in json.load(src) if x["mask"] == "Train"}
        if not data_file.endswith("_enhanced.json"):
            self.data_file = os.path.splitext(data_file)[0] + "_enhanced.json"
            if not os.path.exists(self.data_file):
                import shutil
                shutil.copyfile(data_file, self.data_file)
            self.perception_agent.refresh(self.data_file)
        
        self.enhancement_mode = enhancement_mode  # None means automatic decision
        self.target_label = target_label
        self.label_target_size = label_target_size
        
        self.lambda_sem = self.lambda_struct = self.lambda_bal = 1 / 3
        self.fixed_mode = enhancement_mode
        self.fixed_label = target_label
        self.enhancement_agent.encode_texts = self.perception_agent.encode_texts
        self.rejections = 0
        
        self.iteration_history = []
        
        self.initial_environment_report = None
        
    def _coverage_target(self, report):
        state = json.loads(report)
        counts = state["LabelDistribution"]
        degrees = state["ClassMeanDegree"]
        available = [k for k, count in counts.items()
                     if (not self.label_target_size or count < self.label_target_size)
                     and (self.fixed_label is None or k == str(self.fixed_label))]
        if not available:
            return None
        label = min(available, key=lambda k: (self.attempts.get(k, 0),
                                              counts[k] * (1 + degrees[k]) ** 0.5, k))
        self.attempts[label] = self.attempts.get(label, 0) + 1
        return int(label)

    def run_manager_pipeline(
        self, 
        early_stopping: int = 10, 
        current_iteration: int = 0,
        current_data_str: str = None
    ) -> Tuple[str, bool]:
        p = self.perception_agent
        report = p.generate_environment_report(require_label_distribution=True)
        if self.initial_environment_report is None:
            self.initial_environment_report = report
        counts = json.loads(report)["LabelDistribution"]
        if not counts:
            raise ValueError("Training nodes are required for synthesis")
        self.enhancement_mode = self.fixed_mode or self._decide_enhancement_mode(report)
        self.target_label = None
        if self.coverage:
            self.target_label = self._coverage_target(report)
            if self.target_label is None:
                return "[]", False
            count = counts[str(self.target_label)]
            sampled = p.coverage_sampling(self.target_label, self.reference_ids)
            target = self.label_target_size or count + int(0.15 * len(sampled))
            remaining = target - count
        elif self.enhancement_mode == "topological":
            self.target_label = self.fixed_label if self.fixed_label is not None else int(min(counts, key=counts.get))
            target = self.label_target_size or max(counts.values())
            remaining = target - counts.get(str(self.target_label), 0)
            sampled = p.decide_label_sampling(self.target_label, target)
        else:
            target = 0
            sampled = p.decide_sampling()
        if not sampled:
            return "[]", False
        knowledge = p.knowledge(sampled, text_limit=600) if self.coverage else p.knowledge(sampled)
        generated = self.enhancement_agent.enhance_graph(
            knowledge, report, self.enhancement_mode, self.target_label, target)
        if self.target_label is not None:
            generated = json.dumps(json.loads(generated)[:max(0, remaining)])
        if not json.loads(generated):
            self.rejections += 1
            return "[]", self.rejections < early_stopping
        evaluated, keep_going = self.evaluation_agent.evaluate_graph(
            knowledge, generated, self.initial_environment_report, report,
            self.enhancement_mode, self.target_label, p, early_stopping)
        accepted = save_enhanced_data_to_file(self.data_file, evaluated)
        if accepted:
            self.rejections = 0
            p.refresh(self.data_file)
            self._update_adaptive_weights(report, self.enhancement_mode)
        else:
            self.rejections += 1
        self.iteration_history.append(dict(iteration=current_iteration + 1, mode=self.enhancement_mode,
                                           accepted=len(accepted), target=self.target_label))
        logging.getLogger("main_logger").info("Iteration result %s", self.iteration_history[-1])
        return json.dumps(accepted, ensure_ascii=False), keep_going and self.rejections < early_stopping
    
    def _decide_enhancement_mode(self, environment_report: str) -> str:
        weights = (self.lambda_sem, self.lambda_struct, self.lambda_bal)
        prompt = (f"As graph manager, select semantic for text diversity or topological to address "
                  f"minority class imbalance or weak connectivity. Semantic, structural and balance weights "
                  f"are {weights}. Report {environment_report}. Return only semantic or topological.")
        decision = self.text_generation(prompt, max_new_tokens=64, do_sample=False,
                                        return_full_text=False)[0]["generated_text"].lower()
        counts = json.loads(environment_report)["LabelDistribution"].values()
        match = re.search(r"\b(semantic|topological)\b", decision)
        if max(counts) == min(counts):
            return "semantic"
        return match.group(1) if match else ("topological" if max(counts) > 3 * min(counts) else "semantic")
    
    def _update_adaptive_weights(self, environment_report: str, mode: str):
        def utilities(report):
            counts = report["LabelDistribution"].values()
            graph = report["Graph"]
            return (report["SemanticDistribution"]["mean_edge_cosine"],
                    1 - graph["components"] / graph["num_nodes"], min(counts) / max(counts))
        before = utilities(json.loads(environment_report))
        after = utilities(json.loads(self.perception_agent.generate_environment_report(True)))
        weights = (self.lambda_sem, self.lambda_struct, self.lambda_bal)
        updated = [max(0.01, w + 0.05 * (y - x)) for w, x, y in zip(weights, before, after)]
        self.lambda_sem, self.lambda_struct, self.lambda_bal = [w / sum(updated) for w in updated]
