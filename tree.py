"""
The growing knowledge tree. Simplified re-implementation of the insert/reorganize
idea from Stanford STORM/Co-STORM's mind-map module (knowledge_storm package) —
not a literal port. A branch is a named node that can hold child branches and/or
leaves (findings). Persisted as one JSON file per run, rewritten in full on every
insertion batch (see engineering-plan.md §3 — this is short-term, run-scoped state).
"""

import json
import os
from dataclasses import dataclass, field, asdict


@dataclass
class Finding:
    text: str
    source_url: str
    source_title: str
    segment_text: str  # stored passage, search snippet, or grounded/generated span
    confidence: float
    round: int
    evidence_kind: str = "legacy_generated_segment"


@dataclass
class TreeNode:
    name: str
    children: dict = field(default_factory=dict)   # name -> TreeNode
    leaves: list = field(default_factory=list)      # list[Finding]

    def to_dict(self):
        return {
            "name": self.name,
            "children": {k: v.to_dict() for k, v in self.children.items()},
            "leaves": [asdict(f) for f in self.leaves],
        }

    @staticmethod
    def from_dict(d):
        node = TreeNode(name=d["name"])
        node.children = {k: TreeNode.from_dict(v) for k, v in d["children"].items()}
        node.leaves = [Finding(**f) for f in d["leaves"]]
        return node


class Tree:
    def __init__(self, root_name="root"):
        self.root = TreeNode(root_name)

    def branch_count(self) -> int:
        return len(self.root.children)

    def depth(self) -> int:
        def _depth(node):
            if not node.children:
                return 1
            return 1 + max(_depth(c) for c in node.children.values())
        return _depth(self.root) - 1  # don't count the invisible root

    def get_or_create_branch(self, path: list[str]) -> TreeNode:
        node = self.root
        for name in path:
            if name not in node.children:
                node.children[name] = TreeNode(name)
            node = node.children[name]
        return node

    def add_leaf(self, path: list[str], finding: Finding):
        node = self.get_or_create_branch(path)
        node.leaves.append(finding)

    def outline(self, node=None, indent=0) -> str:
        node = node or self.root
        lines = []
        for name, child in node.children.items():
            lines.append("  " * indent + f"- {name} ({len(child.leaves)} leaves)")
            lines.append(self.outline(child, indent + 1))
        return "\n".join(l for l in lines if l)

    def evidence_summary(self, max_chars: int = 14000) -> str:
        """Human/model-readable evidence, not just branch names and counts."""
        lines = []
        for path, finding in self.all_leaves_with_path():
            location = " > ".join(path) or "Unsorted"
            status = finding.evidence_kind.replace("_", " ")
            lines.append(
                f"[{location}] {finding.segment_text}\n"
                f"Source: {finding.source_title} — {finding.source_url or '(no source URL)'} "
                f"({status})"
            )
        text = "\n\n".join(lines)
        return text[:max_chars] + ("\n[additional evidence omitted from this review packet]" if len(text) > max_chars else "")

    def all_leaves_with_path(self, node=None, path=()) -> list[tuple[list[str], Finding]]:
        node = node or self.root
        out = []
        for f in node.leaves:
            out.append((list(path), f))
        for name, child in node.children.items():
            out.extend(self.all_leaves_with_path(child, path + (name,)))
        return out

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.root.to_dict(), fh, indent=2)

    @staticmethod
    def load(path: str) -> "Tree":
        t = Tree()
        with open(path) as fh:
            t.root = TreeNode.from_dict(json.load(fh))
        return t
