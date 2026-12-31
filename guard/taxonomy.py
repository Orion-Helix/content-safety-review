"""Validate three-level categories and measure the impact of a catalog migration."""

import hashlib
import json
import unicodedata
from collections import Counter


def normalize(label):
    return unicodedata.normalize("NFKC", label).strip()


class Catalog:
    def __init__(self, entries):
        self.paths = {}
        taken = set()
        for key, labels in entries:
            key = normalize(key)
            if isinstance(labels, str):
                labels = labels.split("/")
            path = tuple(map(normalize, labels))
            if len(path) != 3 or not all(path) or not key:
                raise ValueError("category requires an id and three non-empty levels")
            if key in self.paths or path in taken:
                raise ValueError("duplicate category id or normalized path")
            self.paths[key] = path
            taken.add(path)
        if not self.paths:
            raise ValueError("empty catalog")

    @classmethod
    def from_rules(cls, rules):
        return cls((r["id"], r["family"]) for r in rules)

    def describe(self):
        parents = {path[:2] for path in self.paths.values()}
        top = Counter(path[0] for path in self.paths.values())
        version = hashlib.sha256(json.dumps(self.paths, sort_keys=True).encode()).hexdigest()[:12]
        return dict(
            version=version,
            levels=[len(top), len(parents), len(self.paths)],
            leaves_by_root=dict(top),
        )

    def compare(self, new):
        old_keys, new_keys = self.paths.keys(), new.paths.keys()
        return dict(
            added=sorted(new_keys - old_keys),
            removed=sorted(old_keys - new_keys),
            changed=sorted(k for k in old_keys & new_keys if self.paths[k] != new.paths[k]),
        )
