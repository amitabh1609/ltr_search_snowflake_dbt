"""Structural document features — looked up from pre-computed cache."""


def compute_structural_features(precomputed: dict) -> dict:
    return {
        "section_type_encoded": precomputed.get("section_type_encoded", 1),
        "heading_depth": precomputed.get("heading_depth", 2),
        "chunk_position": precomputed.get("chunk_position", 0.5),
        "url_depth": precomputed.get("url_depth", 3),
        "source_system_encoded": precomputed.get("source_system_encoded", 0),
    }
