"""Score fusion: combine vector similarity with a structural signal.

The vector candidate gives you a similarity score. The traversal context
gives you graph evidence — does the recipe actually have a cuisine, an
author, and ingredients in the KG? Fuse the two into a single ranked
score so retrieval that's both semantically similar AND graph-rich rises
to the top.
"""

from __future__ import annotations


# Course-provided constant — the per-context-field boost. Combining a
# vector score in [0, 1] with three boosts of 0.1 keeps the final score
# in a comparable range.
STRUCTURAL_BOOST_PER_FIELD = 0.1


def fuse(
    vector_results: list[dict],
    contexts: dict[str, dict],
) -> list[dict]:
    """Combine vector similarity with structural completeness into a single ranking.

    Arguments:
      vector_results: output of vector_candidates() — list of
        {"recipe_id", "name", "score"} dicts ordered by vector score DESC.
      contexts: a mapping recipe_id -> context dict (the output of
        expand_context() for that recipe).

    Returns: a list of dicts, each with keys:
      - "recipe_id" (str)
      - "name" (str)
      - "score" (float): the FUSED score (NOT the raw vector score)
      - "context" (dict): the context dict from `contexts`
    Ordered by fused score DESC.

    Fusion rule (use this exact rule):
      final_score = vector_score
                  + STRUCTURAL_BOOST_PER_FIELD * (1 if cuisine is non-empty else 0)
                  + STRUCTURAL_BOOST_PER_FIELD * (1 if author  is non-empty else 0)
                  + STRUCTURAL_BOOST_PER_FIELD * (1 if ingredients is non-empty else 0)

    A "non-empty" context field is one that is not None and (for the list
    field) not an empty list.
    """
    fused_results = []

    default_context = {
        "cuisine": None,
        "author": None,
        "ingredients": [],
    }

    for result in vector_results:
        recipe_id = result["recipe_id"]

        # Look up the graph context for this recipe.
        # If it is missing for any reason, use an empty safe context.
        context = contexts.get(recipe_id, default_context)

        cuisine = context.get("cuisine")
        author = context.get("author")
        ingredients = context.get("ingredients") or []

        # Each non-empty structural field adds a small fixed boost.
        structural_boost = 0.0

        if cuisine is not None:
            structural_boost += STRUCTURAL_BOOST_PER_FIELD

        if author is not None:
            structural_boost += STRUCTURAL_BOOST_PER_FIELD

        if ingredients:
            structural_boost += STRUCTURAL_BOOST_PER_FIELD

        final_score = float(result["score"]) + structural_boost

        fused_results.append(
            {
                "recipe_id": recipe_id,
                "name": result["name"],
                "score": final_score,
                "context": context,
            }
        )

    # Higher fused score should rank first.
    fused_results.sort(key=lambda item: item["score"], reverse=True)

    return fused_results
