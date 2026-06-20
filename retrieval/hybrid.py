"""Hybrid GraphRAG retrieval:

  1. Embed the natural-language query (sentence-transformers).
  2. Use Neo4j's native vector index to retrieve top-k vector-similar recipes.
  3. For each candidate recipe, traverse one Cypher hop to gather context
     (cuisine name, author, ingredient list).
  4. Fuse vector similarity + structural signal into a single ranked score.

Returns: list of {recipe_id, name, score, context} ordered by score DESC.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from .vector_search import vector_candidates
from .traversal import expand_context
from .fuse import fuse


def hybrid_retrieve(
    driver,
    embedder: SentenceTransformer,
    query: str,
    k: int = 10,
) -> list[dict]:
    """Run the full hybrid pipeline for a single natural-language query.

    Arguments:
      driver: a Neo4j driver instance
      embedder: a SentenceTransformer (from retrieval.embed.get_embedder())
      query: the natural-language query string
      k: the number of vector candidates to fetch and the size of the
         returned ranked list (the fused output is sliced to top-k).

    Returns: a list of at most k dicts, each {recipe_id, name, score, context},
    ordered by fused score DESC.
    """
    # Guard against invalid or empty requests.
    if k <= 0:
        return []

    # Step 1: Retrieve the top-k vector-similar recipe candidates.
    vector_results = vector_candidates(driver, embedder, query, k=k)

    # Step 2: Gather 1-hop graph context for each vector candidate.
    # The assignment allows one query per candidate because the fixture is small
    # and k is limited, so this stays simple and readable.
    contexts = {
        result["recipe_id"]: expand_context(driver, result["recipe_id"])
        for result in vector_results
    }

    # Step 3: Fuse vector similarity with structural context completeness.
    fused_results = fuse(vector_results, contexts)

    # Step 4: Return at most k fused results.
    return fused_results[:k]
