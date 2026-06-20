"""Vector candidate retrieval over the Neo4j 5.x native vector index.

The vector index `recipe_descriptions` was created and populated by
`load_fixture.py`. Your job here is to query it for the top-k recipes
whose description embedding is most similar to the embedded query.
"""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

from .embed import embed_text


def vector_candidates(
    driver,
    embedder: SentenceTransformer,
    query: str,
    k: int = 10,
) -> list[dict]:
    """Return the top-k vector-similar recipes for a natural-language query.

    Returns a list of dicts, each with keys:
      - "recipe_id" (str): the :Recipe.id property
      - "name" (str): the :Recipe.name property
      - "score" (float): similarity score in [0.0, 1.0] (cosine, normalized
        by Neo4j); higher = more similar
    Length of the returned list is at most k. Results are ordered by score DESC.
    """
    # Step 1: Convert the natural-language query into a 384-dim embedding.
    # embed_text returns a plain Python list[float], which Neo4j expects.
    query_vector = embed_text(embedder, query)

    # Step 2: Query Neo4j's native vector index.
    cypher = """
    CALL db.index.vector.queryNodes('recipe_descriptions', $k, $vector)
    YIELD node, score
    RETURN node.id AS recipe_id,
           node.name AS name,
           score
    ORDER BY score DESC
    """

    # Step 3: Run the query and convert Neo4j records into normal Python dicts.
    with driver.session() as session:
        rows = session.run(cypher, k=k, vector=query_vector)

        return [
            {
                "recipe_id": row["recipe_id"],
                "name": row["name"],
                "score": float(row["score"]),
            }
            for row in rows
        ]
