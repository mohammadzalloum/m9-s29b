# Learner Notes — Stretch Thu (GraphRAG hybrid retrieval)

## Design decisions

### Vector candidates

I used Neo4j's native vector index through `db.index.vector.queryNodes` with the required index name `recipe_descriptions`. I kept the query embedding path aligned with the fixture embedding path by using the course-provided `embed_text(embedder, query)` helper. This matters because the fixture stores 384-dimensional recipe embeddings produced by `sentence-transformers/all-MiniLM-L6-v2`, so the query vector must come from the same model and vector space.

I did not tune the vector index parameters for the required implementation. I used the requested `k` as the number of vector candidates and returned results ordered by Neo4j's cosine similarity score. This kept the required implementation simple, deterministic, and aligned with the assignment instructions.

As an additional experiment outside the required implementation, I tested an over-fetching approach where the retriever fetched a wider candidate pool before reranking. This helped because if a gold recipe is not present in the initial vector top-10, a graph reranker cannot recover it. Over-fetching gives the reranker more plausible candidates to rescue before slicing back to the final top-10.

### Traversal

I fetched graph context lazily, one candidate at a time. For each vector candidate, I used a one-hop Cypher traversal to collect the directly linked cuisine, author, and ingredients.

This choice is reasonable for this assignment because the fixture is small: 50 recipes and top-k retrieval of at most 10 candidates. One query per candidate is simple, readable, and easy to debug. In a production version, I would batch this traversal with a query such as `WHERE r.id IN $ids` to reduce database round trips.

The traversal uses `OPTIONAL MATCH` so context-bare recipes still return a safe context shape instead of disappearing from the result set. This matters because the fixture intentionally includes recipes with missing cuisine, author, or ingredient relationships.

### Fusion

I implemented the required fusion rule exactly. The final score starts with the vector similarity score and adds `0.1` for each non-empty structural field: cuisine, author, and ingredients. This means a graph-rich recipe can receive up to `+0.3` structural boost.

This rule is useful because it demotes context-bare recipes whose vector scores are close to graph-rich recipes. For example, in the tofu query, `recipe:024` appeared as a vector-similar result, but it had no cuisine, author, or ingredients, so it received no structural boost. Context-rich Sichuan/Chinese recipes stayed above it after fusion.

The main limitation is that this required fusion rule rewards structural completeness, not structural relevance. A recipe can have cuisine, author, and ingredients but still be from the wrong cuisine or dish family. This appeared in the weaker queries where semantically similar recipes from other cuisines entered the top-10.

One alternative fusion rule would combine:

* vector similarity,
* cuisine hierarchy match,
* normalized ingredient overlap,
* and dish-family matching.

For example, a query containing "Sichuan" could boost recipes whose cuisine is Sichuan and give a smaller boost to Chinese recipes through the cuisine hierarchy. A query containing "tortillas", "lime", or "pasta" could boost recipes whose ingredients or dish family match those terms. This would help especially on the Mexican tortilla query and the baked pasta query.

## Eval observations

The required hybrid retriever passed the automated recall threshold. My manual evaluation over the 8 eval queries produced official macro recall@10 of `0.812`.

The strongest cases were:

* Query 1: "stir-fried spicy chicken with peppercorn and peanuts" reached recall@10 = `1.000`.
* Query 2: "silky tofu in fiery sichuan numbing sauce" reached recall@10 = `1.000`.
* Query 3: "fresh tomato mozzarella and basil from southern italy" reached recall@10 = `1.000`.
* Query 4: "vinegared rice rolled with seaweed and fresh fish" reached recall@10 = `1.000`.
* Query 6: "noodle soup with rich pork broth and toppings" reached recall@10 = `1.000`.

These queries worked well because they contain strong semantic anchors such as Sichuan peppercorn, tofu, tomato, mozzarella, basil, rice, seaweed, fish, noodle, soup, and broth. MiniLM-L6-v2 was able to use these anchors to retrieve good semantic candidates, and the graph fusion then rewarded context-rich recipes.

The weaker official cases were:

* Query 5: "warm tortillas with marinated grilled meat and lime" reached recall@10 = `0.667`.
* Query 7: "creamy oven-baked layered pasta with meat sauce" reached recall@10 = `0.333`.
* Query 8: "fluffy stack of pancakes with maple syrup for breakfast" reached recall@10 = `0.500`.

The main failure mode was semantic overlap without enough graph-specific discrimination. For the tortilla query, the retriever found Mexican chicken/beef/lime recipes, but also included semantically related chicken or chili dishes from other cuisines. For the baked pasta query, it correctly ranked Lasagna Bolognese first, but also surfaced topically distant dishes such as ramen, beef noodles, and Mexican rice because they shared broad concepts like sauce, meat, noodles, or rice. For the breakfast query, Buttermilk Pancakes ranked first, but the second gold recipe did not appear in the official top-10.

This suggests that MiniLM-L6-v2 is useful for candidate generation, but it does not fully encode recipe-domain structure by itself. The graph side helps, but the required fusion rule only checks whether context exists, not whether the context matches the query intent.

## Experimental improvement

As an experiment beyond the required implementation, I tested an over-fetch plus context-aware reranking approach. This experiment fetched a larger candidate pool and then reranked using additional signals:

* cuisine intent inferred from the query,
* ingredient overlap,
* and dish-family hints such as pasta, taco, sushi, soup, breakfast, or Sichuan-spicy dishes.

This experimental reranker improved the weak cases:

* Query 5 improved from recall@10 = `0.667` to `1.000`.
* Query 7 improved from recall@10 = `0.333` to `1.000`.
* Query 8 improved from recall@10 = `0.500` to `1.000`.

The experimental macro recall@10 reached `1.000`.

I did not replace the required implementation with this experimental reranker because the assignment specifies an exact fusion rule for the deliverable. However, the experiment shows that the main path for production improvement is not a different embedding model first; it is better graph-aware reranking after vector candidate generation.

## Production framing

GraphRAG hybrid retrieval is valuable because vector search and graph traversal solve different parts of the problem. Vector search finds semantically plausible recipes from natural-language descriptions. Graph traversal attaches structured evidence such as cuisine, author, and ingredients. Fusion combines these signals into one ranking.

A vector-only pipeline could return a recipe that sounds similar to the query but has no useful graph context. The Neo4j-side fusion can demote that kind of result. In the tofu query, context-rich Sichuan and Chinese recipes ranked above a context-bare soup result. In the experimental reranker, graph-aware cuisine and ingredient signals also helped recover Mexican, Italian, and breakfast gold recipes that the official simple fusion did not fully recover.

For production, I would keep the same broad GraphRAG architecture but improve it in three ways:

1. Fetch more vector candidates than the final returned count.
2. Batch graph context expansion for lower database latency.
3. Replace structural-completeness-only fusion with query-aware fusion that checks cuisine hierarchy, ingredient overlap, and dish-family relevance.
