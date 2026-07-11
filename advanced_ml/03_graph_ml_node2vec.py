"""
Proof of Concept: Graph ML (Node2Vec) on Knowledge Graph Data.

This script demonstrates how to generate graph embeddings using Node2Vec
on a graph structure representing our extracted entities and relationships.
This can enable advanced features like link prediction and node classification.
"""

# Note: Requires 'networkx' and 'node2vec' (pip install networkx node2vec)
try:
    import networkx as nx
    from node2vec import Node2Vec
except ImportError:
    print("Warning: networkx or node2vec is not installed. Run 'pip install networkx node2vec'")

def main():
    """Run a simple Node2Vec embedding generation POC."""
    print("Initializing Graph ML (Node2Vec) POC...")

    # Create a mock graph representing a simplified research paper Knowledge Graph
    # In production, this data would be queried from Neo4j
    G = nx.Graph()
    
    # Add nodes (e.g., Papers, Authors, Concepts)
    G.add_node("Paper_A", type="Paper")
    G.add_node("Paper_B", type="Paper")
    G.add_node("Author_X", type="Author")
    G.add_node("Author_Y", type="Author")
    G.add_node("Concept_ML", type="Concept")
    G.add_node("Concept_Graph", type="Concept")

    # Add edges (e.g., AuthoredBy, Mentions, Cites)
    G.add_edge("Paper_A", "Author_X", relation="AUTHORED_BY")
    G.add_edge("Paper_B", "Author_Y", relation="AUTHORED_BY")
    G.add_edge("Paper_B", "Author_X", relation="AUTHORED_BY") # Co-authorship
    G.add_edge("Paper_A", "Concept_ML", relation="MENTIONS")
    G.add_edge("Paper_B", "Concept_ML", relation="MENTIONS")
    G.add_edge("Paper_B", "Concept_Graph", relation="MENTIONS")
    G.add_edge("Paper_B", "Paper_A", relation="CITES")

    print(f"Created mock graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    try:
        # Initialize Node2Vec model
        # Precompute probabilities and generate walks
        print("Generating random walks...")
        node2vec = Node2Vec(G, dimensions=64, walk_length=30, num_walks=200, workers=1)

        # Embed nodes
        print("Training Word2Vec model to learn embeddings...")
        model = node2vec.fit(window=10, min_count=1, batch_words=4)

        # Look for most similar nodes
        target_node = "Concept_ML"
        print(f"\nNodes most similar to '{target_node}' in the embedding space:")
        for node, similarity in model.wv.most_similar(target_node):
            print(f" - {node}: {similarity:.4f}")
            
        print("\nGraph ML Node2Vec POC completed successfully.")

    except Exception as e:
        print(f"Error running Node2Vec: {e}")

if __name__ == "__main__":
    main()
