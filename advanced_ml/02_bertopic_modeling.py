"""
Proof of Concept: BERTopic Modeling for Research Papers.

This script demonstrates how to use the BERTopic library to extract latent topics
from a collection of research paper abstracts. This allows for advanced topic 
discovery and clustering of academic literature.
"""

# Note: Requires 'bertopic' to be installed (e.g., pip install bertopic)
try:
    from bertopic import BERTopic
    from sklearn.datasets import fetch_20newsgroups
except ImportError:
    print("Warning: BERTopic or scikit-learn is not installed. Run 'pip install bertopic scikit-learn'")

def main():
    """Run a simple BERTopic extraction POC."""
    print("Initializing BERTopic modeling POC...")

    # For demonstration, we use a subset of the 20 newsgroups dataset 
    # to simulate a collection of research abstracts.
    # In production, this would be replaced with abstracts from arXiv or our database.
    try:
        docs = fetch_20newsgroups(subset='all',  remove=('headers', 'footers', 'quotes'))['data'][:500]
        print(f"Loaded {len(docs)} documents for topic modeling.")
    except Exception as e:
        print(f"Error loading sample data: {e}")
        return

    # Initialize BERTopic model
    # By default, it uses sentence-transformers for embeddings
    topic_model = BERTopic(language="english", calculate_probabilities=True, verbose=True)

    print("Fitting the BERTopic model. This may take a moment...")
    try:
        # Fit the model and extract topics and probabilities
        topics, probabilities = topic_model.fit_transform(docs)

        # Get the most frequent topics
        topic_info = topic_model.get_topic_info()
        print("\nExtracted Topic Information:")
        print(topic_info.head(5))

        # Display words for the top topic (Topic 0)
        print("\nKeywords for Topic 0:")
        print(topic_model.get_topic(0))
        
        print("\nBERTopic POC completed successfully.")
        
    except Exception as e:
        print(f"Error fitting BERTopic model: {e}")

if __name__ == "__main__":
    main()
