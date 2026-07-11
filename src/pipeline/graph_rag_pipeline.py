"""
src/pipeline/graph_rag_pipeline.py
-----------------------------------
Phase 4: GraphRAG Integration

Combines ChromaDB vector retrieval with Neo4j graph retrieval to
synthesize answers using an LLM.

Usage:
    python -m src.pipeline.graph_rag_pipeline --query "What methods are commonly evaluated on the MulTTiPop dataset?"
"""

import argparse
import os
import textwrap

from neo4j import GraphDatabase
from dotenv import load_dotenv

try:
    from src.pipeline.logger import get_logger
    from src.pipeline.exception import RAGChainError
except ImportError:
    from src.logger import get_logger
    from src.exception import RAGChainError

from src.components.rag_chain import RAGChain, RAGResponse
from src.components.ner_extractor import _SpacyNEREngine

logger = get_logger(__name__)

GRAPH_PROMPT_TEMPLATE = textwrap.dedent("""\
    You are an expert AI research assistant specializing in machine learning and NLP.
    Use ONLY the following retrieved excerpts from research papers AND knowledge graph relationships to answer the question.
    If the answer cannot be found in the excerpts or graph, say "I don't have enough information \
    in the retrieved context to answer this question."

    Be concise, accurate, and cite the paper titles where relevant.

    --- Retrieved Text Excerpts ---
    {context}

    --- Knowledge Graph Relationships ---
    {graph_context}
    --- End of Context ---

    Question: {question}

    Answer:""")


class GraphRAGChain(RAGChain):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Initialize NER Engine to extract entities from user queries
        logger.info("Initializing NER Engine for query parsing...")
        self.ner_engine = _SpacyNEREngine()
        
        # Connect to Neo4j
        load_dotenv()
        self.neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        self.neo4j_pass = os.getenv("NEO4J_PASSWORD", "password")
        
        try:
            self.neo4j_driver = GraphDatabase.driver(
                self.neo4j_uri, auth=(self.neo4j_user, self.neo4j_pass)
            )
            self.neo4j_driver.verify_connectivity()
            logger.info("GraphRAG connected to Neo4j.")
        except Exception as exc:
            raise RAGChainError(f"Failed to connect to Neo4j for GraphRAG: {exc}") from exc

    def _retrieve_graph_context(self, question: str) -> str:
        """Extract entities from the question and query Neo4j for neighbors."""
        entities = self.ner_engine.extract(question, "query")
        if not entities:
            logger.warning("No entities found in query for Graph Search.")
            return "No graph relationships found."
            
        entity_names = [e.name for e in entities]
        logger.info(f"Entities extracted from query: {entity_names}")
        
        graph_facts = []
        with self.neo4j_driver.session() as session:
            for name in entity_names:
                # Query Neo4j for direct relationships
                # We use a case-insensitive match or contains just in case.
                query = """
                MATCH (n:Entity)-[r]-(m:Entity)
                WHERE toLower(n.name) CONTAINS toLower($name)
                RETURN n.name AS source, type(r) AS rel, m.name AS target
                LIMIT 20
                """
                result = session.run(query, name=name)
                for record in result:
                    fact = f"{record['source']} -[{record['rel']}]-> {record['target']}"
                    graph_facts.append(fact)
                    
        # Deduplicate facts
        graph_facts = list(set(graph_facts))
        
        if not graph_facts:
            return "No graph relationships found for query entities."
            
        logger.info(f"Retrieved {len(graph_facts)} graph relationships.")
        return "\n".join(graph_facts)

    def _generate(self, context: str, graph_context: str, question: str) -> str:
        """Fill the template and call the LLM."""
        prompt = GRAPH_PROMPT_TEMPLATE.format(
            context=context,
            graph_context=graph_context,
            question=question
        )

        try:
            if hasattr(self._llm, "invoke"):
                from langchain_core.messages import HumanMessage
                try:
                    response = self._llm.invoke(prompt)
                    if hasattr(response, "content"):
                        return response.content.strip()
                    return str(response).strip()
                except Exception:
                    response = self._llm.invoke([HumanMessage(content=prompt)])
                    if hasattr(response, "content"):
                        return response.content.strip()
                    return str(response).strip()
            else:
                return self._llm(prompt).strip()
        except Exception as exc:
            raise RAGChainError(f"LLM generation failed: {exc}") from exc

    def query(self, question: str) -> RAGResponse:
        logger.info("GraphRAG query: '%s'", question[:80])

        # Step 1: Retrieve text chunks from Chroma
        docs, metadatas, distances = self._retrieve(question)
        
        # Step 2: Retrieve graph chunks from Neo4j
        graph_context = self._retrieve_graph_context(question)
        
        if not docs and "No graph relationships" in graph_context:
            return RAGResponse(
                query=question,
                answer="No relevant documents or graph connections were found.",
                citations=[],
                num_chunks_retrieved=0,
                llm_provider=self._llm_provider,
            )

        # Step 3: Build text context
        context = self._build_context(docs, metadatas)

        # Step 4: Generate answer combining both contexts
        answer = self._generate(context, graph_context, question)
        
        # Step 5: Build citations
        citations = self._build_citations(metadatas, distances)

        # Modify the response to include graph context for debugging/display
        response = RAGResponse(
            query=question,
            answer=answer,
            citations=citations,
            num_chunks_retrieved=len(docs),
            llm_provider=self._llm_provider,
        )
        # Hack to attach graph context so we can print it
        response.graph_context = graph_context 
        return response


def main():
    parser = argparse.ArgumentParser(description="GraphRAG Pipeline")
    parser.add_argument(
        "--query",
        type=str,
        default="What methods are commonly evaluated on the MulTTiPop dataset?",
        help="The query to ask the GraphRAG system.",
    )
    args = parser.parse_args()

    try:
        chain = GraphRAGChain()
        response = chain.query(args.query)
        
        print("\n" + "=" * 70)
        print(f"QUERY: {response.query}")
        print("=" * 70)
        
        print("\n[RETRIEVED GRAPH CONTEXT]")
        print("-" * 70)
        print(getattr(response, "graph_context", "None"))
        
        print("\n[ANSWER]")
        print("-" * 70)
        print(response.answer)
        
        print("\n[SOURCES]")
        print("-" * 70)
        for i, c in enumerate(response.citations, 1):
            print(f"\n[{i}] {c}")
            
        print("\n" + "=" * 70)

    except Exception as exc:
        logger.error(f"GraphRAG failed: {exc}")


if __name__ == "__main__":
    main()
