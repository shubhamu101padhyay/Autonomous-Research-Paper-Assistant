"""
src/components/knowledge_graph.py
-----------------------------------
Phase 3 Step 2 - Neo4j Knowledge Graph Construction.

This module reads extracted nodes and edges from artifacts/kg_exports/graph_data.json
and pushes them into a Neo4j database using the official neo4j Python driver.

Usage:
    python -m src.components.knowledge_graph
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv

try:
    from src.pipeline.logger import get_logger
    from src.pipeline.exception import KnowledgeGraphError
except ImportError:
    from src.logger import get_logger
    from src.exception import KnowledgeGraphError

logger = get_logger(__name__)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_JSON_PATH = PROJECT_ROOT / "artifacts" / "kg_exports" / "graph_data.json"

class Neo4jKGBuilder:
    """Handles connection to Neo4j and ingestion of KG data."""
    def __init__(self):
        # Load environment variables from .env file (if it exists)
        load_dotenv()
        
        self.uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = os.getenv("NEO4J_USER", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "password")
        
        logger.info(f"Connecting to Neo4j at {self.uri} as user '{self.user}'...")
        
        try:
            from neo4j import GraphDatabase
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self.driver.verify_connectivity()
            logger.info("Successfully connected to Neo4j database.")
        except Exception as exc:
            raise KnowledgeGraphError(
                f"Failed to connect to Neo4j at {self.uri}. Ensure the database is running or check credentials in .env file. Details: {exc}"
            ) from exc
            
    def close(self):
        if hasattr(self, 'driver') and self.driver is not None:
            self.driver.close()
            
    def setup_indexes(self):
        """Create an index on Entity(id) to speed up relationship creation."""
        query = "CREATE INDEX entity_id_index IF NOT EXISTS FOR (n:Entity) ON (n.id)"
        try:
            with self.driver.session() as session:
                session.run(query)
                logger.info("Ensured index on Entity(id) exists.")
        except Exception as exc:
            raise KnowledgeGraphError(f"Failed to create index: {exc}") from exc

    def import_data(self, graph_data: dict):
        """Merge nodes and relationships into Neo4j."""
        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])
        
        # Group nodes by type for efficient batch merging
        nodes_by_type = {}
        for n in nodes:
            etype = n["entity_type"]
            if etype not in nodes_by_type:
                nodes_by_type[etype] = []
            
            # Prepare properties safely
            props = {
                "id": n["entity_id"],
                "name": n["name"],
                "source_arxiv_ids": n.get("source_arxiv_ids", []),
            }
            if n.get("metadata"):
                # Neo4j properties cannot be nested dictionaries; convert nested items to JSON strings
                for k, v in n["metadata"].items():
                    if isinstance(v, (dict, list)):
                        props[k] = json.dumps(v)
                    else:
                        props[k] = v
            
            # Neo4j driver does not accept empty lists as a property if mixed types are expected in lists,
            # but for list of strings it's fine. We ensure it's a list of strings if provided.
            nodes_by_type[etype].append(props)
            
        # Group edges by relation for efficient batch merging
        edges_by_rel = {}
        for e in edges:
            rel = e["relation"]
            if rel not in edges_by_rel:
                edges_by_rel[rel] = []
            
            props = {
                "edge_id": e["edge_id"],
                "source_id": e["source_id"],
                "target_id": e["target_id"],
                "confidence": e["confidence"],
                "evidence": e["evidence"],
                "source_arxiv_id": e["source_arxiv_id"],
            }
            edges_by_rel[rel].append(props)
            
        try:
            with self.driver.session() as session:
                # Import nodes
                for label, batch in nodes_by_type.items():
                    logger.info(f"Importing {len(batch)} nodes of type '{label}'...")
                    # We add a generic :Entity label to all nodes to help with global lookups
                    query = f"""
                    UNWIND $batch AS row
                    MERGE (n:{label}:Entity {{id: row.id}})
                    SET n += row
                    """
                    session.run(query, batch=batch)
                    
                # Import edges
                for rel, batch in edges_by_rel.items():
                    logger.info(f"Importing {len(batch)} edges of relation '{rel}'...")
                    query = f"""
                    UNWIND $batch AS row
                    MATCH (s:Entity {{id: row.source_id}})
                    MATCH (t:Entity {{id: row.target_id}})
                    MERGE (s)-[r:{rel} {{edge_id: row.edge_id}}]->(t)
                    SET r.confidence = row.confidence,
                        r.evidence = row.evidence,
                        r.source_arxiv_id = row.source_arxiv_id
                    """
                    session.run(query, batch=batch)
                    
            logger.info(f"Successfully imported {len(nodes)} nodes and {len(edges)} edges into Neo4j.")
        except Exception as exc:
            raise KnowledgeGraphError(f"Failed to import data into Neo4j: {exc}") from exc

def main():
    logger.info("=" * 60)
    logger.info("Neo4j Knowledge Graph Construction — START")
    logger.info("=" * 60)
    
    if not GRAPH_JSON_PATH.exists():
        logger.error(f"Graph data not found at {GRAPH_JSON_PATH}. Run relation_extractor.py first.")
        return
        
    try:
        with open(GRAPH_JSON_PATH, "r", encoding="utf-8") as f:
            graph_data = json.load(f)
            
        logger.info(f"Loaded graph data from {GRAPH_JSON_PATH}")
            
        builder = Neo4jKGBuilder()
        builder.setup_indexes()
        builder.import_data(graph_data)
        builder.close()
        
    except Exception as exc:
        logger.error(f"Failed to build Knowledge Graph: {exc}")
        
    logger.info("=" * 60)
    logger.info("Neo4j Knowledge Graph Construction — DONE")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
