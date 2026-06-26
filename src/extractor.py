import time
import torch
from neo4j import GraphDatabase
from torch_geometric.data import HeteroData


class DBExtractor:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def extract_chemical_disease(self):
        start = time.time()

        with self.driver.session(database="pharmebinet") as session:
            print("Fetching Chemical nodes...")
            chem_result = session.run("MATCH (c:Chemical) RETURN DISTINCT c.identifier AS id")
            chem_mapping = {r["id"]: i for i, r in enumerate(chem_result)}

            print("Fetching Disease nodes...")
            dis_result = session.run("MATCH (d:Disease) RETURN DISTINCT d.identifier AS id")
            dis_mapping = {r["id"]: i for i, r in enumerate(dis_result)}

            print("Fetching relationships...")
            rel_result = session.run("""
                MATCH (c:Chemical)-[r]->(d:Disease)
                RETURN c.identifier AS src, d.identifier AS dst
            """)

            src_idx, dst_idx = [], []
            for r in rel_result:
                if r["src"] in chem_mapping and r["dst"] in dis_mapping:
                    src_idx.append(chem_mapping[r["src"]])
                    dst_idx.append(dis_mapping[r["dst"]])

        elapsed = time.time() - start

        data = HeteroData()
        data['Chemical'].num_nodes = len(chem_mapping)
        data['Disease'].num_nodes = len(dis_mapping)
        data['Chemical', 'relates_to', 'Disease'].edge_index = torch.tensor(
            [src_idx, dst_idx], dtype=torch.long
        )

        print(f"Extraction completed in {elapsed:.2f}s")
        print(f"  Chemical: {len(chem_mapping)} | Disease: {len(dis_mapping)} | Edges: {len(src_idx)}")

        return data, elapsed


if __name__ == "__main__":
    import os
    URI = "neo4j://10.0.0.5:7687"
    USER = os.getenv("NEO4J_USER", "neo4j")
    PASSWORD = os.getenv("DB_PASSWORD")

    extractor = DBExtractor(URI, USER, PASSWORD)
    try:
        data, t = extractor.extract_chemical_disease()
        print(data)
    except Exception as e:
        print(f"Error: {e}")
    finally:
        extractor.close()