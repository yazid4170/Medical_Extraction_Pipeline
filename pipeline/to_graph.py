"""Utilities for exporting normalized documents into Neo4j-compatible artifacts."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)


@dataclass
class GraphNode:
    """Represents a Neo4j node ready for CSV export."""

    node_id: str
    labels: List[str]
    properties: Dict[str, str]


@dataclass
class GraphEdge:
    """Represents a Neo4j relationship between two nodes."""

    start_id: str
    rel_type: str
    end_id: str
    properties: Dict[str, str] = field(default_factory=dict)


class GraphExporter:
    """Transforms normalized documents into graph nodes and relationships."""

    def __init__(self, output_dir: Path) -> None:
        # Prepare the target directory to keep generated CSV and Cypher files together.
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def build_graph(self, doc_id: str, normalized_doc: Dict[str, Any]) -> Tuple[List[GraphNode], List[GraphEdge]]:
        """Convert a normalized document into graph components."""

        nodes: List[GraphNode] = []
        edges: List[GraphEdge] = []
        patient_id = f"patient_{doc_id}"
        encounter_id = f"encounter_{doc_id}"
        nodes.append(GraphNode(node_id=patient_id, labels=["Patient"], properties={"doc_id": doc_id}))
        nodes.append(GraphNode(node_id=encounter_id, labels=["Encounter"], properties={"doc_id": doc_id}))
        edges.append(GraphEdge(start_id=patient_id, rel_type="HAS_ENCOUNTER", end_id=encounter_id))

        for lab_index, lab in enumerate(normalized_doc.get("lab_tests", [])):
            node_id = f"labtest_{doc_id}_{lab_index}"
            nodes.append(
                GraphNode(
                    node_id=node_id,
                    labels=["LabTest"],
                    properties={
                        "name": (lab.get("canonical_name") or ""),
                        "code": (lab.get("code") or ""),
                    },
                )
            )
            edges.append(GraphEdge(start_id=encounter_id, rel_type="HAS_TEST", end_id=node_id))

        for diag_index, diag in enumerate(normalized_doc.get("diagnoses", [])):
            node_id = f"diagnosis_{doc_id}_{diag_index}"
            nodes.append(
                GraphNode(
                    node_id=node_id,
                    labels=["Diagnosis"],
                    properties={
                        "name": (diag.get("canonical_name") or ""),
                        "code": (diag.get("code") or ""),
                    },
                )
            )
            edges.append(GraphEdge(start_id=encounter_id, rel_type="HAS_DIAGNOSIS", end_id=node_id))

        for med_index, med in enumerate(normalized_doc.get("medications", [])):
            node_id = f"medication_{doc_id}_{med_index}"
            nodes.append(
                GraphNode(
                    node_id=node_id,
                    labels=["Medication"],
                    properties={
                        "name": (med.get("generic_name") or ""),
                        "code": (med.get("rxnorm_code") or ""),
                    },
                )
            )
            edges.append(GraphEdge(start_id=encounter_id, rel_type="PRESCRIBED", end_id=node_id))

        metadata = normalized_doc.get("metadata") if isinstance(normalized_doc.get("metadata"), dict) else {}
        doctor_field = metadata.get("doctor_name") if isinstance(metadata.get("doctor_name"), dict) else metadata.get("doctor_name")
        doctor_name = doctor_field.get("value") if isinstance(doctor_field, dict) else doctor_field
        if doctor_name:
            node_id = f"provider_{doc_id}"
            nodes.append(GraphNode(node_id=node_id, labels=["Provider"], properties={"name": doctor_name}))
            edges.append(GraphEdge(start_id=node_id, rel_type="RECORDED", end_id=encounter_id))

        lab_field = metadata.get("lab_name") if isinstance(metadata.get("lab_name"), dict) else metadata.get("lab_name")
        lab_name = lab_field.get("value") if isinstance(lab_field, dict) else lab_field
        if lab_name:
            node_id = f"lab_{doc_id}"
            nodes.append(GraphNode(node_id=node_id, labels=["Lab"], properties={"name": lab_name}))
            edges.append(GraphEdge(start_id=encounter_id, rel_type="PERFORMED_AT", end_id=node_id))

        return nodes, edges

    def export(self, documents: Dict[str, Dict[str, Any]]) -> None:
        """Write CSV files for all documents and produce a Cypher import script."""

        node_file = self.output_dir / "nodes.csv"
        edge_file = self.output_dir / "edges.csv"
        with node_file.open("w", newline="", encoding="utf-8") as node_fp, edge_file.open(
            "w", newline="", encoding="utf-8"
        ) as edge_fp:
            node_writer = csv.writer(node_fp)
            edge_writer = csv.writer(edge_fp)
            node_writer.writerow(["node_id", "labels", "properties"])
            edge_writer.writerow(["start_id", "rel_type", "end_id", "properties"])
            for doc_id, doc in documents.items():
                nodes, edges = self.build_graph(doc_id, doc)
                for node in nodes:
                    node_writer.writerow([node.node_id, ":".join(node.labels), json_dumps(node.properties)])
                for edge in edges:
                    edge_writer.writerow([edge.start_id, edge.rel_type, edge.end_id, json_dumps(edge.properties)])
        self._write_cypher_script()

    def _write_cypher_script(self) -> None:
        """Generate a helper Cypher script with import commands and example queries."""

        cypher_path = self.output_dir / "neo4j_import.cypher"
        with cypher_path.open("w", encoding="utf-8") as fp:
            fp.write("// Cypher import script generated by GraphExporter\n")
            fp.write(
                "USING PERIODIC COMMIT 500\n"
                "LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row\n"
                "MERGE (n:Entity {id: row.node_id})\n"
                "SET n += apoc.convert.fromJsonMap(row.properties), n.labelString = row.labels;\n\n"
            )
            fp.write(
                "USING PERIODIC COMMIT 500\n"
                "LOAD CSV WITH HEADERS FROM 'file:///edges.csv' AS row\n"
                "MATCH (start:Entity {id: row.start_id}), (end:Entity {id: row.end_id})\n"
                "CALL apoc.create.relationship(start, row.rel_type, apoc.convert.fromJsonMap(row.properties), end)\n"
                "YIELD rel RETURN count(rel);\n\n"
            )
            fp.write("// Sample fertility queries\n")
            fp.write(
                "MATCH (p:Entity)-[:HAS_ENCOUNTER]->(e:Entity)-[:HAS_TEST]->(lt:Entity)\n"
                "WHERE lt.name = 'AMH' AND lt.canonical_value < 1.0\n"
                "MATCH (e)-[:HAS_DIAGNOSIS]->(d:Entity {name: 'Polycystic Ovary Syndrome'})\n"
                "RETURN p.id AS patient, lt.canonical_value AS amh;\n\n"
            )
            fp.write(
                "MATCH (e:Entity)-[:HAS_TEST]->(f:Entity {name: 'FSH'}), (e)-[:HAS_TEST]->(a:Entity {name: 'AFC'})\n"
                "WHERE f.canonical_value > 10 AND a.canonical_value < 5\n"
                "RETURN e.id AS encounter, f.canonical_value AS fsh, a.canonical_value AS afc;\n"
            )


def json_dumps(payload: Dict[str, str]) -> str:
    """Convert dictionaries to JSON strings compatible with Neo4j import."""

    import json

    return json.dumps(payload or {})
