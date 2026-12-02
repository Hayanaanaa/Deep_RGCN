"""
DEEP KG-ML EXPERIMENT

Expected folder structure:
    renovation MLP experiment/
        deep_rgcn.py
        synthetic_renovation_projects.csv
        v4_inference_output/
            renovation_planning_V5_populated.ttl
"""

import os
import re
import json
import copy
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from rdflib import Graph, URIRef, Literal
from rdflib.namespace import RDF

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    f1_score,
    precision_score,
    recall_score
)

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "synthetic_renovation_projects.csv")
KG_PATH = os.path.join(BASE_DIR, "v4_inference_output", "renovation_planning_V5_populated.ttl")
OUTPUT_DIR = os.path.join(BASE_DIR, "deep_rgcn_mlp_results_new_2")
DOMAIN_NAMESPACE = "http://example.org/renovation#"
PROJECT_NAMESPACE = "http://example.org/renovation/project/"

# Reproducibility
SEED = 42
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

# Training
MAX_EPOCHS = 200
PATIENCE = 25
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
CLASSIFICATION_THRESHOLD = 0.5
DROPOUT = 0.20

# Architecture
RGCN_HIDDEN_DIM = 64
RGCN_OUTPUT_DIM = 64
NUMERICAL_HIDDEN_DIM = 64
FUSION_HIDDEN_DIM = 64
NUMBER_OF_DEEP_FUSION_BLOCKS = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Features and targets
NUMERICAL_FEATURES = [
    "building_surface_m2",
    "number_of_buildings",
    "planned_duration_days",
    "number_of_tasks",
    "total_estimated_task_duration_days",
    "mean_task_surface_m2",
    "task_type_diversity"
]
CLASSIFICATION_TARGETS = [
    "target_facility_1_activated",
    "target_facility_2_activated",
    "target_facility_3_activated",
    "target_facility_4_activated",
    "target_subcontractor_required"
]
REGRESSION_TARGETS = [
    "target_subcontractor_count",
    "target_worker_count",
    "target_actual_labour_hours"
]
TARGETS = CLASSIFICATION_TARGETS + REGRESSION_TARGETS

# RDF numerical properties used as node features.
NUMERIC_GRAPH_PREDICATES = [
    "availableCapacity",
    "distanceToProjectKm",
    "availableQuantity",
    "requiredQuantity",
    "taskSurface",
    "estimatedDurationDays"
]

# RDF categorical properties used as node features.
CATEGORICAL_GRAPH_PREDICATES = ["capacityUnit", "quantityUnit", "taskType", "requiredQuantityUnit"]

# Leakage filters
FORBIDDEN_PREDICATE_TOKENS = [
    "actual",
    "execution",
    "outcome",
    "prediction",
    "target",
    "observedresult",
    "hasworker",
    "hassubcontractor",
    "employedby",
    "assignedworker",
    "assignedsubcontractor",
    "actualworker",
    "actualsubcontractor"
]
FORBIDDEN_NODE_TOKENS = [
    "actualexecution",
    "executionresult",
    "workerassignment",
    "subcontractorassignment",
    "prediction"
]

# Reproducibility


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_local_name(uri):
    value = str(uri)
    if "#" in value:
        return value.rsplit("#", 1)[-1]
    return value.rstrip("/").rsplit("/", 1)[-1]


def normalize_project_id(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    match = re.search(r"Project\d+", value, flags=re.IGNORECASE)
    if match:
        return match.group(0)
    digits = re.search(r"\d+", value)
    if digits:
        return "Project" + str(int(digits.group(0))).zfill(4)
    return value


def safe_float(value):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
        return None
    except (TypeError, ValueError):
        return None


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

# Initialization
set_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print("=" * 80)
print("DEEP R-GCN + MLP EXPERIMENT")
print("=" * 80)
print("Device:", DEVICE)
print("CSV:", CSV_PATH)
print("KG:", KG_PATH)
print("Ontology namespace:", DOMAIN_NAMESPACE)
print("Project namespace:", PROJECT_NAMESPACE)

# Load CSV
if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(f"CSV not found: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print("\nOriginal CSV shape:", df.shape)
id_candidates = ["project_id", "project", "ProjectID", "projectId", "id", "ID"]
ID_COLUMN = next((column for column in id_candidates if column in df.columns), None)
if ID_COLUMN is None:
    raise ValueError(
        "Could not identify project ID column. "
        f"Available columns: {list(df.columns)}"
    )
required_columns = NUMERICAL_FEATURES + TARGETS
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(f"Missing CSV columns: {missing_columns}")
df["_project_key"] = df[ID_COLUMN].apply(normalize_project_id)
for column in NUMERICAL_FEATURES + TARGETS:
    df[column] = pd.to_numeric(df[column], errors="coerce")
df = df.dropna(subset=["_project_key"] + TARGETS).copy()
df = df.drop_duplicates(subset="_project_key", keep="first").reset_index(drop=True)
for target in CLASSIFICATION_TARGETS:
    values = np.sort(df[target].unique())
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"{target} must contain only 0 and 1. " f"Found: {values}")
    if len(values) < 2:
        raise ValueError(f"{target} contains only one class.")
print("Usable CSV projects:", len(df))

# Load RDF graph
if not os.path.isfile(KG_PATH):
    raise FileNotFoundError(f"RDF graph not found: {KG_PATH}")
print("\nLoading RDF graph...")
rdf_graph = Graph()
rdf_graph.parse(KG_PATH, format="turtle")
print("RDF triples:", len(rdf_graph))

# Identify project individuals
project_uri_map = {}
for subject in set(rdf_graph.subjects()):
    if not isinstance(subject, URIRef):
        continue
    uri_text = str(subject)
    if uri_text.startswith(PROJECT_NAMESPACE):
        local_name = get_local_name(subject)
        if re.fullmatch(r"Project\d+", local_name, flags=re.IGNORECASE):
            project_uri_map[local_name] = subject

# Fallback if the project namespace differs.
if not project_uri_map:
    for subject in rdf_graph.subjects(RDF.type, None):
        if not isinstance(subject, URIRef):
            continue
        local_name = get_local_name(subject)
        if re.fullmatch(r"Project\d+", local_name, flags=re.IGNORECASE):
            project_uri_map[local_name] = subject
if not project_uri_map:
    raise ValueError(
        "No ProjectNNNN individuals found in the RDF graph. "
        "Check PROJECT_NAMESPACE and the TTL file."
    )
print("Detected project individuals:", len(project_uri_map))
print("Example project URI:", next(iter(project_uri_map.values())))

# RDF types
types_by_node = defaultdict(set)
for subject, _, obj in rdf_graph.triples((None, RDF.type, None)):
    if isinstance(subject, URIRef) and isinstance(obj, URIRef):
        types_by_node[subject].add(get_local_name(obj))

# Leakage filter functions


def predicate_is_forbidden(predicate):
    name = get_local_name(predicate).lower()
    return any(token.lower() in name for token in FORBIDDEN_PREDICATE_TOKENS)


def node_is_forbidden(node):
    if not isinstance(node, URIRef):
        return True
    name = get_local_name(node).lower()
    if any(token.lower() in name for token in FORBIDDEN_NODE_TOKENS):
        return True
    node_types = {value.lower() for value in types_by_node.get(node, set())}
    forbidden_types = {
        "actualexecution",
        "executionresult",
        "prediction",
        "workerassignment",
        "subcontractorassignment"
    }
    return bool(node_types.intersection(forbidden_types))

# Build allowed graph nodes
print("\nFiltering RDF graph nodes...")
allowed_nodes = set()
for subject, predicate, obj in rdf_graph:
    if isinstance(subject, URIRef):
        subject_text = str(subject)
        if (
            subject_text.startswith(DOMAIN_NAMESPACE)
            or subject_text.startswith(PROJECT_NAMESPACE)
        ):
            if not node_is_forbidden(subject):
                allowed_nodes.add(subject)
    if isinstance(obj, URIRef):
        object_text = str(obj)
        if object_text.startswith(DOMAIN_NAMESPACE) or object_text.startswith(PROJECT_NAMESPACE):
            if not node_is_forbidden(obj):
                allowed_nodes.add(obj)

# Explicitly retain project individuals.
for project_uri in project_uri_map.values():
    if not node_is_forbidden(project_uri):
        allowed_nodes.add(project_uri)
print("Allowed graph nodes:", len(allowed_nodes))

# Extract relational edges
print("\nExtracting graph relationships...")
raw_edges = []
rejected = {
    "non_uri_endpoint": 0,
    "endpoint_not_allowed": 0,
    "wrong_predicate_namespace": 0,
    "rdf_type": 0,
    "forbidden_predicate": 0
}
for subject, predicate, obj in rdf_graph:
    if not isinstance(subject, URIRef) or not isinstance(obj, URIRef):
        rejected["non_uri_endpoint"] += 1
        continue
    if subject not in allowed_nodes or obj not in allowed_nodes:
        rejected["endpoint_not_allowed"] += 1
        continue
    # Predicates use DOMAIN_NAMESPACE.
    # They do NOT use PROJECT_NAMESPACE.
    if not str(predicate).startswith(DOMAIN_NAMESPACE):
        rejected["wrong_predicate_namespace"] += 1
        continue
    if predicate == RDF.type:
        rejected["rdf_type"] += 1
        continue
    if predicate_is_forbidden(predicate):
        rejected["forbidden_predicate"] += 1
        continue
    relation_name = get_local_name(predicate)
    raw_edges.append((subject, relation_name, obj))
print("Edge filtering diagnostics:", rejected)
print("Allowed forward edges:", len(raw_edges))
if not raw_edges:
    predicate_examples = sorted({
        str(predicate)
        for _, predicate, _ in rdf_graph
        if isinstance(predicate, URIRef)
        and predicate != RDF.type
    })[:25]
    raise ValueError(
        "No allowed relational edges remain.\n"
        f"DOMAIN_NAMESPACE: {DOMAIN_NAMESPACE}\n"
        f"PROJECT_NAMESPACE: {PROJECT_NAMESPACE}\n"
        f"Predicates found in TTL: {predicate_examples}\n"
        f"Filtering diagnostics: {rejected}"
    )

# Create relation types
relation_names = set()
for subject, relation, obj in raw_edges:
    relation_names.add(relation)
    relation_names.add(relation + "__inverse")
relation_to_id = {relation: index for index, relation in enumerate(sorted(relation_names))}
num_relations = len(relation_to_id)
print("Number of relation types including inverses:", num_relations)

# Index graph nodes
nodes = sorted(allowed_nodes, key=str)
node_to_index = {node: index for index, node in enumerate(nodes)}
num_nodes = len(nodes)
edge_lists = [[[], []] for _ in range(num_relations)]
for subject, relation, obj in raw_edges:
    source_index = node_to_index[subject]
    destination_index = node_to_index[obj]
    forward_id = relation_to_id[relation]
    inverse_id = relation_to_id[relation + "__inverse"]
    edge_lists[forward_id][0].append(source_index)
    edge_lists[forward_id][1].append(destination_index)
    edge_lists[inverse_id][0].append(destination_index)
    edge_lists[inverse_id][1].append(source_index)
edge_groups = []
for sources, destinations in edge_lists:
    edge_groups.append(
        (
            torch.tensor(
                sources,
                dtype=torch.long,
                device=DEVICE
            ),
            torch.tensor(
                destinations,
                dtype=torch.long,
                device=DEVICE
            )
        )
    )
print("Indexed graph nodes:", num_nodes)

# Create initial graph node features
type_vocabulary = sorted({
    node_type
    for node in nodes
    for node_type in types_by_node.get(node, set())
})
type_to_index = {value: index for index, value in enumerate(type_vocabulary)}
categorical_values = set()
for subject, predicate, obj in rdf_graph:
    if isinstance(subject, URIRef) and subject in node_to_index and isinstance(obj, Literal):
        predicate_name = get_local_name(predicate)
        if predicate_name in CATEGORICAL_GRAPH_PREDICATES:
            categorical_values.add(predicate_name + "=" + str(obj))
categorical_vocabulary = sorted(categorical_values)
categorical_to_index = {value: index for index, value in enumerate(categorical_vocabulary)}
type_dim = len(type_vocabulary)
numeric_dim = len(NUMERIC_GRAPH_PREDICATES)
categorical_dim = len(categorical_vocabulary)
graph_input_dim = type_dim + numeric_dim + categorical_dim
if graph_input_dim == 0:
    raise ValueError("Graph feature dimension is zero.")
X_graph_array = np.zeros((num_nodes, graph_input_dim), dtype=np.float32)

# RDF type one-hot features.
for node, node_id in node_to_index.items():
    for node_type in types_by_node.get(node, set()):
        if node_type in type_to_index:
            X_graph_array[node_id, type_to_index[node_type]] = 1.0
numeric_to_index = {name: index for index, name in enumerate(NUMERIC_GRAPH_PREDICATES)}

# Numeric and categorical RDF literal features.
for subject, predicate, obj in rdf_graph:
    if (
        not isinstance(subject, URIRef)
        or subject not in node_to_index
        or not isinstance(obj, Literal)
    ):
        continue
    predicate_name = get_local_name(predicate)
    row = node_to_index[subject]
    if predicate_name in numeric_to_index:
        value = safe_float(obj)
        if value is not None:
            column = type_dim + numeric_to_index[predicate_name]
            X_graph_array[row, column] = value
    elif predicate_name in CATEGORICAL_GRAPH_PREDICATES:
        category = predicate_name + "=" + str(obj)
        if category in categorical_to_index:
            column = type_dim + numeric_dim + categorical_to_index[category]
            X_graph_array[row, column] = 1.0

# Transductive setting: graph attributes are scaled across all nodes.
# Validation and test nodes are visible to the graph encoder.
graph_numeric_scaler = StandardScaler()
if numeric_dim > 0:
    start = type_dim
    end = type_dim + numeric_dim
    X_graph_array[:, start:end] = graph_numeric_scaler.fit_transform(X_graph_array[:, start:end])
X_graph = torch.tensor(X_graph_array, dtype=torch.float32, device=DEVICE)
print("Graph feature dimension:", graph_input_dim)

# Map CSV projects to KG nodes
project_to_graph_index = {}
for project_name, project_uri in project_uri_map.items():
    if project_uri in node_to_index:
        project_to_graph_index[project_name] = node_to_index[project_uri]
df["_graph_index"] = df["_project_key"].map(project_to_graph_index)
missing_projects = df.loc[df["_graph_index"].isna(), "_project_key"].tolist()
if missing_projects:
    print("\nCSV projects not found in KG:", len(missing_projects))
    print("Examples:", missing_projects[:15])
df = df.dropna(subset=["_graph_index"]).reset_index(drop=True)
if df.empty:
    raise ValueError(
        "No CSV projects were mapped to KG nodes. "
        "Check project IDs in the CSV and TTL."
    )
df["_graph_index"] = df["_graph_index"].astype(int)
project_indices = torch.tensor(df["_graph_index"].values, dtype=torch.long, device=DEVICE)
print("Successfully mapped projects:", len(df))
print("Unique mapped project nodes:", df["_graph_index"].nunique())
if df["_graph_index"].nunique() < 2:
    raise ValueError("Fewer than two unique project nodes were mapped.")

# Train / validation / test split
n = len(df)
permutation = np.random.default_rng(SEED).permutation(n)
n_train = int(n * TRAIN_RATIO)
n_validation = int(n * VALIDATION_RATIO)
train_idx = permutation[:n_train]
val_idx = permutation[n_train:n_train + n_validation]
test_idx = permutation[n_train + n_validation:]
if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
    raise ValueError("Train, validation, or test split is empty.")
print("\nData split:")
print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Test:", len(test_idx))

# Prepare numerical features
X_raw = df[NUMERICAL_FEATURES].values.astype(np.float32)

# Fit imputer on training data only.
imputer = SimpleImputer(strategy="median")
imputer.fit(X_raw[train_idx])
X_imputed = imputer.transform(X_raw)

# Fit scaler on training data only.
feature_scaler = StandardScaler()
feature_scaler.fit(X_imputed[train_idx])
X_scaled = feature_scaler.transform(X_imputed).astype(np.float32)
X_numerical = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)

# R-GCN layer


class RGCNLayer(nn.Module):

    def __init__(self, input_dim, output_dim, num_relations):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_relations, input_dim, output_dim))
        self.root = nn.Linear(input_dim, output_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.root.weight)
        nn.init.zeros_(self.root.bias)

    def forward(self, x, edge_groups):
        output = self.root(x)
        aggregate = torch.zeros_like(output)
        degree = torch.zeros((x.shape[0], 1), device=x.device)
        for relation_id, (src, dst) in enumerate(edge_groups):
            if src.numel() == 0:
                continue
            messages = x.index_select(0, src) @ self.weight[relation_id]
            aggregate.index_add_(0, dst, messages)
            degree.index_add_(0, dst, torch.ones((dst.numel(), 1), device=x.device))
        aggregate = aggregate / degree.clamp_min(1.0)
        return output + aggregate

# Deep bidirectional fusion block


class DeepFusionBlock(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.kg_to_numeric = nn.Linear(hidden_dim, hidden_dim)
        self.numeric_to_kg = nn.Linear(hidden_dim, hidden_dim)
        self.numeric_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.kg_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.numeric_norm = nn.LayerNorm(hidden_dim)
        self.kg_norm = nn.LayerNorm(hidden_dim)
        self.numeric_ffn = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim * 2
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            )
        )
        self.kg_ffn = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim * 2
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                hidden_dim * 2,
                hidden_dim
            )
        )
        self.numeric_ffn_norm = nn.LayerNorm(hidden_dim)
        self.kg_ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, numerical_state, kg_state):
        combined = torch.cat([numerical_state, kg_state], dim=1)
        # KG -> Numerical branch.
        kg_message = self.kg_to_numeric(kg_state)
        numerical_gate = torch.sigmoid(self.numeric_gate(combined))
        numerical_updated = numerical_state + numerical_gate * kg_message
        numerical_updated = self.numeric_norm(numerical_updated)
        # Numerical -> KG branch.
        numerical_message = self.numeric_to_kg(numerical_state)
        kg_gate = torch.sigmoid(self.kg_gate(combined))
        kg_updated = kg_state + kg_gate * numerical_message
        kg_updated = self.kg_norm(kg_updated)
        # Residual feed-forward transformations.
        numerical_updated = (
            self.numeric_ffn_norm(
                numerical_updated
                + self.dropout(
                    self.numeric_ffn(numerical_updated)
                )
            )
        )
        kg_updated = self.kg_ffn_norm(kg_updated + self.dropout(self.kg_ffn(kg_updated)))
        return numerical_updated, kg_updated

# Deep R-GCN + MLP model


class DeepRGCNMLP(nn.Module):

    def __init__(self):
        super().__init__()
        # KG branch.
        self.rgcn1 = RGCNLayer(graph_input_dim, RGCN_HIDDEN_DIM, num_relations)
        self.rgcn2 = RGCNLayer(RGCN_HIDDEN_DIM, RGCN_OUTPUT_DIM, num_relations)
        self.kg_projection = nn.Linear(RGCN_OUTPUT_DIM, FUSION_HIDDEN_DIM)
        # Numerical branch.
        self.numeric_projection = nn.Sequential(
            nn.Linear(
                len(NUMERICAL_FEATURES),
                NUMERICAL_HIDDEN_DIM
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                NUMERICAL_HIDDEN_DIM,
                FUSION_HIDDEN_DIM
            ),
            nn.ReLU()
        )
        # Three bidirectional fusion blocks.
        self.fusion_blocks = nn.ModuleList([
            DeepFusionBlock(
                FUSION_HIDDEN_DIM
            )
            for _ in range(
                NUMBER_OF_DEEP_FUSION_BLOCKS
            )
        ])
        # Prediction head.
        self.prediction_head = nn.Sequential(
            nn.Linear(
                FUSION_HIDDEN_DIM * 2,
                64
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                64,
                32
            ),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(
                32,
                1
            )
        )

    def forward(self, graph_features, edge_groups, project_indices, numerical_features):

        # R-gcn representation.
        graph_hidden = self.rgcn1(graph_features, edge_groups)
        graph_hidden = F.relu(graph_hidden)
        graph_hidden = F.dropout(graph_hidden, p=DROPOUT, training=self.training)
        graph_hidden = self.rgcn2(graph_hidden, edge_groups)
        graph_hidden = F.relu(graph_hidden)
        # Extract embeddings of project nodes.
        project_graph_embedding = graph_hidden.index_select(0, project_indices)
        kg_state = F.relu(self.kg_projection(project_graph_embedding))

        # Numerical representation.
        numerical_state = self.numeric_projection(numerical_features)

        # Deep bidirectional fusion.
        for fusion_block in self.fusion_blocks:
            numerical_state, kg_state = fusion_block(numerical_state, kg_state)

        # Joint representation.
        final_representation = torch.cat([numerical_state, kg_state], dim=1)

        # Prediction.
        output = self.prediction_head(final_representation)
        return output.squeeze(1)

# Metrics


def calculate_regression_metrics(y_true, y_pred):
    return {
        "MAE": float(
            mean_absolute_error(
                y_true,
                y_pred
            )
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred
                )
            )
        ),
        "R2": float(
            r2_score(
                y_true,
                y_pred
            )
        ) if len(y_true) > 1 else float("nan")
    }


def calculate_classification_metrics(y_true, y_pred):
    return {
        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        )
    }

# Training function


def train_model(model, y_values, y_scaler, task):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    if task == "classification":
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.MSELoss()
    y_tensor = torch.tensor(y_values, dtype=torch.float32, device=DEVICE)
    train_tensor = torch.tensor(train_idx, dtype=torch.long, device=DEVICE)
    validation_tensor = torch.tensor(val_idx, dtype=torch.long, device=DEVICE)
    if task == "classification":
        best_score = -float("inf")
    else:
        best_score = float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        # Training.
        model.train()
        optimizer.zero_grad()
        predictions = model(X_graph, edge_groups, project_indices, X_numerical)
        train_loss = criterion(predictions[train_tensor], y_tensor[train_tensor])
        train_loss.backward()
        optimizer.step()
        # Validation.
        model.eval()
        with torch.no_grad():
            validation_predictions = model(X_graph, edge_groups, project_indices, X_numerical)
            validation_output = validation_predictions[validation_tensor] .cpu() .numpy()
            validation_actual_scaled = y_tensor[validation_tensor] .cpu() .numpy()
        if task == "classification":
            probabilities = sigmoid(validation_output)
            predicted_classes = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
            validation_actual = validation_actual_scaled.astype(int)
            validation_metric = f1_score(validation_actual, predicted_classes, zero_division=0)
            improved = validation_metric > best_score
            metric_name = "Validation F1"
        else:
            validation_pred_raw = (
                y_scaler.inverse_transform(
                    validation_output.reshape(-1, 1)
                ).ravel()
            )
            validation_true_raw = (
                y_scaler.inverse_transform(
                    validation_actual_scaled.reshape(-1, 1)
                ).ravel()
            )
            validation_pred_raw = np.maximum(validation_pred_raw, 0)
            validation_metric = mean_absolute_error(validation_true_raw, validation_pred_raw)
            improved = validation_metric < best_score
            metric_name = "Validation MAE"
        history.append({
            "epoch": epoch,
            "train_loss": float(
                train_loss.item()
            ),
            "validation_metric": float(
                validation_metric
            ),
            "task": task
        })
        if improved:
            best_score = float(validation_metric)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"Train loss: {train_loss.item():.6f} | "
                f"{metric_name}: {validation_metric:.6f}"
            )
        if patience_counter >= PATIENCE:
            print("Early stopping at epoch:", epoch)
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    return model, best_epoch, best_score, history

# Predictions


def predict_model(model, y_scaler, task):
    model.eval()
    with torch.no_grad():
        raw = model(X_graph, edge_groups, project_indices, X_numerical).cpu().numpy().ravel()
    if task == "classification":
        probabilities = sigmoid(raw)
        classes = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
        return probabilities, classes
    predictions = y_scaler.inverse_transform(raw.reshape(-1, 1)).ravel()
    return np.maximum(predictions, 0)

# Export model parameters


def export_weights_and_biases(model, target_name):
    target_folder = os.path.join(OUTPUT_DIR, target_name)
    os.makedirs(target_folder, exist_ok=True)
    arrays = {}
    summary_rows = []
    value_rows = []
    for name, parameter in model.named_parameters():
        values = parameter.detach().cpu().numpy()
        arrays[name] = values
        summary_rows.append({
            "parameter_name": name,
            "parameter_type": (
                "bias" if "bias" in name.lower()
                else "weight" if "weight" in name.lower()
                else "other"
            ),
            "shape": str(values.shape),
            "number_of_parameters": int(
                values.size
            ),
            "l2_norm": float(
                np.linalg.norm(values)
            ),
            "mean": float(
                np.mean(values)
            ),
            "std": float(
                np.std(values)
            )
        })
        for index, value in enumerate(values.reshape(-1)):
            value_rows.append({"parameter_name": name, "flat_index": index, "value": float(value)})
    np.savez_compressed(os.path.join(target_folder, "weights_and_biases.npz"), **arrays)
    pd.DataFrame(
        summary_rows
    ).to_csv(
        os.path.join(
            target_folder,
            "weights_and_biases_summary.csv"
        ),
        index=False
    )
    pd.DataFrame(
        value_rows
    ).to_csv(
        os.path.join(
            target_folder,
            "weights_and_biases_values.csv"
        ),
        index=False
    )

# Train all eight targets
all_results = []
all_predictions = []
all_histories = []
split_labels = np.full(len(df), "train", dtype=object)
split_labels[val_idx] = "validation"
split_labels[test_idx] = "test"
for target_name in TARGETS:
    print("\n" + "=" * 80)
    print("TARGET:", target_name)
    print("=" * 80)
    task = "classification" if target_name in CLASSIFICATION_TARGETS else "regression"
    y_raw = df[target_name].values.astype(np.float32)
    if task == "classification":
        y_values = y_raw.copy()
        y_scaler = None
    else:
        y_scaler = StandardScaler()
        y_scaler.fit(y_raw[train_idx].reshape(-1, 1))
        y_values = y_scaler.transform(y_raw.reshape(-1, 1)).ravel().astype(np.float32)
    model = DeepRGCNMLP().to(DEVICE)
    print("Training task:", task)
    model, best_epoch, best_score, history = train_model(
        model=model,
        y_values=y_values,
        y_scaler=y_scaler,
        task=task
    )
    for row in history:
        all_histories.append({"target": target_name, **row})
    if task == "classification":
        probabilities, predictions = predict_model(model, y_scaler, task)
    else:
        predictions = predict_model(model, y_scaler, task)
        probabilities = None
    # Validation and test evaluation.
    for split_name, indices in {"validation": val_idx, "test": test_idx}.items():
        actual = y_raw[indices]
        predicted = predictions[indices]
        if task == "classification":
            metrics = calculate_classification_metrics(actual.astype(int), predicted.astype(int))
            primary_metric = metrics["F1"]
        else:
            metrics = calculate_regression_metrics(actual, predicted)
            primary_metric = metrics["MAE"]
        print(split_name.upper(), metrics)
        all_results.append({
            "target": target_name,
            "task": task,
            "split": split_name,
            "best_epoch": best_epoch,
            "best_validation_metric": best_score,
            "primary_metric": primary_metric,
            **metrics
        })
    # Save predictions.
    prediction_frame = pd.DataFrame({
        "project_id": df["_project_key"].astype(str).values,
        "target": target_name,
        "task": task,
        "actual": y_raw,
        "split": split_labels
    })
    if task == "classification":
        prediction_frame["deep_probability"] = probabilities
        prediction_frame["deep_prediction"] = predictions
        prediction_frame["threshold"] = CLASSIFICATION_THRESHOLD
    else:
        prediction_frame["deep_prediction"] = predictions
    all_predictions.append(prediction_frame)
    # Save checkpoint.
    target_folder = os.path.join(OUTPUT_DIR, target_name)
    os.makedirs(target_folder, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "target": target_name,
        "task": task,
        "best_epoch": best_epoch,
        "best_validation_metric": best_score,
        "graph_input_dim": graph_input_dim,
        "num_nodes": num_nodes,
        "num_relations": num_relations,
        "relation_to_id": relation_to_id,
        "type_vocabulary": type_vocabulary,
        "categorical_vocabulary": categorical_vocabulary,
        "numerical_features": NUMERICAL_FEATURES,
        "numeric_graph_predicates": NUMERIC_GRAPH_PREDICATES,
        "categorical_graph_predicates": CATEGORICAL_GRAPH_PREDICATES,
        "target_scaler_mean": (
            y_scaler.mean_.tolist()
            if y_scaler is not None
            else None
        ),
        "target_scaler_scale": (
            y_scaler.scale_.tolist()
            if y_scaler is not None
            else None
        ),
        "imputer_statistics": imputer.statistics_.tolist(),
        "feature_scaler_mean": feature_scaler.mean_.tolist(),
        "feature_scaler_scale": feature_scaler.scale_.tolist(),
        "graph_numeric_scaler_mean": graph_numeric_scaler.mean_.tolist(),
        "graph_numeric_scaler_scale": graph_numeric_scaler.scale_.tolist(),
        "architecture": {
            "rgcn_layers": 2,
            "rgcn_hidden_dim": RGCN_HIDDEN_DIM,
            "rgcn_output_dim": RGCN_OUTPUT_DIM,
            "numerical_hidden_dim": NUMERICAL_HIDDEN_DIM,
            "fusion_hidden_dim": FUSION_HIDDEN_DIM,
            "deep_fusion_blocks": NUMBER_OF_DEEP_FUSION_BLOCKS,
            "dropout": DROPOUT
        }
    }
    torch.save(checkpoint, os.path.join(target_folder, "deep_rgcn_mlp_checkpoint.pt"))
    export_weights_and_biases(model, target_name)

# Export results
results_df = pd.DataFrame(all_results)
predictions_df = pd.concat(all_predictions, ignore_index=True)
history_df = pd.DataFrame(all_histories)
classification_predictions = predictions_df[predictions_df["task"] == "classification"].copy()
regression_predictions = predictions_df[predictions_df["task"] == "regression"].copy()
results_df.to_csv(os.path.join(OUTPUT_DIR, "deep_rgcn_evaluation.csv"), index=False)
predictions_df.to_csv(os.path.join(OUTPUT_DIR, "deep_rgcn_all_predictions.csv"), index=False)
classification_predictions.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "deep_rgcn_classification_predictions.csv"
    ),
    index=False
)
regression_predictions.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "deep_rgcn_regression_predictions.csv"
    ),
    index=False
)
history_df.to_csv(os.path.join(OUTPUT_DIR, "deep_rgcn_training_history.csv"), index=False)

# Create excel workbook
EXCEL_PATH = os.path.join(OUTPUT_DIR, "COMPLETE_DEEP_RGCN_FINAL_RESULTS.xlsx")
with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
    results_df.to_excel(writer, sheet_name="Evaluation", index=False)
    classification_predictions.to_excel(writer, sheet_name="Classification", index=False)
    regression_predictions.to_excel(writer, sheet_name="Regression", index=False)
    history_df.to_excel(writer, sheet_name="Training_History", index=False)

# Format workbook.
workbook = load_workbook(EXCEL_PATH)
header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
header_font = Font(bold=True, color="FFFFFF")
for worksheet in workbook.worksheets:
    worksheet.freeze_panes = "A2"
    if worksheet.max_row > 1:
        worksheet.auto_filter.ref = worksheet.dimensions
    worksheet.row_dimensions[1].height = 25
    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
    for column_cells in worksheet.columns:
        max_length = max(
            (
                len(str(cell.value))
                for cell in column_cells
                if cell.value is not None
            ),
            default=10
        )
        column_letter = get_column_letter(column_cells[0].column)
        worksheet.column_dimensions[column_letter].width = min(max_length + 3, 35)
workbook.save(EXCEL_PATH)

# Save experiment information
experiment_information = {
    "experiment": "Deep R-GCN + MLP",
    "rdf_triples": len(rdf_graph),
    "domain_namespace": DOMAIN_NAMESPACE,
    "project_namespace": PROJECT_NAMESPACE,
    "project_individuals_detected": len(project_uri_map),
    "allowed_nodes": num_nodes,
    "allowed_forward_edges": len(raw_edges),
    "number_of_relations": num_relations,
    "graph_feature_dimension": graph_input_dim,
    "mapped_projects": len(df),
    "training_projects": len(train_idx),
    "validation_projects": len(val_idx),
    "test_projects": len(test_idx),
    "classification_targets": CLASSIFICATION_TARGETS,
    "regression_targets": REGRESSION_TARGETS,
    "numerical_features": NUMERICAL_FEATURES,
    "classification_threshold": CLASSIFICATION_THRESHOLD,
    "leakage_filter": {
        "forbidden_predicate_tokens": FORBIDDEN_PREDICATE_TOKENS,
        "forbidden_node_tokens": FORBIDDEN_NODE_TOKENS
    },
    "edge_filter_diagnostics": rejected,
    "architecture": {
        "rgcn_layers": 2,
        "rgcn_hidden_dim": RGCN_HIDDEN_DIM,
        "rgcn_output_dim": RGCN_OUTPUT_DIM,
        "numerical_hidden_dim": NUMERICAL_HIDDEN_DIM,
        "fusion_hidden_dim": FUSION_HIDDEN_DIM,
        "deep_fusion_blocks": NUMBER_OF_DEEP_FUSION_BLOCKS,
        "dropout": DROPOUT
    },
    "data_split": {
        "training_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": 1.0 - TRAIN_RATIO - VALIDATION_RATIO,
        "random_seed": SEED
    }
}
with open(os.path.join(OUTPUT_DIR, "experiment_information.json"), "w", encoding="utf-8") as f:
    json.dump(experiment_information, f, indent=4)

# Final results
print("\n")
print("=" * 100)
print("FINAL DEEP KG-ML RESULTS")
print("=" * 100)
print(results_df.to_string(index=False))
print("\n")
print("=" * 100)
print("DEEP R-GCN EXPERIMENT COMPLETED")
print("=" * 100)
print("\nOutput directory:", OUTPUT_DIR)
print("\nExcel workbook:")
print(EXCEL_PATH)
print("\nExcel sheets:")
print("- Evaluation")
print("- Classification")
print("- Regression")
print("- Training_History")
print("\nClassification metrics:")
print("- F1-score")
print("- Precision")
print("- Recall")
print("\nRegression metrics:")
print("- MAE")
print("- RMSE")
print("- R2")
print("\nFor each target:")
print("- deep_rgcn_mlp_checkpoint.pt")
print("- weights_and_biases.npz")
print("- weights_and_biases_summary.csv")
print("- weights_and_biases_values.csv")
print("\n" + "=" * 100)
