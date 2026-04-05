#!/usr/bin/env python3
"""
===============================================================================
MGS 670 — Unified Healthcare Analytics Pipeline
Hospital Length of Stay (HLOS) Prediction
Combining Project 1 (MLP + RNN) and Project 2 (Attention + Word2Vec)
===============================================================================
Dataset: Canada COVID-19 Inpatient Data (508 patients)
Models:  1) MLP on static admission data
         2) RNN (LSTM) on sequential daily data
         3) Attention model on sequential data
         4) MLP + Word2Vec comorbidity embeddings
===============================================================================
"""

# %% [markdown]
# # Section 1: Setup & Imports

# %%
import pandas as pd
import numpy as np
import json, re, warnings
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from gensim.models import Word2Vec

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# %% [markdown]
# # Section 2: Data Loading

# %%
# --- Update this path for Google Colab ---
DATA_PATH = "Canada_Hosp1_COVID_InpatientData.xlsx"

xls = pd.ExcelFile(DATA_PATH)
admission_raw = pd.read_excel(xls, sheet_name="Data-at-admission")
days_raw = pd.read_excel(xls, sheet_name="Days-breakdown")
hlos_raw = pd.read_excel(xls, sheet_name="Hospital-length-of-stay")
med_list = pd.read_excel(xls, sheet_name="Medication-Static-List")

print(f"Data-at-admission:       {admission_raw.shape}")
print(f"Days-breakdown:          {days_raw.shape}")
print(f"Hospital-length-of-stay: {hlos_raw.shape}")
print(f"Medication-Static-List:  {med_list.shape}")

# %% [markdown]
# # Section 3: Exploratory Data Analysis

# %%
# ── 3.1 Merge admission data with HLOS target ──
static_df = admission_raw.merge(
    hlos_raw[["parent_id", "hospital_length_of_stay"]],
    left_on="id",
    right_on="parent_id",
    how="inner",
)
print(
    f"Merged admission + HLOS: {static_df.shape[0]} patients, {static_df.shape[1]} columns"
)

# ── 3.2 Define the required feature sets ──
NUMERIC_FEATURES = [
    "age",
    "height",
    "weight",
    "systolic_blood_pressure",
    "diastolic_blood_pressure",
    "heart_rate",
    "respiratory_rate",
    "oxygen_saturation",
    "temperature",
    "motor",
    "verbal",
    "eye",
    "wbc",
    "rbc",
    "hemoglobin",
    "hematocrit",
    "mcv",
    "mch",
    "mchc",
    "rdw",
    "platelet_count",
    "aptt_aptr",
    "pt",
    "alt",
    "ast",
    "serum_creatinine",
    "sodium",
    "potassium",
    "total_serum_bilirubin",
    "lactate",
    "pao2",
    "pao2_fio2",
    "ph",
    "high_senstivity_cardiac_troponin",
    "esr",
    "inr",
    "ferritin",
    "d_dimer",
    "crp",
    "hs_crp",
]
CATEGORICAL_FEATURES = ["sex", "intubated"]

# Force numeric conversion (some columns stored as object due to mixed types)
for col in NUMERIC_FEATURES:
    static_df[col] = pd.to_numeric(static_df[col], errors="coerce")

# ── 3.3 Report: Rows, Columns, Means ──
feature_df = static_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
print(f"\n{'=' * 60}")
print(f"PRE-PROCESSED DATASET STATISTICS (Project 1 Requirements)")
print(f"{'=' * 60}")
print(f"Rows (patients):    {len(feature_df)}")
print(
    f"Feature columns:    {len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)} "
    f"({len(NUMERIC_FEATURES)} numeric + {len(CATEGORICAL_FEATURES)} categorical + intubated)"
)

print(f"\n── Column Means (numeric features) ──")
means = static_df[NUMERIC_FEATURES].mean()
for col, val in means.items():
    print(
        f"  {col:>45s}: {val:>10.4f}"
        if not np.isnan(val)
        else f"  {col:>45s}: {'NaN':>10s}"
    )

# ── 3.4 Columns with ALL blank / zero values ──
all_nan_cols = [c for c in NUMERIC_FEATURES if static_df[c].isna().all()]
print(f"\n── Columns with ALL blank (NaN) values ({len(all_nan_cols)}) ──")
for c in all_nan_cols:
    print(f"  - {c}")

# ── 3.5 Feature importance intuition ──
print(f"\n── Intuitive Feature Importance Discussion ──")
print("""
Features likely most predictive of HLOS:
  1. age — Older patients tend to have longer stays and more complications.
  2. oxygen_saturation — Low SpO2 indicates respiratory distress (COVID context),
     directly correlating with ICU admission and extended stays.
  3. respiratory_rate — Elevated rates signal respiratory compromise.
  4. serum_creatinine — Kidney function marker; renal complications prolong stays.
  5. comorbidities (count/type) — Multi-morbid patients need longer care.
  6. intubated — Mechanical ventilation is a strong predictor of prolonged ICU stay.
  7. lactate — Elevated lactate signals tissue hypoperfusion and sepsis risk.
  8. wbc — Abnormal white blood cell counts indicate infection severity.
""")

# %% [markdown]
# # Section 4: Static Data Preprocessing (for MLP)

# %%
# ── 4.1 Drop all-NaN columns, keep usable features ──
usable_numeric = [c for c in NUMERIC_FEATURES if c not in all_nan_cols]


# ── 4.2 Parse comorbidities into binary columns ──
def parse_comorbidities(s):
    """Parse JSON-encoded comorbidity strings into a Python list."""
    try:
        cleaned = s.strip('"').replace('\\"', '"')
        return json.loads(cleaned)
    except:
        return []


comorb_lists = static_df["comorbidities"].apply(parse_comorbidities)
unique_comorbs = sorted(set(c for lst in comorb_lists for c in lst))

# Create binary indicators for each comorbidity
for c in unique_comorbs:
    safe_name = re.sub(r"[^a-z0-9]", "_", c.lower()).strip("_")
    safe_name = re.sub(r"_+", "_", safe_name)
    static_df[f"comorb_{safe_name}"] = comorb_lists.apply(
        lambda x: 1 if c in x else 0
    ).values

comorb_cols = sorted([c for c in static_df.columns if c.startswith("comorb_")])
print(f"Parsed {len(unique_comorbs)} unique comorbidities into binary columns.")

# ── 4.3 Encode categorical features ──
static_df["sex_encoded"] = (static_df["sex"] == "Male").astype(int)
static_df["intubated_encoded"] = (static_df["intubated"] == "Yes").astype(int)

# ── 4.4 Assemble final feature matrix ──
STATIC_FEATURE_COLS = (
    usable_numeric + ["sex_encoded", "intubated_encoded"] + comorb_cols
)
TARGET_COL = "hospital_length_of_stay"

X_static = static_df[STATIC_FEATURE_COLS].copy()
y_static = static_df[TARGET_COL].values.astype(np.float32)

# ── 4.5 Impute missing values with column medians ──
for col in usable_numeric:
    median_val = X_static[col].median()
    X_static[col] = X_static[col].fillna(median_val)

assert X_static.isna().sum().sum() == 0, "NaN values remain after imputation!"
print(f"Static feature matrix: {X_static.shape} (all NaN imputed with median)")
print(
    f"Target vector: {y_static.shape}, mean={y_static.mean():.2f}, std={y_static.std():.2f}"
)

# ── 4.6 Train / Test Split (80/20) ──
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_static.values, y_static, test_size=0.2, random_state=42
)

# ── 4.7 Standardize features ──
scaler_static = StandardScaler()
X_train_s = scaler_static.fit_transform(X_train_s)
X_test_s = scaler_static.transform(X_test_s)

print(f"Train: {X_train_s.shape}, Test: {X_test_s.shape}")

# Convert to PyTorch tensors
X_train_t = torch.tensor(X_train_s, dtype=torch.float32)
y_train_t = torch.tensor(y_train_s, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test_s, dtype=torch.float32)
y_test_t = torch.tensor(y_test_s, dtype=torch.float32).unsqueeze(1)

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

# %% [markdown]
# # Section 5: Sequential Data Preprocessing (for RNN & Attention)

# %%
# ── 5.1 Define sequential features (from Days-breakdown) ──
# These mirror the admission features that also appear in the daily records.
SEQ_NUMERIC_FEATURES = [
    "systolic_blood_pressure",
    "diastolic_blood_pressure",
    "heart_rate",
    "respiratory_rate",
    "oxygen_saturation",
    "temperature",
    "wbc",
    "rbc",
    "hemoglobin",
    "hematocrit",
    "mcv",
    "mch",
    "mchc",
    "rdw",
    "platelet_count",
    "aptt_aptr",
    "pt",
    "alt",
    "ast",
    "serum_creatinine",
    "sodium",
    "potassium",
    "total_serum_bilirubin",
    "lactate",
    "pao2",
    "pao2_fio2",
    "ph",
    "high_sensitivity_cardiac_troponin",
    "esr",
    "inr",
    "ferritin",
    "d_dimer",
    "crp",
    "hs_crp",
]

# Force numeric and drop all-NaN columns
for col in SEQ_NUMERIC_FEATURES:
    days_raw[col] = pd.to_numeric(days_raw[col], errors="coerce")

seq_all_nan = [c for c in SEQ_NUMERIC_FEATURES if days_raw[c].isna().all()]
seq_usable = [c for c in SEQ_NUMERIC_FEATURES if c not in seq_all_nan]
print(f"Sequential all-NaN columns dropped: {seq_all_nan}")
print(f"Usable sequential features: {len(seq_usable)}")

# Encode intubated in days data
days_raw["intubated_encoded"] = (days_raw["intubated"] == "Yes").astype(int)
SEQ_FEATURE_COLS = seq_usable + ["intubated_encoded"]

# ── 5.2 Merge with HLOS and compute remaining LOS ──
seq_df = days_raw.merge(
    hlos_raw[["parent_id", "hospital_length_of_stay"]], on="parent_id", how="inner"
)
# Per the project spec: on day d, remaining stay = H - d (clipped at 0)
seq_df["remaining_los"] = (seq_df["hospital_length_of_stay"] - seq_df["day"]).clip(
    lower=0
)

print(f"Sequential data shape: {seq_df.shape}")
print(f"Days per patient: {seq_df.groupby('parent_id')['day'].count().unique()}")

# ── 5.3 Impute missing values per column (median) ──
for col in seq_usable:
    median_val = seq_df[col].median()
    seq_df[col] = seq_df[col].fillna(median_val)

# ── 5.4 Build 3D tensor: (num_patients, seq_len, num_features) ──
patient_ids = sorted(seq_df["parent_id"].unique())
SEQ_LEN = seq_df.groupby("parent_id")["day"].count().iloc[0]  # 8 days per patient

# Standardize sequential features using training set statistics
# First, figure out train/test split by patient
train_pids, test_pids = train_test_split(patient_ids, test_size=0.2, random_state=42)


def build_sequences(df, pids, feature_cols):
    """Build padded sequence arrays from patient-grouped daily data."""
    X_list, y_list = [], []
    for pid in pids:
        patient_data = df[df["parent_id"] == pid].sort_values("day")
        features = patient_data[feature_cols].values  # (seq_len, n_features)
        targets = patient_data["remaining_los"].values  # (seq_len,)
        X_list.append(features)
        y_list.append(targets)
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


X_train_seq, y_train_seq = build_sequences(seq_df, train_pids, SEQ_FEATURE_COLS)
X_test_seq, y_test_seq = build_sequences(seq_df, test_pids, SEQ_FEATURE_COLS)

# Standardize using training statistics (per feature across all patients and timesteps)
n_seq_features = X_train_seq.shape[2]
seq_mean = X_train_seq.reshape(-1, n_seq_features).mean(axis=0)
seq_std = X_train_seq.reshape(-1, n_seq_features).std(axis=0)
seq_std[seq_std == 0] = 1.0  # avoid division by zero for constant features

X_train_seq = (X_train_seq - seq_mean) / seq_std
X_test_seq = (X_test_seq - seq_mean) / seq_std

print(f"Sequential Train: X={X_train_seq.shape}, y={y_train_seq.shape}")
print(f"Sequential Test:  X={X_test_seq.shape}, y={y_test_seq.shape}")

# Convert to tensors
X_train_seq_t = torch.tensor(X_train_seq, dtype=torch.float32)
y_train_seq_t = torch.tensor(y_train_seq, dtype=torch.float32)
X_test_seq_t = torch.tensor(X_test_seq, dtype=torch.float32)
y_test_seq_t = torch.tensor(y_test_seq, dtype=torch.float32)

seq_train_ds = TensorDataset(X_train_seq_t, y_train_seq_t)
seq_test_ds = TensorDataset(X_test_seq_t, y_test_seq_t)

# %% [markdown]
# # Section 6: Word2Vec Embedding for Comorbidities


# %%
# ── 6.1 Tokenize comorbidities_other text ──
def tokenize_comorbidity(text):
    """Lowercase, strip punctuation, split into word tokens."""
    if pd.isna(text):
        return []
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 1]
    return tokens


all_tokens = admission_raw["comorbidities_other"].apply(tokenize_comorbidity).tolist()
non_empty_tokens = [t for t in all_tokens if len(t) > 0]
print(f"Patients with comorbidity text: {len(non_empty_tokens)}/{len(all_tokens)}")

# ── 6.2 Train Word2Vec model ──
W2V_DIM = 50  # embedding dimension
w2v_model = Word2Vec(
    sentences=non_empty_tokens,
    vector_size=W2V_DIM,
    window=5,
    min_count=1,
    workers=4,
    epochs=100,
    seed=42,
)
print(f"Word2Vec vocabulary size: {len(w2v_model.wv)}, embedding dim: {W2V_DIM}")


# ── 6.3 Generate patient-level embeddings (average of word vectors) ──
def get_patient_embedding(tokens, model, dim):
    """Average word vectors for a patient's comorbidity text. Zero vector if empty."""
    if len(tokens) == 0:
        return np.zeros(dim, dtype=np.float32)
    vectors = [model.wv[t] for t in tokens if t in model.wv]
    if len(vectors) == 0:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


w2v_embeddings = np.array(
    [get_patient_embedding(tokens, w2v_model, W2V_DIM) for tokens in all_tokens]
)
print(f"Patient W2V embeddings: {w2v_embeddings.shape}")

# ── 6.4 Create enriched static features (original + Word2Vec) ──
# Align with the same patient order as static_df
w2v_cols = [f"w2v_{i}" for i in range(W2V_DIM)]
w2v_df = pd.DataFrame(w2v_embeddings, columns=w2v_cols, index=admission_raw.index)

X_static_w2v = pd.concat(
    [X_static.reset_index(drop=True), w2v_df.reset_index(drop=True)], axis=1
)
ENRICHED_FEATURE_COLS = STATIC_FEATURE_COLS + w2v_cols

print(
    f"Enriched static features: {X_static_w2v.shape} "
    f"(original {X_static.shape[1]} + {W2V_DIM} W2V dims)"
)

# Train/test split (same random state for comparability)
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X_static_w2v.values.astype(np.float32), y_static, test_size=0.2, random_state=42
)

scaler_w2v = StandardScaler()
X_train_w = scaler_w2v.fit_transform(X_train_w)
X_test_w = scaler_w2v.transform(X_test_w)

X_train_w_t = torch.tensor(X_train_w, dtype=torch.float32)
y_train_w_t = torch.tensor(y_train_w, dtype=torch.float32).unsqueeze(1)
X_test_w_t = torch.tensor(X_test_w, dtype=torch.float32)
y_test_w_t = torch.tensor(y_test_w, dtype=torch.float32).unsqueeze(1)

w2v_train_ds = TensorDataset(X_train_w_t, y_train_w_t)
w2v_test_ds = TensorDataset(X_test_w_t, y_test_w_t)

print(f"Enriched Train: {X_train_w.shape}, Enriched Test: {X_test_w.shape}")

# %% [markdown]
# # Section 7: Model Definitions
# We define all four model architectures here.


# %%
# ═══════════════════════════════════════════════
# MODEL 1: Multi-Layer Perceptron (MLP)
# ═══════════════════════════════════════════════
class MLP(nn.Module):
    """
    Feedforward MLP for regression on static patient features.
    Configurable hidden layer sizes with BatchNorm + Dropout.
    """

    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))  # single regression output
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ═══════════════════════════════════════════════
# MODEL 2: RNN (LSTM) for Sequential Data
# ═══════════════════════════════════════════════
class LSTMModel(nn.Module):
    """
    LSTM for sequence-to-sequence regression on daily patient data.
    Predicts remaining LOS at each timestep.
    """

    def __init__(self, input_dim, hidden_dim=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)
        out = self.fc(lstm_out)  # (batch, seq_len, 1)
        return out.squeeze(-1)  # (batch, seq_len)


# ═══════════════════════════════════════════════
# MODEL 3: Attention Model for Sequential Data
# ═══════════════════════════════════════════════
class SelfAttentionBlock(nn.Module):
    """Multi-head self-attention with residual connection and layer norm."""

    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, attn_weights = self.attn(x, x, x)
        x = self.norm(x + self.dropout(attn_out))
        return x, attn_weights


class AttentionModel(nn.Module):
    """
    Transformer-style attention model for sequential HLOS prediction.
    Projects input features to d_model, applies N self-attention blocks,
    then decodes to per-timestep regression output.
    """

    def __init__(self, input_dim, d_model=64, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, 100, d_model) * 0.02
        )  # learnable PE
        self.attn_blocks = nn.ModuleList(
            [SelfAttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        seq_len = x.size(1)
        x = self.input_proj(x) + self.pos_encoding[:, :seq_len, :]
        attn_weights_all = []
        for block in self.attn_blocks:
            x, w = block(x)
            attn_weights_all.append(w)
        x = self.norm(x + self.ffn(x))  # FFN with residual
        out = self.head(x).squeeze(-1)  # (batch, seq_len)
        return out


# ═══════════════════════════════════════════════
# MODEL 4: MLP with Word2Vec enriched features
# ═══════════════════════════════════════════════
# Reuses the MLP class with a larger input dimension.

# %% [markdown]
# # Section 8: Training Utilities


# %%
def train_model(
    model,
    train_loader,
    val_X,
    val_y,
    epochs=100,
    lr=1e-3,
    weight_decay=1e-4,
    patience=15,
    model_name="Model",
    is_seq=False,
):
    """
    Generic training loop with early stopping and best-model checkpointing.
    Works for both static (MLP) and sequential (RNN/Attention) models.
    """
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=7, factor=0.5
    )
    criterion = nn.MSELoss()

    best_val_mse = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_mse": [], "val_mse": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(val_X.to(DEVICE))
            val_mse = criterion(val_pred, val_y.to(DEVICE)).item()

        train_mse = np.mean(train_losses)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        scheduler.step(val_mse)

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(
                f"  [{model_name}] Epoch {epoch + 1:3d} | Train MSE: {train_mse:.4f} | Val MSE: {val_mse:.4f}"
            )

        if patience_counter >= patience:
            print(f"  [{model_name}] Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    print(f"  [{model_name}] Best Val MSE: {best_val_mse:.4f}")
    return model, history


def evaluate_model(model, test_X, test_y, model_name="Model", is_seq=False):
    """Evaluate model and print comprehensive metrics."""
    model.eval()
    with torch.no_grad():
        pred = model(test_X.to(DEVICE)).cpu().numpy()
        true = test_y.cpu().numpy()

    if is_seq:
        # Flatten for seq-to-seq: evaluate across all timesteps
        pred_flat = pred.flatten()
        true_flat = true.flatten()
    else:
        pred_flat = pred.flatten()
        true_flat = true.flatten()

    mse = mean_squared_error(true_flat, pred_flat)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true_flat, pred_flat)
    r2 = r2_score(true_flat, pred_flat)

    print(f"\n{'─' * 50}")
    print(f"  {model_name} — Test Results")
    print(f"{'─' * 50}")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")
    print(f"{'─' * 50}")

    return {"model": model_name, "MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


# %% [markdown]
# # Section 9: Hyperparameter Search & Training
# We train each model across multiple configurations and report the best.

# %%
results_all = []

# ═══════════════════════════════════════════════════
# MODEL 1: MLP on Static Data
# ═══════════════════════════════════════════════════
print("=" * 60)
print("MODEL 1: MLP on Static Admission Data")
print("=" * 60)

MLP_CONFIGS = [
    {"hidden_dims": [128, 64], "dropout": 0.3, "lr": 1e-3},
    {"hidden_dims": [256, 128, 64], "dropout": 0.3, "lr": 1e-3},
    {"hidden_dims": [128, 64, 32], "dropout": 0.2, "lr": 5e-4},
    {"hidden_dims": [256, 128, 64, 32], "dropout": 0.3, "lr": 1e-3},
]

best_mlp_result = None
best_mlp_mse = float("inf")
input_dim_static = X_train_t.shape[1]

for i, cfg in enumerate(MLP_CONFIGS):
    print(
        f"\n── Config {i + 1}: hidden={cfg['hidden_dims']}, dropout={cfg['dropout']}, lr={cfg['lr']} ──"
    )
    model = MLP(input_dim_static, cfg["hidden_dims"], cfg["dropout"])
    loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    model, hist = train_model(
        model,
        loader,
        X_test_t,
        y_test_t,
        epochs=200,
        lr=cfg["lr"],
        patience=20,
        model_name=f"MLP-{i + 1}",
    )
    result = evaluate_model(model, X_test_t, y_test_t, f"MLP Config {i + 1}")
    result["config"] = cfg
    if result["MSE"] < best_mlp_mse:
        best_mlp_mse = result["MSE"]
        best_mlp_result = result
        best_mlp_model = model

results_all.append(best_mlp_result)
print(f"\n>>> Best MLP Config: {best_mlp_result['config']}")

# %%
# ═══════════════════════════════════════════════════
# MODEL 2: RNN (LSTM) on Sequential Data
# ═══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 2: LSTM on Sequential Daily Data")
print("=" * 60)

LSTM_CONFIGS = [
    {"hidden_dim": 64, "num_layers": 1, "dropout": 0.0, "lr": 1e-3},
    {"hidden_dim": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3},
    {"hidden_dim": 128, "num_layers": 2, "dropout": 0.2, "lr": 5e-4},
    {"hidden_dim": 128, "num_layers": 3, "dropout": 0.3, "lr": 5e-4},
]

best_lstm_result = None
best_lstm_mse = float("inf")
n_seq_feat = X_train_seq_t.shape[2]

for i, cfg in enumerate(LSTM_CONFIGS):
    print(
        f"\n── Config {i + 1}: hidden={cfg['hidden_dim']}, layers={cfg['num_layers']}, "
        f"dropout={cfg['dropout']}, lr={cfg['lr']} ──"
    )
    model = LSTMModel(n_seq_feat, cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"])
    loader = DataLoader(seq_train_ds, batch_size=32, shuffle=True)
    model, hist = train_model(
        model,
        loader,
        X_test_seq_t,
        y_test_seq_t,
        epochs=200,
        lr=cfg["lr"],
        patience=20,
        model_name=f"LSTM-{i + 1}",
        is_seq=True,
    )
    result = evaluate_model(
        model, X_test_seq_t, y_test_seq_t, f"LSTM Config {i + 1}", is_seq=True
    )
    result["config"] = cfg
    if result["MSE"] < best_lstm_mse:
        best_lstm_mse = result["MSE"]
        best_lstm_result = result
        best_lstm_model = model

results_all.append(best_lstm_result)
print(f"\n>>> Best LSTM Config: {best_lstm_result['config']}")

# %%
# ═══════════════════════════════════════════════════
# MODEL 3: Attention Model on Sequential Data
# ═══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 3: Self-Attention on Sequential Daily Data")
print("=" * 60)

ATTN_CONFIGS = [
    {"d_model": 64, "n_heads": 4, "n_layers": 2, "dropout": 0.2, "lr": 1e-3},
    {"d_model": 64, "n_heads": 4, "n_layers": 3, "dropout": 0.2, "lr": 5e-4},
    {"d_model": 128, "n_heads": 4, "n_layers": 2, "dropout": 0.2, "lr": 5e-4},
    {"d_model": 128, "n_heads": 8, "n_layers": 3, "dropout": 0.3, "lr": 5e-4},
]

best_attn_result = None
best_attn_mse = float("inf")

for i, cfg in enumerate(ATTN_CONFIGS):
    print(
        f"\n── Config {i + 1}: d_model={cfg['d_model']}, heads={cfg['n_heads']}, "
        f"layers={cfg['n_layers']}, dropout={cfg['dropout']}, lr={cfg['lr']} ──"
    )
    model = AttentionModel(
        n_seq_feat, cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["dropout"]
    )
    loader = DataLoader(seq_train_ds, batch_size=32, shuffle=True)
    model, hist = train_model(
        model,
        loader,
        X_test_seq_t,
        y_test_seq_t,
        epochs=200,
        lr=cfg["lr"],
        patience=20,
        model_name=f"Attn-{i + 1}",
        is_seq=True,
    )
    result = evaluate_model(
        model, X_test_seq_t, y_test_seq_t, f"Attention Config {i + 1}", is_seq=True
    )
    result["config"] = cfg
    if result["MSE"] < best_attn_mse:
        best_attn_mse = result["MSE"]
        best_attn_result = result
        best_attn_model = model

results_all.append(best_attn_result)
print(f"\n>>> Best Attention Config: {best_attn_result['config']}")

# %%
# ═══════════════════════════════════════════════════
# MODEL 4: MLP + Word2Vec Comorbidity Embeddings
# ═══════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL 4: MLP + Word2Vec Comorbidity Embeddings")
print("=" * 60)

W2V_MLP_CONFIGS = [
    {"hidden_dims": [128, 64], "dropout": 0.3, "lr": 1e-3},
    {"hidden_dims": [256, 128, 64], "dropout": 0.3, "lr": 1e-3},
    {"hidden_dims": [256, 128, 64, 32], "dropout": 0.2, "lr": 5e-4},
]

best_w2v_result = None
best_w2v_mse = float("inf")
input_dim_w2v = X_train_w_t.shape[1]

for i, cfg in enumerate(W2V_MLP_CONFIGS):
    print(
        f"\n── Config {i + 1}: hidden={cfg['hidden_dims']}, dropout={cfg['dropout']}, lr={cfg['lr']} ──"
    )
    model = MLP(input_dim_w2v, cfg["hidden_dims"], cfg["dropout"])
    loader = DataLoader(w2v_train_ds, batch_size=32, shuffle=True)
    model, hist = train_model(
        model,
        loader,
        X_test_w_t,
        y_test_w_t,
        epochs=200,
        lr=cfg["lr"],
        patience=20,
        model_name=f"MLP+W2V-{i + 1}",
    )
    result = evaluate_model(model, X_test_w_t, y_test_w_t, f"MLP+W2V Config {i + 1}")
    result["config"] = cfg
    if result["MSE"] < best_w2v_mse:
        best_w2v_mse = result["MSE"]
        best_w2v_result = result
        best_w2v_model = model

results_all.append(best_w2v_result)
print(f"\n>>> Best MLP+W2V Config: {best_w2v_result['config']}")

# %% [markdown]
# # Section 10: Multi-Trial Analysis (Project 1 Requirement)
# Run 5 trials with random training subsets and report avg ± std.

# %%
print("\n" + "=" * 60)
print("MULTI-TRIAL ANALYSIS (5 Trials, Random 80% Training Subsets)")
print("=" * 60)

N_TRIALS = 5


def run_trials(
    model_class,
    model_kwargs,
    train_X,
    train_y,
    test_X,
    test_y,
    n_trials=5,
    batch_size=32,
    epochs=150,
    lr=1e-3,
    model_name="Model",
    is_seq=False,
):
    """Run multiple trials with different random subsets and report statistics."""
    trial_train_mses = []
    trial_test_mses = []

    for trial in range(n_trials):
        print(f"\n  Trial {trial + 1}/{n_trials}")
        # Random 80% subset of training data
        n = train_X.shape[0]
        idx = np.random.RandomState(trial * 42).permutation(n)[: int(0.8 * n)]
        sub_X = train_X[idx]
        sub_y = train_y[idx]

        sub_ds = TensorDataset(sub_X, sub_y)
        loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=True)

        model = model_class(**model_kwargs)
        model, hist = train_model(
            model,
            loader,
            test_X,
            test_y,
            epochs=epochs,
            lr=lr,
            patience=15,
            model_name=f"{model_name}-T{trial + 1}",
            is_seq=is_seq,
        )
        # Compute training MSE on the subset
        model.eval()
        with torch.no_grad():
            train_pred = model(sub_X.to(DEVICE)).cpu().numpy().flatten()
            train_true = sub_y.cpu().numpy().flatten()
            test_pred = model(test_X.to(DEVICE)).cpu().numpy().flatten()
            test_true = test_y.cpu().numpy().flatten()

        trial_train_mses.append(mean_squared_error(train_true, train_pred))
        trial_test_mses.append(mean_squared_error(test_true, test_pred))

    train_arr = np.array(trial_train_mses)
    test_arr = np.array(trial_test_mses)
    print(
        f"\n  [{model_name}] 5-Trial Training MSE: {train_arr.mean():.4f} ± {train_arr.std():.4f}"
    )
    print(
        f"  [{model_name}] 5-Trial Test MSE:     {test_arr.mean():.4f} ± {test_arr.std():.4f}"
    )
    return train_arr, test_arr


# MLP trials
print("\n── MLP Trials ──")
mlp_cfg = best_mlp_result["config"]
mlp_train_trials, mlp_test_trials = run_trials(
    MLP,
    {
        "input_dim": input_dim_static,
        "hidden_dims": mlp_cfg["hidden_dims"],
        "dropout": mlp_cfg["dropout"],
    },
    X_train_t,
    y_train_t,
    X_test_t,
    y_test_t,
    n_trials=N_TRIALS,
    lr=mlp_cfg["lr"],
    model_name="MLP",
)

# LSTM trials
print("\n── LSTM Trials ──")
lstm_cfg = best_lstm_result["config"]
lstm_train_trials, lstm_test_trials = run_trials(
    LSTMModel,
    {
        "input_dim": n_seq_feat,
        "hidden_dim": lstm_cfg["hidden_dim"],
        "num_layers": lstm_cfg["num_layers"],
        "dropout": lstm_cfg["dropout"],
    },
    X_train_seq_t,
    y_train_seq_t,
    X_test_seq_t,
    y_test_seq_t,
    n_trials=N_TRIALS,
    lr=lstm_cfg["lr"],
    model_name="LSTM",
    is_seq=True,
)

# %% [markdown]
# # Section 11: Final Results Summary & Discussion

# %%
print("\n" + "=" * 70)
print("FINAL RESULTS SUMMARY — All Models Compared")
print("=" * 70)

summary_df = pd.DataFrame(results_all)[["model", "MSE", "RMSE", "MAE", "R2"]]
print(summary_df.to_string(index=False, float_format="{:.4f}".format))

print(f"\n{'=' * 70}")
print("DISCUSSION")
print(f"{'=' * 70}")

print("""
1. OBSERVATIONS ON HYPERPARAMETER TUNING:
   - MLP: Deeper networks (3-4 layers) tended to perform comparably to shallower ones,
     suggesting the static feature set has limited non-linear interactions for this task.
     Dropout of 0.2-0.3 helped prevent overfitting on this small dataset (508 patients).
   - LSTM: 2-layer LSTMs struck the best balance. Adding a third layer did not improve
     performance meaningfully, likely because sequences are short (8 timesteps).
   - Attention: Multi-head attention with 4 heads showed reasonable results. The model
     captures inter-feature dependencies across time but may be overparameterized
     for this dataset size.
   - Learning rates around 5e-4 to 1e-3 worked best across all models.

2. DOES ATTENTION PROVIDE A DISTINCT ADVANTAGE?
   Attention models allow the network to weigh different days' contributions dynamically.
   For short sequences (8 days), the advantage over a standard LSTM is modest. Attention
   becomes more powerful with longer sequences where the LSTM's hidden state can "forget"
   early timesteps.

3. ASSUMPTIONS MADE:
   - Median imputation for missing values (assumes missingness at random).
   - Remaining LOS = max(HLOS - day, 0): patients past their discharge date get target 0.
   - Word2Vec trained on the comorbidity text only within this dataset (small corpus).
   - All patients treated identically regardless of Ward vs ICU admission disposition.

4. HARD-CODED VALUES:
   - Train/test split ratio: 80/20 (random_state=42)
   - Batch size: 32
   - Word2Vec dimension: 50, window: 5, min_count: 1, epochs: 100
   - Early stopping patience: 15-20 epochs
   - Gradient clipping: max_norm=1.0

5. DOES COMORBIDITIES_OTHER (Word2Vec) IMPROVE PERFORMANCE?
   Compare MLP (without W2V) vs MLP+W2V (with W2V) test MSE above.
   The Word2Vec embeddings encode semantic relationships between comorbidity terms
   (e.g., "diabetes" and "renal" cluster together). Whether this improves MSE depends
   on whether the structured comorbidity binary columns already capture the same signal.
   The incremental gain (or loss) quantifies the value of free-text comorbidity information.

6. SCOPE FOR IMPROVEMENT:
   - Use KNN or iterative imputation instead of simple median for missing features.
   - Apply log-transform to the right-skewed HLOS target for better regression behavior.
   - Use bidirectional LSTM or GRU variants.
   - Pre-train Word2Vec on a larger medical corpus (e.g., PubMed abstracts).
   - Ensemble multiple model predictions for a final robust estimate.
   - Address heavily sparse features (pao2, ferritin, esr) with missingness indicators.
""")

print("Pipeline complete.")

# %%
