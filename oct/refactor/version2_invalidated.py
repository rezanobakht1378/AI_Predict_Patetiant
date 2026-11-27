raise SystemExit(
    "version2_invalidated.py is the rejected pipeline. It is not executable. "
    "Run version2.py, which calls the leakage-free pipeline."
)

# INVALIDATED PIPELINE. Do not quote this script's saved metrics as predictive performance.
# Scenario 1 operational rule, confirmed by the authors: code 7 is the Healthy class.
# Accepted BMI values are not recalculated here. Age-token feature matching in this file
# can admit a later age (the token for 6 months occurs inside 36 months). Running this
# file overwrites previous outputs. It was not rerun for the corrected manuscript.
import pandas as pd
import numpy as np
import statsmodels.api as sm
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
from sklearn.preprocessing import StandardScaler, OneHotEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import clone
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    multilabel_confusion_matrix
)
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Load the file
file_path = 'data-oct.csv'
df = pd.read_csv(file_path)

print(f"Dataset loaded successfully! Total records: {df.shape[0]}, Total columns: {df.shape[1]}")

# Basic data cleaning: handle empty strings or spaces as NaN
df = df.replace(r'^\s*$', np.nan, regex=True)

# Clean birth_order
if 'birth_order' in df.columns:
    df['birth_order'] = df['birth_order'].astype('string').str.strip().replace('', pd.NA)
    df['birth_order'] = pd.to_numeric(df['birth_order'], errors='coerce').astype('Int64')
    df.loc[~df['birth_order'].between(1, 20), 'birth_order'] = pd.NA
df = df.dropna(subset=['birth_order'])

df = df.replace('#VALUE!', pd.NA)
df = df.replace('UF', pd.NA)

bmi_raw_cols = []

age_mapping = {
    "birth": ("weight_birth_g", "height_birth_cm"),
    "6m": ("weight_6m_g", "height_6m_cm"),
    "12m": ("weight_12m_g", "height_12m_cm"),
    "18m": ("weight_18m_g", "height_18m_cm"),
    "24m": ("weight_24m_g", "height_24m_cm"),
    "36m": ("weight_36m_g", "height_36m_cm"),
    "48m": ("weight_48m_g", "height_48m_cm"),
}

for age, (weight_col, height_col) in age_mapping.items():

    if weight_col in df.columns and height_col in df.columns:

        df[weight_col] = pd.to_numeric(df[weight_col], errors='coerce')
        df[height_col] = pd.to_numeric(df[height_col], errors='coerce')

        bmi_col = f"BMI_{age}"

        df[bmi_col] = (
            (df[weight_col] / 1000)
            /
            ((df[height_col] / 100) ** 2)
        )

        # Keep plausible pediatric BMI values; discard only non-finite or
        # non-positive values rather than applying an adult-style hard cutoff.
        df.loc[~np.isfinite(df[bmi_col]) | (df[bmi_col] <= 0), bmi_col] = np.nan

        bmi_raw_cols.append(bmi_col)

# Baseline features infrastructure definitions
base_cols = ['gender', 'birth_order', 'mother_age_pregnancy', 'delivery_type', 
             'mother_underweight', 'mother_hypertension', 'abortion_history', 
             'gestational_weeks', 'gestational_diabetes', 'headcirc_birth_cm']

raw_metrics = [
    'height_birth_cm', 'weight_birth_g', 
    'height_6m_cm', 'weight_6m_g', 
    'height_12m_cm', 'weight_12m_g',
    'height_18m_cm', 'weight_18m_g',
    'height_24m_cm', 'weight_24m_g',
    'height_36m_cm', 'weight_36m_g',
    'height_48m_cm', 'weight_48m_g',
]

weight_zscore_cols = [
    "wt_birth_zscore",
    "wt_6m_zscore",
    "wt_12m_zscore",
    "wt_18m_zscore",
    "wt_24m_zscore",
    "wt_36m_zscore",
    "wt_48m_zscore",
]

height_zscore_cols = [
    "ht_birth_zscore",
    "ht_6m_zscore",
    "ht_1y_zscore",
    "ht_18m_zscore",
    "ht_24m_zscore",
    "ht_36m_zscore",
    "ht_48m_zscore",
]

zscore_cols = [
    'BMI_birth_zscore', 'ht_birth_zscore', 'wt_birth_zscore', 
    'BMI_6m_zscore', 'ht_6m_zscore', 'wt_6m_zscore', 
    'BMI_12m_zscore', 'ht_1y_zscore', 'wt_12m_zscore',
    'BMI_18m_zscore', 'ht_18m_zscore', 'wt_18m_zscore',
    'BMI_24m_zscore', 'ht_24m_zscore', 'wt_24m_zscore',
    'BMI_36m_zscore', 'ht_36m_zscore', 'wt_36m_zscore',
    'BMI_48m_zscore', 'ht_48m_zscore', 'wt_48m_zscore'
]

bmi_cols = [
    'BMI_birth_zscore', 'BMI_6m_zscore', 'BMI_12m_zscore',
    'BMI_18m_zscore', 'BMI_24m_zscore', 'BMI_36m_zscore',
    'BMI_48m_zscore'
]

headcirc_cols = [
    c for c in df.columns
    if "headcirc" in c.lower()
]

# =====================================================================
# 1. STRATEGY 1: CATEGORICAL GROWTH-STATUS CLASSIFICATION
# =====================================================================
# راهبرد اول وضعیت رشد دسته‌ای را پیش‌بینی می‌کند و منطق موجود آن عمداً حفظ شده است.
# این راهبرد با راهبرد دوم که بر پایه‌ی دلتا Z-score است، یکسان نیست.
def assign_weight_class(zscore):
    if pd.isna(zscore): return np.nan
    return 'Severe underweight' if float(zscore) <= -3 else 'Underweight' if float(zscore) <= -2 and float(zscore) > -3 else 'Normal'

def assign_height_class(zscore):
    if pd.isna(zscore): return np.nan
    return 'Severe short stature' if float(zscore) <= -3 else 'Short stature' if float(zscore) <= -2 and float(zscore) > -3 else 'Normal'

def assign_bmi_class(zscore):
    if pd.isna(zscore): return np.nan
    return 'Severe weight loss' if float(zscore) <= -3 else 'Weight loss' if float(zscore) <= -2 and float(zscore) > -3 else 'Normal'

all_milestones = {
    'Birth (Weight)': ('wt_birth_zscore', assign_weight_class),
    'Birth (Height)': ('ht_birth_zscore', assign_height_class),
    'Birth (BMI)':    ('BMI_birth_zscore', assign_bmi_class),
    '6 Months (Weight)': ('wt_6m_zscore', assign_weight_class),
    '6 Months (Height)': ('ht_6m_zscore', assign_height_class),
    '6 Months (BMI)':    ('BMI_6m_zscore', assign_bmi_class),
    '12 Months (Weight)': ('wt_12m_zscore', assign_weight_class),
    '12 Months (Height)': ('ht_1y_zscore', assign_height_class),
    '12 Months (BMI)':    ('BMI_12m_zscore', assign_bmi_class),
    '18 Months (Weight)': ('wt_18m_zscore', assign_weight_class),
    '18 Months (Height)': ('ht_18m_zscore', assign_height_class),
    '18 Months (BMI)':    ('BMI_18m_zscore', assign_bmi_class),
    '24 Months (Weight)': ('wt_24m_zscore', assign_weight_class),
    '24 Months (Height)': ('ht_24m_zscore', assign_height_class),
    '24 Months (BMI)':    ('BMI_24m_zscore', assign_bmi_class),
    '36 Months (Weight)': ('wt_36m_zscore', assign_weight_class),
    '36 Months (Height)': ('ht_36m_zscore', assign_height_class),
    '36 Months (BMI)':    ('BMI_36m_zscore', assign_bmi_class),
    '48 Months (Weight)': ('wt_48m_zscore', assign_weight_class),
    '48 Months (Height)': ('ht_48m_zscore', assign_height_class),
    '48 Months (BMI)':    ('BMI_48m_zscore', assign_bmi_class)
}

targets = {}
target_classes = [
    'Normal', 'Severe weight loss', 'Weight loss', 
    'Severe underweight', 'Underweight', 'Severe short stature', 'Short stature'
]

records = []
for label, (zscore_col, classification_func) in all_milestones.items():
    if zscore_col in df.columns:
        classified_series = df[zscore_col].apply(classification_func)
        targets[label] = classified_series
        counts = classified_series.value_counts()
        row = {'Age_Milestone_Metric': label}
        for cls in target_classes:
            row[cls] = counts.get(cls, 0)
        row['Missing_Records'] = classified_series.isna().sum()
        row['Total_Cohort'] = len(classified_series)
        records.append(row)
    else:
        targets[label] = pd.Series(index=df.index, dtype='object')

df_unified = pd.DataFrame(records)
df_unified.to_csv('unified_class_distribution.csv', index=False)

print("\n======================= UPDATED UNIFIED COHORT SHEET =======================")
print(df_unified.to_string(index=False))
print("\n[Data Export] Master counts exported cleanly to: unified_class_distribution.csv")

# =====================================================================
# 1. SCENARIOS DEFINITIONS
# =====================================================================
scenarios = {
    "S1_All_Data": base_cols + raw_metrics + zscore_cols,
    "S2_No_Zscores": base_cols + raw_metrics,
    "S3_No_Base_Data": raw_metrics + zscore_cols,
    "S4_Zscore_Only": zscore_cols,
    "S5_Base_Only": base_cols,
    "S6_Raw_Only": raw_metrics,
    "S7_Anthropometric_Only": raw_metrics + bmi_raw_cols + headcirc_cols,
    "WHO_Growth_Indices": bmi_cols + height_zscore_cols + weight_zscore_cols
}

# =====================================================================
# 2. PREPROCESSING PIPELINE FACTORY
# =====================================================================
def get_processor(feature_list, impute=True, scale=True):
    num_features = [c for c in feature_list if c not in ['gender', 'delivery_type']]
    cat_features = [c for c in feature_list if c in ['gender', 'delivery_type']]
    
    transformers = []
    if num_features:
        steps = []
        if impute:
            steps.append(('imputer', SimpleImputer(strategy='median')))
        if scale:
            steps.append(('scaler', StandardScaler()))
        if steps:
            transformers.append(('num', Pipeline(steps), num_features))
        else:
            transformers.append(('num', 'passthrough', num_features))
    if cat_features:
        cat_steps = []
        if impute:
            cat_steps.append(('imputer', SimpleImputer(strategy='most_frequent')))
        cat_steps.append(('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)))
        transformers.append(('cat', Pipeline(cat_steps), cat_features))
        
    return ColumnTransformer(transformers=transformers)


def compute_multiclass_specificity(conf_mat):
    n_classes = conf_mat.shape[0]
    specificities = []
    for i in range(n_classes):
        tp = conf_mat[i, i]
        fn = conf_mat[i, :].sum() - tp
        fp = conf_mat[:, i].sum() - tp
        tn = conf_mat.sum() - (tp + fp + fn)
        denom = tn + fp
        specificities.append(tn / denom if denom != 0 else np.nan)
    return np.nanmean(specificities) if specificities else np.nan


def remove_near_zero_variance_features(X, freq_cutoff=0.99):
    if X.shape[1] == 0:
        return X
    low_variance_cols = []
    for col in X.columns:
        top_freq = X[col].value_counts(normalize=True, dropna=False).iloc[0]
        if top_freq >= freq_cutoff:
            low_variance_cols.append(col)
    return X.drop(columns=low_variance_cols)


def get_roc_auc_score(pipeline, X, y_true):
    y_score = None
    if hasattr(pipeline.named_steps['classifier'], 'predict_proba'):
        try:
            y_score = pipeline.predict_proba(X)
        except Exception:
            y_score = None
    if y_score is None and hasattr(pipeline.named_steps['classifier'], 'decision_function'):
        try:
            y_score = pipeline.decision_function(X)
        except Exception:
            y_score = None

    if y_score is None:
        return np.nan

    n_classes = len(np.unique(y_true))
    if n_classes == 2:
        if y_score.ndim > 1 and y_score.shape[1] > 1:
            return roc_auc_score(y_true, y_score[:, 1])
        return roc_auc_score(y_true, y_score)
    return roc_auc_score(y_true, y_score, average='macro', multi_class='ovr')


def make_strategy_1_sampler(y_train):
    """Create a train-only sampler with a valid SMOTE neighborhood."""
    class_counts = y_train.value_counts()
    if len(class_counts) < 2:
        return RandomOverSampler(random_state=42)
    min_class_count = int(class_counts.min())
    if min_class_count <= 5:
        return RandomOverSampler(random_state=42)
    k_neighbors = max(1, min(5, min_class_count - 1))
    return SMOTE(random_state=42, k_neighbors=k_neighbors)


def save_strategy_1_roc_outputs(pipeline, X_test, y_test, current_age,
                                target_key, model_name):
    """Save ROC data for this exact model/transition evaluation."""
    os.makedirs("roc_data", exist_ok=True)
    os.makedirs("roc_plots", exist_ok=True)
    if not hasattr(pipeline, "predict_proba"):
        return
    try:
        y_probs = pipeline.predict_proba(X_test)
    except Exception:
        return

    classes = np.asarray(pipeline.classes_)
    y_binary = label_binarize(y_test, classes=classes)
    if len(classes) == 2 and y_binary.shape[1] == 1:
        y_binary = np.column_stack([1 - y_binary[:, 0], y_binary[:, 0]])

    auc_rows = []
    for class_index in range(y_binary.shape[1]):
        if len(np.unique(y_binary[:, class_index])) < 2:
            continue
        fpr, tpr, thresholds = roc_curve(
            y_binary[:, class_index], y_probs[:, class_index])
        class_auc = roc_auc_score(
            y_binary[:, class_index], y_probs[:, class_index])
        class_label = classes[class_index]
        stem = f"{current_age}_{target_key}_{model_name}_class_{class_label}"
        pd.DataFrame({
            "Threshold": thresholds,
            "False Positive Rate": fpr,
            "True Positive Rate": tpr,
        }).to_csv(os.path.join("roc_data", f"{stem}.csv"), index=False)
        plt.figure(figsize=(6, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {class_auc:.3f}")
        plt.plot([0, 1], [0, 1], "--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{model_name}\n{target_key}\nClass {class_label}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join("roc_plots", f"{stem}.png"), dpi=300)
        plt.close()
        auc_rows.append({"Class": class_label, "AUC": class_auc})

    pd.DataFrame(auc_rows).to_csv(
        os.path.join("roc_data", f"{current_age}_{target_key}_{model_name}_AUC_summary.csv"),
        index=False,
    )

# =====================================================================
# 3. MULTI-CLASS CLASSIFICATION MODELS DICTIONARY
# =====================================================================
models = {
    'Multinomial_Logistic': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'XGBoost_Classifier': XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.05, eval_metric='mlogloss', random_state=42),
    'Support_Vector_Classifier': SVC(kernel='rbf', C=10.0, probability=True, decision_function_shape='ovr', random_state=42, class_weight='balanced'),
    'Neural_Network_MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    'RandomForestClassifier': RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1, class_weight='balanced'),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}

# =====================================================================
# 4. CHRONOLOGICAL ROLLING PREDICTION PIPELINE LOOP
# =====================================================================
age_transitions = [
    {'current_age': 'Birth',     'next_age': '6 Months'},
    {'current_age': '6 Months',  'next_age': '12 Months'},
    {'current_age': '12 Months', 'next_age': '18 Months'},
    {'current_age': '18 Months', 'next_age': '24 Months'},
    {'current_age': '24 Months', 'next_age': '36 Months'},
    {'current_age': '36 Months', 'next_age': '48 Months'}
]

history_map = {
    "Birth": ["birth"],

    "6 Months": [
        "birth",
        "6m"
    ],

    "12 Months": [
        "birth",
        "6m",
        "12m"
    ],

    "18 Months": [
        "birth",
        "6m",
        "12m",
        "18m"
    ],

    "24 Months": [
        "birth",
        "6m",
        "12m",
        "18m",
        "24m"
    ],

    "36 Months": [
        "birth",
        "6m",
        "12m",
        "18m",
        "24m",
        "36m"
    ],

    "48 Months": [
        "birth",
        "6m",
        "12m",
        "18m",
        "24m",
        "36m",
        "48m"
    ]
}

metrics = ['Weight', 'Height', 'BMI']
results_master = []
label_accuracy_results = []

for transition in age_transitions:
    current_age = transition['current_age']
    next_age = transition['next_age']
    
    for metric in metrics:
        target_key = f"{next_age} ({metric})"
        if target_key not in targets:
            continue
            
        y_vector = targets[target_key]
        valid_mask = y_vector.dropna().index
        
        df_valid = df.loc[valid_mask]
        y_valid_labels = y_vector.loc[valid_mask].astype('category')
        label_names = list(y_valid_labels.cat.categories)
        y_valid = y_valid_labels.cat.codes
        
        for sc_name, feature_space in scenarios.items():
            # current_features = [
            #     f for f in feature_space 
            #     if current_age.split()[0].lower() in f.lower() or ('birth' in current_age.lower() and 'birth' in f.lower())
            # ]

            allowed_ages = history_map[current_age]
            current_features = [
                f
                for f in feature_space
                if any(age in f.lower() for age in allowed_ages) and f in df_valid.columns
            ]
            
            if not current_features:
                continue
                
            X_space = df_valid[current_features]
            if X_space.shape[1] == 0 or len(X_space) < 10:
                continue
            
            # --- ROBUST STRATIFICATION CHECK TO PREVENT CRASHES ---
            # Classes must have at least 2 instances to allow stratification.
            can_stratify = (y_valid.nunique() > 1) and (y_valid.value_counts().min() >= 2)
            
            X_train, X_test, y_train, y_test = train_test_split(
                X_space, y_valid, test_size=0.2, random_state=42, 
                stratify=y_valid if can_stratify else None
            )

            original_train_label_counts = y_train.value_counts().to_dict()
            os.makedirs("confusion_matrices", exist_ok=True)
            for model_name, model in models.items():
                needs_scaling = model_name in ['Multinomial_Logistic', 'Support_Vector_Classifier', 'Neural_Network_MLP']
                preprocessor = get_processor(
                    current_features, impute=True, scale=needs_scaling)
                sampler = make_strategy_1_sampler(y_train)
                pipeline_steps = [
                    ('preprocessor', preprocessor),
                    ('sampler', sampler),
                ]
                pipeline_steps.append(('classifier', clone(model)))
                pipeline = ImbPipeline(pipeline_steps)
                try:
                    pipeline.fit(X_train, y_train)
                except (ValueError, np.linalg.LinAlgError):
                    # SMOTE can be undefined for tiny classes; keep the
                    # sampler inside the pipeline and fall back to ROS.
                    pipeline_steps[1] = ('sampler', RandomOverSampler(random_state=42))
                    pipeline = ImbPipeline(pipeline_steps)
                    pipeline.fit(X_train, y_train)
                predictions = pipeline.predict(X_test)
                probs = None
                if hasattr(pipeline, 'predict_proba'):
                    try:
                        probs = pipeline.predict_proba(X_test)
                    except Exception:
                        probs = None

                fitted_sampler = pipeline.named_steps['sampler']
                sampled_labels = getattr(fitted_sampler, 'y_resampled_', y_train)
                sampled_train_counts = sampled_labels.value_counts().to_dict()

                class_codes = np.arange(len(label_names))
                cm = confusion_matrix(y_test, predictions, labels=class_codes)
                cm_df = pd.DataFrame(cm)
                cm_df.to_csv(
                    f"confusion_matrices/confusion_{current_age}_{target_key}_{model_name}.csv",
                    index=False
                )

                save_strategy_1_roc_outputs(
                    pipeline, X_test, y_test, current_age, target_key, model_name)

                for class_code, label_name in enumerate(label_names):
                    label_test_count = int((y_test == class_code).sum())
                    correct_predictions = int(
                        ((y_test == class_code) & (predictions == class_code)).sum()
                    )
                    label_accuracy_results.append({
                        "Predictor_Age": current_age,
                        "Predicted_Target": target_key,
                        "Scenario": sc_name,
                        "Model": model_name,
                        "Label": label_name,
                        "Total_Label_Count": int((y_valid == class_code).sum()),
                        "Train_Label_Count": int(original_train_label_counts.get(class_code, 0)),
                        "Oversampled_Train_Label_Count": sampled_train_counts.get(class_code, 0),
                        "Test_Label_Count": label_test_count,
                        "Correct_Predictions": correct_predictions,
                        "Label_Accuracy": round(
                            correct_predictions / label_test_count,
                            4
                        ) if label_test_count else np.nan,
                    })

                auc = get_roc_auc_score(pipeline, X_test, y_test)
                acc = accuracy_score(y_test, predictions)
                prec = precision_score(y_test, predictions, average='macro', zero_division=0)
                rec = recall_score(y_test, predictions, average='macro', zero_division=0)
                f1 = f1_score(y_test, predictions, average='macro', zero_division=0)
                balanced_acc = balanced_accuracy_score(y_test,predictions)
                mcc = matthews_corrcoef(y_test,predictions)
                mcm = multilabel_confusion_matrix(y_test,predictions)

                specificities = []

                for mat in mcm:

                    tn = mat[0,0]
                    fp = mat[0,1]

                    if (tn + fp) == 0:
                        specificities.append(np.nan)
                    else:
                        specificities.append(tn / (tn + fp))

                specificity = np.nanmean(specificities) if specificities else np.nan

                macro_auc = np.nan
                weighted_auc = np.nan
                if probs is not None:
                    try:
                        macro_auc = roc_auc_score(
                            y_test,
                            probs,
                            average="macro",
                            multi_class="ovr"
                        )
                    except Exception:
                        macro_auc = np.nan

                    try:
                        weighted_auc = roc_auc_score(
                            y_test,
                            probs,
                            average="weighted",
                            multi_class="ovr"
                        )
                    except Exception:
                        weighted_auc = np.nan

                results_master.append({

                "Predictor_Age": current_age,
                "Predicted_Target": target_key,
                "Scenario": sc_name,
                "Model": model_name,

                "Features_count": len(current_features),
                "Features": current_features,

                "Accuracy": round(acc,4),

                "Balanced_Accuracy": round(
                    balanced_acc,
                    4
                ),

                "Precision": round(
                    prec,
                    4
                ),

                "Recall": round(
                    rec,
                    4
                ),

                "Specificity": round(
                    specificity,
                    4
                ),

                "F1": round(
                    f1,
                    4
                ),

                "MCC": round(
                    mcc,
                    4
                ),

                "ROC_AUC": round(
                    auc,
                    4
                ),
                "Macro_ROC_AUC": round(macro_auc, 4),
                "Weighted_ROC_AUC": round(weighted_auc, 4),
            })

df_performance = pd.DataFrame(results_master)
df_performance.to_csv('chronological_predictive_performance.csv', index=False)
pd.DataFrame(label_accuracy_results).to_csv(
    'chronological_label_accuracy.csv',
    index=False
)

print("Time-series evaluation complete. Performance matrix generated sequentially.")

# =====================================================================
# 5. DATA PREPARATION UTILITY FOR STATSMODELS (Robust Column Check)
# =====================================================================
def prepare_scenario_matrix(df, feature_list, target):
    valid_features = [c for c in feature_list if c in df.columns]
    X = df[valid_features].copy()
    y = target.copy()

    mask = ~y.isna()
    X = X.loc[mask]
    y = y.loc[mask]

    # Remove near-zero-variance features before feature selection
    X = remove_near_zero_variance_features(X)

    return X, y

# =====================================================================
# 6. MULTINOMIAL FORWARD STEPWISE SELECTOR (Using MNLogit AIC / BIC)
# =====================================================================
def forward_stepwise_selection_mnlogit(X, y, criterion="aic"):
    current_features = ["const"]
    remaining_features = [c for c in X.columns if c != "const"]

    try:
        base_model = sm.MNLogit(y, X[current_features]).fit(
            disp=0, method="lbfgs", maxiter=200)
        best_score = base_model.aic if criterion == "aic" else base_model.bic
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return []

    while remaining_features:
        scores = []

        for candidate in remaining_features:
            test_features = current_features + [candidate]

            try:
                model = sm.MNLogit(y, X[test_features]).fit(
                    disp=0, method="lbfgs", maxiter=200)
                score = model.aic if criterion == "aic" else model.bic
                scores.append((score, candidate))
            except Exception:
                continue

        if not scores:
            break

        scores.sort(key=lambda x: x[0])
        candidate_score, candidate = scores[0]

        if candidate_score < best_score:
            current_features.append(candidate)
            remaining_features.remove(candidate)
            best_score = candidate_score
        else:
            break

    return [f for f in current_features if f != "const"]

# =====================================================================
# 7. CHRONOLOGICAL MULTINOMIAL FEATURE SELECTION & CORRELATION PIPELINE
# =====================================================================
print("\n--- Starting Chronological AIC vs BIC Feature Selection & Correlation Pipeline ---")

metrics = ['Weight', 'Height', 'BMI']
feature_selection_summary = []
optimized_spaces = {}

# Make a directory to keep charts organized if desired
os.makedirs('correlation_plots', exist_ok=True)

for transition in age_transitions:
    current_age = transition['current_age']
    next_age = transition['next_age']
    
    print(f"\n=====================================================================")
    print(f"WINDOW: Evaluating {current_age} Features -> Predicting {next_age} Targets")
    print(f"=====================================================================")
    
    for metric in metrics:
        target_key = f"{next_age} ({metric})"
        
        # Verify if target column maps correctly in our registry
        if target_key not in targets or targets[target_key].empty:
            continue
            
        y_vector = targets[target_key]
        valid_mask = y_vector.dropna().index
        
        # Target vectors for statsmodels must match the subset records
        df_valid = df.loc[valid_mask]
        y_valid = y_vector.loc[valid_mask].astype('category').cat.codes
        
        # We need at least 2 distinct classes to fit an MNLogit model
        if y_valid.nunique() < 2:
            print(f" -> Target {target_key}: Skipped (Less than 2 unique classes present).")
            continue
            
        for sc_name, feature_space in scenarios.items():
            # Filter feature space strictly down to the predictor age context
            # current_features = [
            #     f for f in feature_space 
            #     if current_age.split()[0].lower() in f.lower() or ('birth' in current_age.lower() and 'birth' in f.lower())
            # ]
            
            allowed_ages = history_map[current_age]
            current_features = [
                f
                for f in feature_space
                if any(age in f.lower() for age in allowed_ages)
            ]
            
            # Keep only features present in the raw dataframe index
            valid_features = [f for f in current_features if f in df_valid.columns]
            
            if not valid_features or len(df_valid) < 10:
                continue
                
            # Create cleaner file name strings
            safe_name = f"{current_age.replace(' ', '')}_to_{next_age.replace(' ', '')}_{metric}_{sc_name}"
            
            try:
                # 1. Prepare Feature Space & Handle Imputation/Encoding
                X_processed, y_processed = prepare_scenario_matrix(
                    df_valid,
                    valid_features,
                    y_valid
                )

                X_processed = X_processed.drop(columns=["const"], errors="ignore")

                can_stratify = (
                    y_processed.nunique() > 1 and
                    y_processed.value_counts().min() >= 2
                )

                X_train_fs, X_test_fs, y_train_fs, y_test_fs = train_test_split(
                    X_processed,
                    y_processed,
                    test_size=0.2,
                    random_state=42,
                    stratify=y_processed if can_stratify else None
                )

                # ============================================================
                # Train/test split before preprocessing for feature selection
                # ============================================================
                numeric_cols = X_train_fs.select_dtypes(include=[np.number]).columns.tolist()
                cat_cols = [c for c in X_train_fs.columns if c not in numeric_cols]

                if numeric_cols:
                    num_imputer = SimpleImputer(strategy='median')
                    X_train_fs[numeric_cols] = num_imputer.fit_transform(X_train_fs[numeric_cols])
                    X_test_fs[numeric_cols] = num_imputer.transform(X_test_fs[numeric_cols])

                if cat_cols:
                    cat_imputer = SimpleImputer(strategy='most_frequent')
                    X_train_fs[cat_cols] = cat_imputer.fit_transform(X_train_fs[cat_cols])
                    X_test_fs[cat_cols] = cat_imputer.transform(X_test_fs[cat_cols])

                    X_train_fs = pd.get_dummies(X_train_fs, columns=cat_cols, drop_first=True)
                    X_test_fs = pd.get_dummies(X_test_fs, columns=cat_cols, drop_first=True)
                    X_test_fs = X_test_fs.reindex(columns=X_train_fs.columns, fill_value=0)

                # Remove near-zero variance features using training data only
                if X_train_fs.shape[1] > 0:
                    selector = VarianceThreshold(threshold=0.0)
                    X_train_fs = pd.DataFrame(
                        selector.fit_transform(X_train_fs),
                        columns=[col for col, keep in zip(X_train_fs.columns, selector.get_support()) if keep],
                        index=X_train_fs.index
                    )
                    X_test_fs = pd.DataFrame(
                        selector.transform(X_test_fs),
                        columns=X_train_fs.columns,
                        index=X_test_fs.index
                    )

                # Add constant ONLY for statsmodels
                X_train_sm = sm.add_constant(X_train_fs, has_constant="add")

                # ============================================================
                # FEATURE SELECTION ON TRAIN ONLY
                # ============================================================

                aic_features = forward_stepwise_selection_mnlogit(
                    X_train_sm,
                    y_train_fs,
                    criterion="aic"
                )

                bic_features = forward_stepwise_selection_mnlogit(
                    X_train_sm,
                    y_train_fs,
                    criterion="bic"
                )

                # remove const for sklearn models
                aic_features = [f for f in aic_features if f != "const"]
                bic_features = [f for f in bic_features if f != "const"]

                plot_features = aic_features if len(aic_features) > 1 else bic_features

                if len(plot_features) >= 2:

                    corr = X_train_fs[plot_features].corr()

                    plt.figure(figsize=(12,10))

                    sns.heatmap(
                        corr,
                        cmap="coolwarm",
                        center=0,
                        square=True,
                        annot=False,
                        linewidths=.5
                    )

                    plt.title(
                        f"{safe_name}\n{len(plot_features)} Selected Features"
                    )

                    plt.tight_layout()

                    plt.savefig(
                        os.path.join(
                            "correlation_plots",
                            f"{safe_name}.png"
                        ),
                        dpi=300
                    )

                    plt.close()
                # ============================================================
                # SAVE OPTIMIZED FEATURE SPACES
                # ============================================================

                optimized_spaces[safe_name] = {
                    "aic_selected": aic_features,
                    "bic_selected": bic_features,
                    "X_train": X_train_fs,
                    "X_test": X_test_fs,
                    "y_train": y_train_fs,
                    "y_test": y_test_fs
                }

                feature_selection_summary.append({
                    "Predictor_Age": current_age,
                    "Target_Age_Metric": target_key,
                    "Scenario": sc_name,
                    "Total_Available_Features": X_train_fs.shape[1],
                    "AIC_Selected_Count": len(aic_features),
                    "BIC_Selected_Count": len(bic_features),
                    "AIC_Features": ", ".join(aic_features),
                    "BIC_Features": ", ".join(bic_features)
                })

                print(f"   -> Available Features: {X_train_fs.shape[1]}")
                print(f"   -> AIC Selected ({len(aic_features)}): {aic_features}")
                print(f"   -> BIC Selected ({len(bic_features)}): {bic_features}")
                
            except Exception as e:
                print(f"   -> Error processing {safe_name}: {str(e)}")
                continue

# Write final master summary tracking matrix out to disk
df_summary = pd.DataFrame(feature_selection_summary)
df_summary.to_csv('chronological_feature_selection_summary.csv', index=False)

print("\n=====================================================================")
print("Pipeline complete! All localized correlation sheets, visual heatmaps,")
print("and optimization metrics are securely stored in 'correlation_plots/'")
print("Master optimization logs: chronological_feature_selection_summary.csv")
print("=====================================================================")

# =====================================================================
# 8. TRAIN FINAL CLASSIFIERS ON MATHEMATICALLY VERIFIED COLUMNS
# =====================================================================
print("\n--- Training Final Classifiers on Mathematically Verified Columns Only ---")

final_results_report = []

# Iterating over the dynamically constructed chronological spaces
for running_key, verified_data_pkg in optimized_spaces.items():
    # Parse metadata from the key string for downstream reporting
    # Expected format: "Birth_to_6Months_Weight_S1_S5_All_Data"
    parts = running_key.split('_')
    if len(parts) >= 4:
        predictor_age = parts[0]
        target_age = parts[2]
        metric_name = parts[3]
        scenario_name = "_".join(parts[4:]) if len(parts) > 4 else "Base"
    else:
        predictor_age, target_age, metric_name, scenario_name = running_key, "Unknown", "Unknown", "Unknown"

    X_train_base = verified_data_pkg["X_train"]
    X_test_base = verified_data_pkg["X_test"]

    y_train_final = verified_data_pkg["y_train"]
    y_test_final = verified_data_pkg["y_test"]
    
    feature_reduction_spaces = {
        "Full_Feature_Space": list(X_train_base.columns),
        "AIC_Optimized_Space": verified_data_pkg["aic_selected"],
        "BIC_Optimized_Space": verified_data_pkg["bic_selected"]
    }


    for space_name, selected_features in feature_reduction_spaces.items():
        if len(selected_features) == 0:
            continue 
            
        X_train_final = X_train_base[selected_features].copy()
        X_test_final = X_test_base[selected_features].copy()
        
        # Ensure we have instances of classes in both validation splits
        if len(np.unique(y_train_final)) < 2 or len(np.unique(y_test_final)) < 2:
            continue

        for model_name, model_instance in models.items():
            try:
                needs_scaling = model_name in ['Multinomial_Logistic', 'Support_Vector_Classifier', 'Neural_Network_MLP']
                final_sampler = (
                    make_strategy_1_sampler(y_train_final)
                )
                final_steps = [
                    ('preprocessor', get_processor(
                        selected_features, impute=True, scale=needs_scaling)),
                    ('sampler', final_sampler),
                ]
                final_steps.append(('classifier', clone(model_instance)))
                final_pipeline = ImbPipeline(final_steps)

                try:
                    final_pipeline.fit(X_train_final, y_train_final)
                except (ValueError, np.linalg.LinAlgError):
                    final_steps[1] = ('sampler', RandomOverSampler(random_state=42))
                    final_pipeline = ImbPipeline(final_steps)
                    final_pipeline.fit(X_train_final, y_train_final)
                predictions = final_pipeline.predict(X_test_final)
                conf_mat = confusion_matrix(y_test_final, predictions)
                acc = accuracy_score(y_test_final, predictions)
                prec = precision_score(y_test_final, predictions, average='macro', zero_division=0)
                rec = recall_score(y_test_final, predictions, average='macro', zero_division=0)
                f1 = f1_score(y_test_final, predictions, average='macro', zero_division=0)
                balanced_acc = balanced_accuracy_score(y_test_final, predictions)
                specificity = compute_multiclass_specificity(conf_mat)
                mcc = matthews_corrcoef(y_test_final, predictions)

                probs = None
                if hasattr(final_pipeline, 'predict_proba'):
                    try:
                        probs = final_pipeline.predict_proba(X_test_final)
                    except Exception:
                        probs = None

                auc = get_roc_auc_score(final_pipeline, X_test_final, y_test_final)
                macro_auc = np.nan
                weighted_auc = np.nan
                if probs is not None:
                    try:
                        macro_auc = roc_auc_score(y_test_final, probs, average='macro', multi_class='ovr')
                        weighted_auc = roc_auc_score(y_test_final, probs, average='weighted', multi_class='ovr')
                    except Exception:
                        macro_auc = np.nan
                        weighted_auc = np.nan

                final_results_report.append({
                    "Transition_Key": running_key,
                    "Predictor_Age": predictor_age,
                    "Target_Age": target_age,
                    "Metric": metric_name,
                    "Scenario": scenario_name,
                    "Feature_Space": space_name,
                    "Feature_Count": len(selected_features),
                    "Model": model_name,
                    "Accuracy": round(acc, 4),
                    "Precision": round(prec, 4),
                    "Recall": round(rec, 4),
                    "F1_Score": round(f1, 4),
                    "Sensitivity": round(rec, 4),
                    "Specificity": round(specificity, 4),
                    "Balanced_Accuracy": round(balanced_acc, 4),
                    "MCC": round(mcc, 4),
                    "ROC_AUC": round(auc, 4) if not np.isnan(auc) else None,
                    "Macro_ROC_AUC": round(macro_auc, 4) if not np.isnan(macro_auc) else None,
                    "Weighted_ROC_AUC": round(weighted_auc, 4) if not np.isnan(weighted_auc) else None,
                    "Confusion_Matrix": np.array2string(conf_mat, separator=',')
                })
            except Exception as e:
                print(f" -> Execution error on {model_name} with {space_name} space: {str(e)}")
                continue

# =====================================================================
# 9. COMPREHENSIVE METHODS COMPARISON, PLOTS & EXPORT
# =====================================================================
if final_results_report:
    df_final_comparison = pd.DataFrame(final_results_report)
    df_final_comparison.to_csv('feature_reduction_performance.csv', index=False)

    summary_metrics = [
        "Accuracy", "F1_Score", "Precision", "Recall", "Specificity",
        "Balanced_Accuracy", "MCC", "ROC_AUC"
    ]
    summary_metrics = [
        metric for metric in summary_metrics
        if metric in df_final_comparison.columns
    ]
    summary_table = (
        df_final_comparison.groupby(["Model", "Feature_Space"], as_index=False)[summary_metrics]
        .mean(numeric_only=True)
    )
    summary_table.to_csv('master_methods_comparison_summary.csv', index=False)

    print("\n======================= MASTER METHODS COMPARISON SUMMARY =======================")
    print(summary_table.to_string(index=False))

    os.makedirs("comparison_plots", exist_ok=True)
    plot_data = df_final_comparison.copy()
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=plot_data, x="Model", y="F1_Score", hue="Feature_Space",
        errorbar=None)
    plt.xticks(rotation=25, ha="right")
    plt.title("F1-Score by Classifier and Feature Space")
    plt.ylabel("Mean F1-Score")
    plt.tight_layout()
    plt.savefig("comparison_plots/f1_score_comparison.png", dpi=300)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=plot_data, x="Model", y="ROC_AUC", hue="Feature_Space",
        errorbar=None)
    plt.xticks(rotation=25, ha="right")
    plt.title("ROC-AUC by Classifier and Feature Space")
    plt.ylabel("Mean ROC-AUC")
    plt.tight_layout()
    plt.savefig("comparison_plots/roc_auc_comparison.png", dpi=300)
    plt.close()

    print("\n[Data Export] Comparison tables and plots saved.")
else:
    print("\n[Execution Warning] No classifiers could be trained. Check target distributions.")

# =====================================================================
# STRATEGY 2: GROWTH-CHANNEL CHANGE FROM DELTA Z-SCORES
# =====================================================================
# This section is intentionally independent of Strategy 1. It predicts the
# numerical next-transition delta and derives channel-change labels only for
# secondary evaluation; categorical nutritional labels are never targets here.
# این بخش مستقل از راهبرد اول است و فقط تغییر عددی Z-score را پیش‌بینی می‌کند.
# برچسب تغییر کانال تنها از شرط قدرمطلق دلتا بزرگ‌تر یا مساوی ۰٫۶۷ ساخته می‌شود.
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    explained_variance_score,
    precision_score as binary_precision_score,
    recall_score as binary_recall_score,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

Z_SCORE_CHANGE_THRESHOLD = 0.67
STRATEGY_2_RANDOM_STATE = 42
STRATEGY_2_OUTPUT_DIR = os.path.join("results", "strategy_2")


def _first_available_column(frame, candidates):
    """Return the first dataset column present in candidates."""
    return next((column for column in candidates if column in frame.columns), None)


def _strategy_2_zscore_columns(frame):
    """Map each recorded age to its available height, weight and BMI Z-score."""
    aliases = {
        "Height": {
            "Birth": ["ht_birth_zscore"], "6 Months": ["ht_6m_zscore"],
            "12 Months": ["ht_1y_zscore", "ht_12m_zscore_Imputation"],
            "18 Months": ["ht_18m_zscore"], "24 Months": ["ht_24m_zscore"],
            "36 Months": ["ht_36m_zscore", "ht_36m_zscore_Imputation"],
            "48 Months": ["ht_48m_zscore", "ht_48m_zscore_Imputation"]},
        "Weight": {
            "Birth": ["wt_birth_zscore"], "6 Months": ["wt_6m_zscore"],
            "12 Months": ["wt_12m_zscore"], "18 Months": ["wt_18m_zscore"],
            "24 Months": ["wt_24m_zscore"],
            "36 Months": ["wt_36m_zscore", "wt_3y_zscore", "wt_36m_zscore_Imputation"],
            "48 Months": ["wt_48m_zscore", "wt_4y_zscore", "wt_48m_zscore_Imputation"]},
        "BMI": {
            "Birth": ["BMI_birth_zscore"], "6 Months": ["BMI_6m_zscore"],
            "12 Months": ["BMI_12m_zscore"], "18 Months": ["BMI_18m_zscore"],
            "24 Months": ["BMI_24m_zscore"], "36 Months": ["BMI_36m_zscore"],
            "48 Months": ["BMI_48m_zscore", "BMI_4y_zscore", "BMI_48m_zscore_Imputation"]}}
    return {
        metric: {age: _first_available_column(frame, candidates)
                 for age, candidates in age_map.items()}
        for metric, age_map in aliases.items()
    }


def _strategy_2_create_deltas(frame, zscore_map):
    """Create only observed, explicit transition deltas for each child."""
    # دلتا فقط بین دو اندازه‌گیری متوالی موجود محاسبه می‌شود؛ داده‌ی آینده پر نمی‌شود.
    result = frame.copy()
    delta_columns = {metric: {} for metric in zscore_map}
    for transition in age_transitions:
        current_age = transition["current_age"]
        next_age = transition["next_age"]
        for metric, age_columns in zscore_map.items():
            current_column = age_columns.get(current_age)
            next_column = age_columns.get(next_age)
            delta_column = f"delta_z_{metric.lower()}_{next_age.replace(' ', '_').lower()}"
            if current_column and next_column:
                result[delta_column] = (
                    pd.to_numeric(result[next_column], errors="coerce")
                    - pd.to_numeric(result[current_column], errors="coerce")
                )
            else:
                result[delta_column] = np.nan
            delta_columns[metric][next_age] = delta_column
    return result, delta_columns


def _strategy_2_feature_candidates(current_age, frame, zscore_map, delta_columns):
    """Return predictors known by current_age, excluding future measurements."""
    allowed_ages = history_map[current_age]
    age_tokens = tuple(age.lower() for age in allowed_ages)
    current_transition_index = next(
        (index for index, item in enumerate(age_transitions)
         if item["current_age"] == current_age), len(age_transitions))
    available_delta_ages = {
        item["next_age"] for item in age_transitions[:current_transition_index]
    }
    candidates = [column for column in base_cols if column in frame.columns]
    for column in list(raw_metrics) + list(zscore_cols):
        if column in frame.columns and any(token in column.lower() for token in age_tokens):
            candidates.append(column)
    for metric_deltas in delta_columns.values():
        for transition_age, column in metric_deltas.items():
            if transition_age in available_delta_ages and column in frame.columns:
                candidates.append(column)
    return list(dict.fromkeys(candidates))


def _strategy_2_prepare_features(frame, columns):
    """Impute and encode predictors using a train-fitted transformation."""
    numeric_columns = [c for c in columns if c not in ["gender", "delivery_type"]]
    categorical_columns = [c for c in columns if c in ["gender", "delivery_type"]]
    transformers = []
    if numeric_columns:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())]), numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical_columns))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _strategy_2_forward_selection(X_train, y_train, criterion):
    """Greedy OLS selection on training data, using AIC or BIC only."""
    # انتخاب ویژگی با رگرسیون آماری OLS و فقط روی بخش آموزش انجام می‌شود.
    if X_train.shape[1] == 0:
        return [], np.nan
    remaining = list(X_train.columns)
    selected = []

    def score(features):
        design = sm.add_constant(X_train[features], has_constant="add")
        fitted = sm.OLS(y_train, design).fit()
        return fitted.aic if criterion == "AIC" else fitted.bic

    try:
        best_score = score([])
    except Exception:
        return [], np.nan
    while remaining:
        trial_scores = []
        for candidate in remaining:
            try:
                trial_scores.append((score(selected + [candidate]), candidate))
            except Exception:
                continue
        if not trial_scores:
            break
        candidate_score, candidate = min(trial_scores, key=lambda item: item[0])
        if candidate_score < best_score - 1e-9:
            selected.append(candidate)
            remaining.remove(candidate)
            best_score = candidate_score
        else:
            break
    return selected, best_score


def _strategy_2_regression_metrics(y_true, predictions):
    errors = np.asarray(y_true) - np.asarray(predictions)
    nonzero = np.abs(y_true) > 1e-8
    mape = np.mean(np.abs(errors[nonzero] / y_true[nonzero])) * 100 if nonzero.any() else np.nan
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "MSE": mean_squared_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions) if len(np.unique(y_true)) > 1 else np.nan,
        "MAPE": mape,
        "Median_Absolute_Error": median_absolute_error(y_true, predictions),
        "Explained_Variance": explained_variance_score(y_true, predictions),
    }


def _strategy_2_channel_probabilities(X_train, X_test, y_train):
    """Estimate channel-change probabilities with a dedicated classifier."""
    train_change = (np.abs(np.asarray(y_train)) >= Z_SCORE_CHANGE_THRESHOLD).astype(int)
    if len(np.unique(train_change)) < 2:
        return None
    classifier = LogisticRegression(max_iter=1000, random_state=STRATEGY_2_RANDOM_STATE)
    classifier.fit(X_train, train_change)
    return classifier.predict_proba(X_test)[:, 1]


def _strategy_2_channel_metrics(y_true, predictions, channel_probabilities=None):
    # هدف پیوسته به‌صورت جداگانه به تشخیص دودویی تغییر کانال تبدیل می‌شود.
    actual = (np.abs(y_true) >= Z_SCORE_CHANGE_THRESHOLD).astype(int)
    predicted = (np.abs(predictions) >= Z_SCORE_CHANGE_THRESHOLD).astype(int)
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / (tn + fp) if tn + fp else np.nan
    scores = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": binary_precision_score(actual, predicted, zero_division=0),
        "Recall": binary_recall_score(actual, predicted, zero_division=0),
        "Specificity": specificity,
        "F1": f1_score(actual, predicted, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(actual, predicted),
        "MCC": matthews_corrcoef(actual, predicted) if len(np.unique(predicted)) > 1 else 0.0,
        "Confusion_Matrix": np.array2string(matrix, separator=",")}
    scores["ROC_AUC"] = (
        roc_auc_score(actual, channel_probabilities)
        if channel_probabilities is not None and len(np.unique(actual)) > 1
        else np.nan
    )
    return scores


def _strategy_2_model_definitions():
    return {
        "Linear_Regression": LinearRegression(),
        "Random_Forest_Regression": RandomForestRegressor(
            n_estimators=300, random_state=STRATEGY_2_RANDOM_STATE, n_jobs=-1),
        "Gradient_Boosting_Regression": GradientBoostingRegressor(random_state=STRATEGY_2_RANDOM_STATE),
        "SVR": SVR(kernel="rbf"),
        "MLP_Regression": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500,
                                        random_state=STRATEGY_2_RANDOM_STATE),
        "KNN_Regression": KNeighborsRegressor(n_neighbors=5),
    }


def run_strategy_2():
    # این حلقه‌ها برای هر سن، شاخص رشد و روش انتخاب ویژگی یک آزمایش مستقل می‌سازند.
    os.makedirs(STRATEGY_2_OUTPUT_DIR, exist_ok=True)
    zscore_map = _strategy_2_zscore_columns(df)
    strategy_df, delta_columns = _strategy_2_create_deltas(df, zscore_map)
    regression_rows = []
    channel_rows = []
    selection_rows = []
    prediction_rows = []

    for transition in age_transitions:
        current_age = transition["current_age"]
        next_age = transition["next_age"]
        for metric in ["Height", "Weight", "BMI"]:
            target_column = delta_columns[metric].get(next_age)
            feature_columns = _strategy_2_feature_candidates(
                current_age, strategy_df, zscore_map, delta_columns)
            if not target_column or not feature_columns:
                continue
            valid = strategy_df[target_column].notna()
            valid &= strategy_df[feature_columns].notna().any(axis=1)
            if valid.sum() < 10:
                continue
            X = strategy_df.loc[valid, feature_columns].copy()
            y = pd.to_numeric(strategy_df.loc[valid, target_column], errors="coerce")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=STRATEGY_2_RANDOM_STATE)
            preprocessor = _strategy_2_prepare_features(X_train, feature_columns)
            encoded_feature_names = [
                name.replace("numeric__", "").replace("categorical__", "")
                for name in preprocessor.fit(X_train).get_feature_names_out()
            ]
            X_train_encoded = pd.DataFrame(
                preprocessor.transform(X_train), index=X_train.index,
                columns=encoded_feature_names)
            X_test_encoded = pd.DataFrame(
                preprocessor.transform(X_test), index=X_test.index,
                columns=encoded_feature_names)

            selected_by_method = {"Full": list(X_train_encoded.columns)}
            for criterion in ["AIC", "BIC"]:
                selected, score = _strategy_2_forward_selection(
                    X_train_encoded, y_train, criterion)
                selected_by_method[criterion] = selected
                selection_rows.append({
                    "target_variable": target_column, "age": f"{current_age} -> {next_age}",
                    "target": metric, "selection_method": criterion,
                    "selected_features": ", ".join(selected),
                    "number_of_features": len(selected),
                    "AIC_score": score if criterion == "AIC" else np.nan,
                    "BIC_score": score if criterion == "BIC" else np.nan})

            for selection_method, selected in selected_by_method.items():
                if not selected:
                    continue
                for model_name, model in _strategy_2_model_definitions().items():
                    pipeline = Pipeline([("model", clone(model))])
                    pipeline.fit(X_train_encoded[selected], y_train)
                    predictions = pipeline.predict(X_test_encoded[selected])
                    regression = _strategy_2_regression_metrics(y_test, predictions)
                    channel_probabilities = _strategy_2_channel_probabilities(
                        X_train_encoded[selected], X_test_encoded[selected], y_train)
                    channel = _strategy_2_channel_metrics(
                        y_test.to_numpy(), predictions, channel_probabilities)
                    common = {
                        "Age": f"{current_age} -> {next_age}", "Current_Age": current_age,
                        "Next_Age": next_age, "Target": metric,
                        "Target_Variable": target_column, "Model": model_name,
                        "Feature_Selection": selection_method,
                        "Number_of_Features": len(selected),
                        "Selected_Features": ", ".join(selected)}
                    regression_rows.append({**common, **regression})
                    channel_rows.append({**common, **channel})
                    if selection_method != "Full":
                        prediction_rows.extend([
                            {
                                **common, 
                                "Actual_Delta_Z": actual, 
                                "Predicted_Delta_Z": predicted,
                                "Actual_Channel_Change": int(abs(actual) >= Z_SCORE_CHANGE_THRESHOLD),
                                "Predicted_Channel_Change": int(abs(predicted) >= Z_SCORE_CHANGE_THRESHOLD),
                                "Predicted_Channel_Probability": (
                                    float(channel_probabilities[index])
                                    if channel_probabilities is not None and index < len(channel_probabilities) else np.nan
                                )
                            } 
                            for index, (actual, predicted) in enumerate(zip(y_test, predictions))
                        ])

    regression_df = pd.DataFrame(regression_rows)
    channel_df = pd.DataFrame(channel_rows)
    selection_df = pd.DataFrame(selection_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    regression_df.to_csv(os.path.join(STRATEGY_2_OUTPUT_DIR, "strategy_2_regression_results.csv"), index=False)
    channel_df.to_csv(os.path.join(STRATEGY_2_OUTPUT_DIR, "strategy_2_channel_change_results.csv"), index=False)
    selection_df.to_csv(os.path.join(STRATEGY_2_OUTPUT_DIR, "strategy_2_feature_selection_results.csv"), index=False)
    predictions_df.to_csv(os.path.join(STRATEGY_2_OUTPUT_DIR, "strategy_2_predictions.csv"), index=False)

    if regression_df.empty:
        return
    best_rows = regression_df.sort_values(
        ["Target", "Age", "RMSE", "MAE", "R2"],
        ascending=[True, True, True, True, False]).groupby(["Target", "Age"], as_index=False).first()
    best_rows.to_csv(os.path.join(STRATEGY_2_OUTPUT_DIR, "strategy_2_best_models.csv"), index=False)

    for metric in ["Height", "Weight", "BMI"]:
        metric_rows = regression_df[regression_df["Target"] == metric]
        if metric_rows.empty:
            continue
        plt.figure(figsize=(12, 6))
        sns.lineplot(data=metric_rows, x="Age", y="RMSE", hue="Model", style="Feature_Selection", marker="o")
        plt.xticks(rotation=35, ha="right")
        plt.title(f"Strategy 2 {metric} Delta Z RMSE by Age")
        plt.tight_layout()
        plt.savefig(os.path.join(STRATEGY_2_OUTPUT_DIR, f"{metric.lower()}_rmse_by_age.png"), dpi=300)
        plt.close()

    if not predictions_df.empty:
        best_prediction = predictions_df.merge(
            best_rows[["Target", "Age", "Model", "Feature_Selection"]],
            on=["Target", "Age", "Model", "Feature_Selection"], how="inner")
        for metric in ["Height", "Weight", "BMI"]:
            selected = best_prediction[best_prediction["Target"] == metric]
            if selected.empty:
                continue
            plt.figure(figsize=(7, 6))
            plt.scatter(selected["Actual_Delta_Z"], selected["Predicted_Delta_Z"], alpha=0.65)
            plt.axvline(Z_SCORE_CHANGE_THRESHOLD, color="red", linestyle="--")
            plt.axvline(-Z_SCORE_CHANGE_THRESHOLD, color="red", linestyle="--")
            plt.axhline(Z_SCORE_CHANGE_THRESHOLD, color="red", linestyle=":")
            plt.axhline(-Z_SCORE_CHANGE_THRESHOLD, color="red", linestyle=":")
            plt.xlabel("Actual Delta Z-score")
            plt.ylabel("Predicted Delta Z-score")
            plt.title(f"Strategy 2 {metric}: Actual vs Predicted Delta Z")
            plt.tight_layout()
            plt.savefig(os.path.join(STRATEGY_2_OUTPUT_DIR, f"{metric.lower()}_actual_vs_predicted.png"), dpi=300)
            plt.close()

    summary_lines = ["Strategy 2 research summary", f"Threshold: {Z_SCORE_CHANGE_THRESHOLD}"]
    for metric in ["Height", "Weight", "BMI"]:
        metric_best = best_rows[best_rows["Target"] == metric]
        if not metric_best.empty:
            overall = metric_best.sort_values(["RMSE", "MAE", "R2"], ascending=[True, True, False]).iloc[0]
            summary_lines.append(f"Best {metric} model: {overall['Model']} ({overall['Feature_Selection']}); RMSE={overall['RMSE']:.4f}")
    summary_lines.append("All conclusions above are generated from strategy_2_best_models.csv.")
    with open(os.path.join(STRATEGY_2_OUTPUT_DIR, "strategy_2_summary.txt"), "w", encoding="utf-8") as summary_file:
        summary_file.write("\n".join(summary_lines))
    print("Strategy 2 complete. Outputs saved under results/strategy_2.")


run_strategy_2()