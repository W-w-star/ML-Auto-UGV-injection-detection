import pandas as pd
import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
import warnings

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

def load_and_prepare_data():
    df = pd.read_csv('/.csv')
    if 'Tt' in df.columns:
        df = df.drop(columns=['Tt'])
        
    features = [col for col in df.columns if col not in ['label', 'trajectory_label']]
    X = df[features]
    y = df['label']

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=42, shuffle=True)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    return X_train_scaled, y_train

X_train, y_train = load_and_prepare_data()

cv_strategy = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
print(f"Data loaded successfully! Training feature shape: {X_train.shape}, 10-Fold CV configured.")


def objective_rf(trial):
    params = {
        'random_state': 42,
        'n_jobs': 1
    }
    model = RandomForestClassifier(**params)
    score = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring='f1_macro').mean()
    return score

def objective_dt(trial):
    params = {
        'random_state': 42
    }
    model = DecisionTreeClassifier(**params)
    score = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring='f1_macro').mean()
    return score

def objective_knn(trial):
    params = {
        'n_jobs': 1
    }
    model = KNeighborsClassifier(**params)
    score = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring='f1_macro').mean()
    return score

print("Lightweight models (RF, DT, KNN) objective functions defined.")


N_TRIALS_FAST = 15 

fast_tasks = {
    "Decision Tree (DT)": objective_dt,
    "Random Forest (RF)": objective_rf,
    "K-Nearest Neighbors (KNN)": objective_knn
}

print("="*60)
print(" 🚀 Starting Lightweight Models Hyperparameter Tuning ")
print("="*60)

for model_name, objective_func in fast_tasks.items():
    print(f"\nTuning hyperparameters for {model_name} ({N_TRIALS_FAST} trials)...")
    
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective_func, n_trials=N_TRIALS_FAST, n_jobs=-1) 
    
    best_params = study.best_params
    print(f"🎯 {model_name} Best 10-Fold Macro F1: {study.best_value:.4f}")
    print("-" * 40)
    
    prefix = model_name.split(" ")[-1].replace("(", "").replace(")", "")
    for key, value in best_params.items():
        var_name = f"{prefix}_{key.upper()}"
        if isinstance(value, str):
            print(f"{var_name} = '{value}'")
        else:
            print(f"{var_name} = {value}")
    print("-" * 40)


def objective_mlp(trial):
    layers = trial.suggest_categorical('hidden_layer_sizes', [(64,32), (64, 16)])
    params = {
        'random_state': 42
    }
    model = MLPClassifier(**params)
    score = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring='f1_macro').mean()
    return score

def objective_svm(trial):
    params = {
        'random_state': 42
    }
    model = SVC(**params)
    score = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring='f1_macro').mean()
    return score


N_TRIALS_SLOW = 10 

slow_tasks = {
    "Multi-Layer Perceptron (MLP)": objective_mlp,
    "Support Vector Machine (SVM)": objective_svm
}

print("="*60)
print(" ⏳ Starting Computationally Intensive Models Hyperparameter Tuning ")
print("="*60)

for model_name, objective_func in slow_tasks.items():
    print(f"\nTuning hyperparameters for {model_name} ({N_TRIALS_SLOW} trials)...")
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective_func, n_trials=N_TRIALS_SLOW, n_jobs=2) 
    
    print(f"🎯 {model_name} Best 10-Fold Macro F1: {study.best_value:.4f}")
    prefix = model_name.split(" ")[-1].replace("(", "").replace(")", "")
    for key, value in study.best_params.items():
        var_name = f"{prefix}_{key.upper()}"
        print(f"{var_name} = '{value}'" if isinstance(value, str) else f"{var_name} = {value}")
