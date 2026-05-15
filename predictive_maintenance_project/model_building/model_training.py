
# 1. Import necessary Libraries
import pandas as pd
import numpy as np
import sklearn
import sklearn.metrics as metrics
# for creating a folder
import os
# for data preprocessing and pipeline creation
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import Pipeline
# for model training, tuning, and evaluation
import xgboost as xgb
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
# Libraries to build bagging and random forest classifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
# Libraries to build boosting classifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
# Libraries to perform Hyperparameter tuning
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, recall_score
# for model serialization
import joblib
# for hugging face space authentication to upload files
from huggingface_hub import login, HfApi, create_repo
from huggingface_hub.utils import RepositoryNotFoundError, HfHubHTTPError
import mlflow

# 2. Creating MLFlow experiment for tracking
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("engine-predictive-maintenance-cicd-experiments")

# 3. Authentication with HuggingFace API
api = HfApi()

# 4. Reading training and testing dataset registered on huggingface dataset space
X_train_file_path = "hf://datasets/svpuranik/predictive-maintenance-project-data-deployment/predictive_maintenance_X_train_data.csv"
X_test_file_path  = "hf://datasets/svpuranik/predictive-maintenance-project-data-deployment/predictive_maintenance_X_test_data.csv"
y_train_file_path = "hf://datasets/svpuranik/predictive-maintenance-project-data-deployment/predictive_maintenance_Y_train_data.csv"
y_test_file_path  = "hf://datasets/svpuranik/predictive-maintenance-project-data-deployment/predictive_maintenance_Y_test_data.csv"

X_train = pd.read_csv(X_train_file_path, storage_options={"revision": "main"})
X_test  = pd.read_csv(X_test_file_path, storage_options={"revision": "main"})
y_train = pd.read_csv(y_train_file_path, storage_options={"revision": "main"})
y_test  = pd.read_csv(y_test_file_path, storage_options={"revision": "main"})

# 5. Feature extraction as target, numerical and categorical features.
# Define the target variable for the classification task
target = 'Engine_Condition'

# List of numerical features in the dataset
numerical_features = ['Engine_rpm',
                      'Lub_oil_pressure',
                      'Fuel_pressure',
                      'Coolant_pressure',
                      'lub_oil_temp',
                      'Coolant_temp',
                      'Fuel_Lub_oil_pressure_ratio',
                      'Fuel_Coolant_pressure_ratio',
                      'Effective_cooling_temperature'
					 ]

# List of categorical features in the dataset
categorical_features = ['Engine_Mode_RPM',
                        'Coolant_temp_bin',
                        'lub_oil_temp_bin'
					  ]

# Set the class weight to handle class imbalance
class_weight = y_train.value_counts()[0] / y_train.value_counts()[1]

# 6. Initialise data preprocessing pipeline
data_preprocessor = make_column_transformer(
    (StandardScaler(), numerical_features),
    (OneHotEncoder(handle_unknown='ignore'), categorical_features)
)

# 7. Model training and Hyperparameter tuning
# Define base Gradient Boost model
gradient_boost_base_classifier = GradientBoostingClassifier(random_state=42)

# Model pipeline
gradient_boost_tuning_pipeline = Pipeline(steps=[
    ("Preprocessing_Step", data_preprocessor),               # Preprocesses numerical and categorical features
    ("Model_Initialisation", gradient_boost_base_classifier) # Gradient Boost classifier for model training
])


# Define hyperparameter grid
param_grid = {"Model_Initialisation__init": [AdaBoostClassifier(random_state=42),DecisionTreeClassifier(random_state=42)],
              "Model_Initialisation__n_estimators": np.arange(75,150,25),
              "Model_Initialisation__learning_rate": [0.1, 0.01, 0.2, 0.05, 1],
              "Model_Initialisation__subsample":[0.5,0.7,1],
              "Model_Initialisation__max_depth": [3, 5, 7, 10],
              "Model_Initialisation__min_samples_split": [2, 5, 10],
              "Model_Initialisation__min_samples_leaf": [1, 2, 4, 6],
              "Model_Initialisation__max_features":[0.5,0.7,1],
}

# Type of scoring used to compare parameter combinations
scorer = metrics.make_scorer(metrics.recall_score)

# Start MLflow run
with mlflow.start_run():
    # Hyperparameter tuning
    randomised_search_gb_tuned = RandomizedSearchCV(estimator=gradient_boost_tuning_pipeline,
                                                    param_distributions=param_grid,
                                                    n_jobs=-1,
                                                    n_iter=50,
                                                    scoring=scorer,
                                                    cv=5,
                                                    random_state=42)

    randomised_search_gb_tuned.fit(X_train, y_train)

    # Log all parameter combinations and their mean test scores
    results = randomised_search_gb_tuned.cv_results_

    for i in range(len(results['params'])):
        param_set = results['params'][i]
        mean_score = results['mean_test_score'][i]
        std_score = results['std_test_score'][i]

        # Log each combination as a separate MLflow run
        with mlflow.start_run(nested=True):
            mlflow.log_params(param_set)
            mlflow.log_metric("mean_test_score", mean_score)
            mlflow.log_metric("std_test_score", std_score)

    # Log best parameters separately in main run
    mlflow.log_params(randomised_search_gb_tuned.best_params_)

    # Store and evaluate the best model
    gradient_boost_tuned_model = randomised_search_gb_tuned.best_estimator_

    classification_threshold = 0.55

    y_pred_train_proba = gradient_boost_tuned_model.predict_proba(X_train)[:, 1]
    y_pred_train = (y_pred_train_proba >= classification_threshold).astype(int)

    y_pred_test_proba = gradient_boost_tuned_model.predict_proba(X_test)[:, 1]
    y_pred_test = (y_pred_test_proba >= classification_threshold).astype(int)

    train_report = classification_report(y_train, y_pred_train, output_dict=True)
    test_report = classification_report(y_test, y_pred_test, output_dict=True)

    # Log the metrics for the best model
    mlflow.log_metrics({
        "train_accuracy": train_report['accuracy'],
        "train_precision": train_report['1']['precision'],
        "train_recall": train_report['1']['recall'],
        "train_f1-score": train_report['1']['f1-score'],
        "test_accuracy": test_report['accuracy'],
        "test_precision": test_report['1']['precision'],
        "test_recall": test_report['1']['recall'],
        "test_f1-score": test_report['1']['f1-score']
    })

    # 8. Taking best model and logging into MLFlow
    # Save the model locally
    tuned_model_path = "optimal_engine_predictive_maintenance_model_v1.joblib"
    joblib.dump(gradient_boost_tuned_model, tuned_model_path)

    # Log the model artifact
    mlflow.log_artifact(tuned_model_path, artifact_path="model")
    print(f"Model saved as artifact at: {tuned_model_path}")

    # 9. Uploading the best model to hugging face model space.
    repo_id = "svpuranik/predictive-maintenance-project-models-deployment"
    repo_type = "model"

    # try: Check if the space exists
    try:
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
        print(f"Space '{repo_id}' already exists. Using it.")
    except RepositoryNotFoundError:
        print(f"Space '{repo_id}' not found. Creating new space...")
        create_repo(repo_id=repo_id, repo_type=repo_type, private=False)
        print(f"Space '{repo_id}' created.")

    # 10. Data upload to Hugging face model space
    api.upload_file(
        path_or_fileobj="optimal_engine_predictive_maintenance_model_v1.joblib",
        path_in_repo="optimal_engine_predictive_maintenance_model_v1.joblib",
        repo_id=repo_id,
        repo_type=repo_type,
    )
