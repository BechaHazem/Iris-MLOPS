import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define the models to train
models = [
    ("LogisticRegression", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ("DecisionTreeClassifier", DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42)),
    ("RandomForestClassifier", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42))
]

# Train each model and log with MLflow
for model_name, model in models:
    with mlflow.start_run():
        # Log model name as a parameter
        mlflow.log_param("model_name", model_name)
        
        # Log hyperparameters
        if model_name == "LogisticRegression":
            mlflow.log_param("C", model.C)
            mlflow.log_param("max_iter", model.max_iter)
        elif model_name == "DecisionTreeClassifier":
            mlflow.log_param("max_depth", model.max_depth)
            mlflow.log_param("criterion", model.criterion)
        elif model_name == "RandomForestClassifier":
            mlflow.log_param("n_estimators", model.n_estimators)
            mlflow.log_param("max_depth", model.max_depth)
        
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions on test data
        y_pred = model.predict(X_test)
        
        # Compute accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Log accuracy as a metric
        mlflow.log_metric("accuracy", accuracy)
        
        # Log the trained model
        mlflow.sklearn.log_model(model, "model")