from kfp.dsl import component, Input, Output, Dataset, Model, Metrics

# Note: The base_image specifies the Docker container to run this component in.
# Google provides pre-built images with common ML libraries.
BASE_IMAGE = "python:3.11"

@component(base_image=BASE_IMAGE, packages_to_install=["pandas", "scikit-learn", "joblib"])
def get_sales_data(
    dataset: Output[Dataset]
):
    """Generates dummy sales data and saves it as a CSV file."""
    import pandas as pd
    data = {
        'month': range(1, 13),
        'ad_spend': [1000, 1200, 1500, 1100, 1800, 2000, 2200, 2100, 2300, 2500, 2800, 3000],
        'sales': [50, 55, 65, 58, 75, 85, 95, 90, 105, 115, 130, 150]
    }
    df = pd.DataFrame(data)
    df.to_csv(dataset.path, index=False)

@component(base_image=BASE_IMAGE, packages_to_install=["pandas", "scikit-learn", "joblib"])
def train_sales_model(
    dataset: Input[Dataset],
    model_artifact: Output[Model]
):
    """Trains a simple model on the sales data."""
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    df = pd.read_csv(dataset.path)
    X = df[['month', 'ad_spend']]
    y = df['sales']
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Save the trained model to the output path provided by Vertex AI
    joblib.dump(model, model_artifact.path)

@component(base_image=BASE_IMAGE, packages_to_install=["pandas", "scikit-learn", "joblib"])
def evaluate_sales_model(
    dataset: Input[Dataset],
    model_artifact: Input[Model],
    metrics: Output[Metrics]
):
    """Evaluates the model and logs metrics."""
    import pandas as pd
    import joblib
    from sklearn.metrics import mean_absolute_error

    df = pd.read_csv(dataset.path)
    X = df[['month', 'ad_spend']]
    y_true = df['sales']
    
    model = joblib.load(model_artifact.path)
    y_pred = model.predict(X)
    
    mae = mean_absolute_error(y_true, y_pred)
    
    # Log metrics that will be visible in the Vertex AI UI
    metrics.log_metric("mae", mae)
    print(f"Model MAE: {mae}")
    
    
from kfp.dsl import pipeline

@pipeline(
    name="customer-sales-model-pipeline",
    description="A pipeline to train and evaluate a sales prediction model."
)
def sales_pipeline():
    # Call the first component to get data
    data_task = get_sales_data()
    
    # Pass the output of the data task to the training task
    train_task = train_sales_model(
        dataset=data_task.outputs["dataset"]
    )
    
    # Pass data and the trained model to the evaluation task
    evaluate_task = evaluate_sales_model(
        dataset=data_task.outputs["dataset"],
        model_artifact=train_task.outputs["model_artifact"]
    )
    
    
from kfp.compiler import Compiler
from google.cloud import aiplatform

# --- COMPILE THE PIPELINE ---
# This converts your Python code into a static JSON file
Compiler().compile(
    pipeline_func=sales_pipeline,
    package_path="sales_pipeline.json"
)

# --- RUN THE PIPELINE ON VERTEX AI ---
# Initialize the Vertex AI SDK
aiplatform.init(
    project="prefab-atlas-468301-k0",
    location="us-central1"
)

# Define the pipeline job
pipeline_job = aiplatform.PipelineJob(
    display_name="sales-model-training-run",
    template_path="sales_pipeline.json",
    pipeline_root="gs://prefab-atlas-468301-k0/my-Vertex-AI-Pipelines" # A GCS path for outputs
)

# Submit the job to Vertex AI
pipeline_job.run()

print("Pipeline job submitted. Check the Vertex AI console for progress.")
    