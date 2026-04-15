import subprocess
import os
import sys

"""
main.py: Orchestration script for the Credit Card Fraud Detection Pipeline.
This script runs the entire end-to-end pipeline in the correct order:
1. EDA
2. Preprocessing
3. Modeling (LR/XGB)
4. Feature Importance
5. Neural Network / Final Evaluation
"""

def run_script(script_name):
    """Executes a python script and returns its exit code."""
    print(f"\n{'='*60}")
    print(f"RUNNING: {script_name}")
    print(f"{'='*60}")
    
    try:
        # Use sys.executable to ensure we use the same python interpreter
        result = subprocess.run([sys.executable, script_name], check=True)
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Script '{script_name}' failed with return code {e.returncode}")
        return e.returncode
    except Exception as e:
        print(f"\nERROR: An unexpected error occurred while running '{script_name}': {e}")
        return 1

def check_dependencies():
    """Checks if required libraries are installed."""
    required = ["pandas", "numpy", "matplotlib", "seaborn", "sklearn", "xgboost"]
    missing = []
    for lib in required:
        try:
            # Handle sklearn separately as it's imported as sklearn
            __import__(lib if lib != "sklearn" else "sklearn")
        except ImportError:
            missing.append(lib)
    
    if missing:
        print(f"ERROR: Missing required libraries: {', '.join(missing)}")
        print("Please activate your virtual environment or install them using:")
        print("pip install -r requirements.txt")
        return False
    return True

def main():
    # 0. Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # 1. Check for dataset
    if not os.path.exists("creditcard.csv"):
        print("ERROR: 'creditcard.csv' not found in the root directory.")
        print("Please download the dataset from Kaggle and place it here.")
        sys.exit(1)

    # 2. Define the pipeline sequence
    pipeline = [
        "01_eda.py",
        "02_preprocess_and_features.py",
        "03_modeling_and_evaluation.py",
        "04_feature_importance.py",
        "05_neural_network.py"
    ]

    print("Starting Credit Card Fraud Detection Pipeline...")
    
    for script in pipeline:
        exit_code = run_script(script)
        if exit_code != 0:
            print(f"\nPipeline aborted due to failure in {script}.")
            sys.exit(exit_code)

    print(f"\n{'='*60}")
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print("Results can be found in the 'outputs/' directory.")

if __name__ == "__main__":
    main()
