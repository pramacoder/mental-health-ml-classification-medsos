"""
Main execution script for Mental Health Prediction System
"""
import sys
import subprocess
from pathlib import Path


def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"[RUNNING] {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("[SUCCESS] Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error: {e}")
        if e.stderr:
            print(f"Error details: {e.stderr}")
        return False


def main():
    """Main execution function"""
    print("Mental Health Prediction System - Complete Pipeline")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not Path("src").exists():
        print("❌ Please run this script from the project root directory")
        return
    
    steps = [
        {
            "command": "python download_dataset.py",
            "description": "Downloading dataset from Kaggle"
        },
        {
            "command": "python src/train.py",
            "description": "Training Random Forest model"
        },
        {
            "command": "python src/evaluate.py",
            "description": "Evaluating model performance"
        },
        {
            "command": "python demo.py",
            "description": "Running demo predictions"
        }
    ]
    
    print("\nThis script will run the complete pipeline:")
    print("1. Download dataset")
    print("2. Train model")
    print("3. Evaluate model")
    print("4. Run demo")
    
    response = input("\nDo you want to continue? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return
    
    # Run each step
    for i, step in enumerate(steps, 1):
        print(f"\nStep {i}/{len(steps)}")
        success = run_command(step["command"], step["description"])
        
        if not success:
            print(f"\n[ERROR] Step {i} failed. Stopping execution.")
            return
    
    print(f"\n{'='*60}")
    print("[SUCCESS] Complete pipeline executed successfully!")
    print("=" * 60)
    
    print("\nNext steps:")
    print("1. Run the Streamlit app: streamlit run app/streamlit_app.py")
    print("2. Check the reports/ directory for generated visualizations")
    print("3. Review the models/ directory for saved artifacts")


if __name__ == "__main__":
    main()
