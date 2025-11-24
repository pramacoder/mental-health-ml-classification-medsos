"""
Demo script for Mental Health Prediction System
"""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from infer import MentalHealthPredictor
from config import MODEL_PATH, LABEL_MAPPING_PATH


def demo_predictions():
    """
    Demonstrate the mental health prediction system with sample data
    """
    print("Mental Health Prediction System - Demo")
    print("=" * 50)
    
    # Sample data for demonstration
    sample_cases = [
        {
            "name": "Healthy Lifestyle",
            "data": {
                "age": 28,
                "daily_screen_time": 3.0,
                "sleep_quality": 8.0,
                "stress_level": 3.0,
                "days_without_social_media": 2.0,
                "exercise_frequency": 5.0,
                "happiness_index": 9.0,
                "gender": "Male",
                "social_media_platform": "Facebook"
            }
        },
        {
            "name": "Moderate Risk",
            "data": {
                "age": 24,
                "daily_screen_time": 6.0,
                "sleep_quality": 5.0,
                "stress_level": 7.0,
                "days_without_social_media": 1.0,
                "exercise_frequency": 2.0,
                "happiness_index": 6.0,
                "gender": "Female",
                "social_media_platform": "Instagram"
            }
        },
        {
            "name": "High Risk",
            "data": {
                "age": 22,
                "daily_screen_time": 8.0,
                "sleep_quality": 4.0,
                "stress_level": 9.0,
                "days_without_social_media": 0.0,
                "exercise_frequency": 0.0,
                "happiness_index": 4.0,
                "gender": "Other",
                "social_media_platform": "TikTok"
            }
        }
    ]
    
    # Check if model exists
    if not MODEL_PATH.exists():
        print("[ERROR] Model not found. Please train the model first by running:")
        print("   python src/train.py")
        return
    
    if not LABEL_MAPPING_PATH.exists():
        print("[ERROR] Label mapping not found. Please train the model first by running:")
        print("   python src/train.py")
        return
    
    try:
        # Initialize predictor
        print("Loading model...")
        predictor = MentalHealthPredictor()
        predictor.load_model()
        
        print("[SUCCESS] Model loaded successfully!")
        print()
        
        # Make predictions for sample cases
        for case in sample_cases:
            print(f"Case: {case['name']}")
            print("-" * 30)
            
            # Display input data
            print("Input Data:")
            for key, value in case['data'].items():
                print(f"  {key}: {value}")
            
            # Make prediction
            result = predictor.predict_single(**case['data'])
            
            # Display results
            print(f"\nPrediction: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.1%}")
            
            print("Probabilities:")
            for class_name, prob in result['probabilities'].items():
                print(f"  {class_name}: {prob:.1%}")
            
            print("\n" + "="*50 + "\n")
        
        # Show model information
        print("Model Information:")
        print("-" * 20)
        info = predictor.get_model_info()
        print(f"Model Type: {info['model_type']}")
        print(f"Number of Classes: {info['n_classes']}")
        print(f"Features Used: {', '.join(info['features'])}")
        
        # Show feature importance
        print("\nFeature Importance:")
        print("-" * 20)
        importance_df = predictor.get_feature_importance()
        for _, row in importance_df.iterrows():
            print(f"{row['feature']}: {row['importance']:.3f}")
        
    except Exception as e:
        print(f"[ERROR] Error during demo: {str(e)}")


if __name__ == "__main__":
    demo_predictions()
