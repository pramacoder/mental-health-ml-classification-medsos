"""
Inference script for Mental Health Prediction System
"""
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Union, Tuple
import warnings
warnings.filterwarnings('ignore')

from config import MODEL_PATH, LABEL_MAPPING_PATH, NUMERICAL_FEATURES, CATEGORICAL_FEATURES


class MentalHealthPredictor:
    """
    Mental Health Prediction System
    
    This class provides methods to load a trained model and make predictions
    on new data for mental health status classification.
    """
    
    def __init__(self, model_path: str = None, label_mapping_path: str = None):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to the trained model file
            label_mapping_path: Path to the label mapping file
        """
        self.model_path = model_path or MODEL_PATH
        self.label_mapping_path = label_mapping_path or LABEL_MAPPING_PATH
        self.model = None
        self.label_mapping = None
        self.reverse_mapping = None
        
    def load_model(self):
        """
        Load the trained model and label mapping
        """
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        if not Path(self.label_mapping_path).exists():
            raise FileNotFoundError(f"Label mapping not found at {self.label_mapping_path}")
        
        # Load model
        self.model = joblib.load(self.model_path)
        
        # Load label mapping
        with open(self.label_mapping_path, "r") as f:
            self.label_mapping = json.load(f)
        
        # Create reverse mapping
        self.reverse_mapping = {v: k for k, v in self.label_mapping.items()}
        
        print("Model and label mapping loaded successfully")
        print(f"Available classes: {list(self.label_mapping.keys())}")
    
    def predict_single(self, 
                      age: float,
                      daily_screen_time: float,
                      sleep_quality: float,
                      stress_level: float,
                      days_without_social_media: float,
                      exercise_frequency: float,
                      happiness_index: float,
                      gender: str = "Male",
                      social_media_platform: str = "Facebook") -> Dict[str, Union[str, float, Dict]]:
        """
        Make prediction for a single instance
        
        Args:
            age: Age of the person
            daily_screen_time: Hours spent on screen per day
            sleep_quality: Sleep quality score (1-10)
            stress_level: Stress level score (1-10)
            days_without_social_media: Days without social media
            exercise_frequency: Exercise frequency per week
            happiness_index: Happiness index score (1-10)
            gender: Gender (Male/Female/Other)
            social_media_platform: Social media platform used
            
        Returns:
            Dictionary containing prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Create input data
        input_data = {
            'Age': age,
            'Daily_Screen_Time(hrs)': daily_screen_time,
            'Sleep_Quality(1-10)': sleep_quality,
            'Stress_Level(1-10)': stress_level,
            'Days_Without_Social_Media': days_without_social_media,
            'Exercise_Frequency(week)': exercise_frequency,
            'Happiness_Index(1-10)': happiness_index,
            'Gender': gender,
            'Social_Media_Platform': social_media_platform
        }
        
        # Convert to DataFrame
        df = pd.DataFrame([input_data])
        
        # Select only the required features
        feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        X = df[feature_cols]
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        # Get prediction label
        prediction_label = self.reverse_mapping.get(str(prediction), str(prediction))
        
        # Create probability mapping
        prob_mapping = {}
        for i, prob in enumerate(probabilities):
            class_name = self.reverse_mapping.get(str(i), str(i))
            prob_mapping[class_name] = float(prob)
        
        return {
            'prediction': prediction_label,
            'prediction_numeric': int(prediction),
            'probabilities': prob_mapping,
            'confidence': float(max(probabilities)),
            'input_data': input_data
        }
    
    def predict_batch(self, data: List[Dict]) -> List[Dict]:
        """
        Make predictions for multiple instances
        
        Args:
            data: List of dictionaries containing input data
            
        Returns:
            List of prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        results = []
        
        for item in data:
            try:
                result = self.predict_single(**item)
                results.append(result)
            except Exception as e:
                results.append({
                    'error': str(e),
                    'input_data': item
                })
        
        return results
    
    def predict_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions from a pandas DataFrame
        
        Args:
            df: DataFrame containing input features
            
        Returns:
            DataFrame with predictions added
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Select only the required features
        feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
        X = df[feature_cols]
        
        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        # Add predictions to DataFrame
        result_df = df.copy()
        result_df['prediction_numeric'] = predictions
        
        # Add prediction labels
        result_df['prediction'] = result_df['prediction_numeric'].map(self.reverse_mapping)
        
        # Add probabilities for each class
        for i in range(len(self.label_mapping)):
            class_name = self.reverse_mapping.get(str(i), str(i))
            result_df[f'prob_{class_name}'] = probabilities[:, i]
        
        # Add confidence (max probability)
        result_df['confidence'] = np.max(probabilities, axis=1)
        
        return result_df
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained model
        
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if hasattr(self.model.named_steps['clf'], 'feature_importances_'):
            importance = self.model.named_steps['clf'].feature_importances_
            
            # Get feature names after preprocessing
            preprocessor = self.model.named_steps['preprocessor']
            feature_names = []
            
            for name, transformer, features_in in preprocessor.transformers_:
                if name == 'num':
                    feature_names.extend(features_in)
                elif name == 'cat':
                    if hasattr(transformer, 'named_steps') and 'onehot' in transformer.named_steps:
                        onehot_features = transformer.named_steps['onehot'].get_feature_names_out(features_in)
                        feature_names.extend(onehot_features)
            
            # Ensure lengths match
            if len(feature_names) != len(importance):
                print(f"Warning: Feature names length ({len(feature_names)}) != importance length ({len(importance)})")
                # Use generic names if mismatch
                feature_names = [f"feature_{i}" for i in range(len(importance))]
            
            # Create DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            return importance_df
        else:
            raise ValueError("Model does not support feature importance")
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        info = {
            'model_type': type(self.model.named_steps['clf']).__name__,
            'features': NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
            'classes': list(self.label_mapping.keys()),
            'n_classes': len(self.label_mapping),
            'model_path': str(self.model_path),
            'label_mapping_path': str(self.label_mapping_path)
        }
        
        # Add model-specific parameters if available
        if hasattr(self.model.named_steps['clf'], 'get_params'):
            info['model_params'] = self.model.named_steps['clf'].get_params()
        
        return info


def predict_from_input(age: float,
                      daily_screen_time: float,
                      sleep_quality: float,
                      stress_level: float,
                      days_without_social_media: float,
                      exercise_frequency: float,
                      happiness_index: float,
                      gender: str = "Male",
                      social_media_platform: str = "Facebook",
                      model_path: str = None,
                      label_mapping_path: str = None) -> Dict:
    """
    Convenience function to make a single prediction
    
    Args:
        age: Age of the person
        daily_screen_time: Hours spent on screen per day
        sleep_quality: Sleep quality score (1-10)
        stress_level: Stress level score (1-10)
        days_without_social_media: Days without social media
        exercise_frequency: Exercise frequency per week
        happiness_index: Happiness index score (1-10)
        gender: Gender (Male/Female/Other)
        social_media_platform: Social media platform used
        model_path: Path to the trained model file
        label_mapping_path: Path to the label mapping file
        
    Returns:
        Dictionary containing prediction results
    """
    predictor = MentalHealthPredictor(model_path, label_mapping_path)
    predictor.load_model()
    
    return predictor.predict_single(
        age=age,
        daily_screen_time=daily_screen_time,
        sleep_quality=sleep_quality,
        stress_level=stress_level,
        days_without_social_media=days_without_social_media,
        exercise_frequency=exercise_frequency,
        happiness_index=happiness_index,
        gender=gender,
        social_media_platform=social_media_platform
    )


def main():
    """
    Example usage of the inference system
    """
    print("Mental Health Prediction System - Inference")
    print("=" * 50)
    
    try:
        # Initialize predictor
        predictor = MentalHealthPredictor()
        predictor.load_model()
        
        # Example prediction
        print("\nExample prediction:")
        result = predictor.predict_single(
            age=25,
            daily_social_media_usage=4.5,
            sleep_hours=7.0,
            work_life_balance_score=6,
            self_esteem_score=7
        )
        
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.3f}")
        print("Probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.3f}")
        
        # Get model info
        print("\nModel Information:")
        info = predictor.get_model_info()
        for key, value in info.items():
            if key != 'model_params':
                print(f"  {key}: {value}")
        
        # Get feature importance
        print("\nFeature Importance:")
        importance_df = predictor.get_feature_importance()
        print(importance_df)
        
    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
