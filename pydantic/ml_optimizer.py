"""
Machine learning based intelligent validation optimization system.
"""

import abc
import pickle
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


@dataclass
class ValidationHistory:
    """
    Represents a single validation history entry.
    """
    field_name: str
    field_type: str
    value: Any
    is_valid: bool
    validation_time: float
    timestamp: float
    context: Optional[Dict[str, Any]] = None


@dataclass
class FeatureVector:
    """
    Represents a feature vector for machine learning models.
    """
    field_name: str
    field_type: str
    value_length: int
    value_range: Optional[Tuple[float, float]]
    is_numeric: bool
    has_special_chars: bool
    historical_fail_rate: float
    average_validation_time: float
    recent_failures: int  # Number of failures in last N attempts
    timestamp: float


class FeatureExtractor(abc.ABC):
    """
    Abstract base class for feature extraction.
    """
    
    @abc.abstractmethod
    def extract(self, history: List[ValidationHistory]) -> List[FeatureVector]:
        """
        Extract features from validation history.
        """
        pass


class DefaultFeatureExtractor(FeatureExtractor):
    """
    Default feature extractor implementation.
    """
    
    def extract(self, history: List[ValidationHistory]) -> List[FeatureVector]:
        """
        Extract features from validation history.
        """
        features = []
        
        # Group history by field name
        field_history: Dict[str, List[ValidationHistory]] = {}
        for entry in history:
            if entry.field_name not in field_history:
                field_history[entry.field_name] = []
            field_history[entry.field_name].append(entry)
        
        for field_name, entries in field_history.items():
            if not entries:
                continue
            
            # Get latest entry for current value
            latest_entry = entries[-1]
            value = latest_entry.value
            
            # Basic features
            field_type = latest_entry.field_type
            value_length = len(str(value)) if isinstance(value, (str, bytes)) else 0
            
            # Numeric features
            is_numeric = isinstance(value, (int, float, np.number))
            value_range = None
            if is_numeric:
                numeric_values = [e.value for e in entries if isinstance(e.value, (int, float, np.number))]
                if numeric_values:
                    value_range = (min(numeric_values), max(numeric_values))
            
            # Special characters check
            has_special_chars = False
            if isinstance(value, str):
                has_special_chars = any(not c.isalnum() and not c.isspace() for c in value)
            
            # Historical statistics
            total_attempts = len(entries)
            failed_attempts = sum(1 for e in entries if not e.is_valid)
            historical_fail_rate = failed_attempts / total_attempts if total_attempts > 0 else 0.0
            
            validation_times = [e.validation_time for e in entries]
            average_validation_time = sum(validation_times) / len(validation_times) if validation_times else 0.0
            
            # Recent failures (last 10 attempts)
            recent_entries = entries[-10:]
            recent_failures = sum(1 for e in recent_entries if not e.is_valid)
            
            feature = FeatureVector(
                field_name=field_name,
                field_type=field_type,
                value_length=value_length,
                value_range=value_range,
                is_numeric=is_numeric,
                has_special_chars=has_special_chars,
                historical_fail_rate=historical_fail_rate,
                average_validation_time=average_validation_time,
                recent_failures=recent_failures,
                timestamp=latest_entry.timestamp
            )
            features.append(feature)
        
        return features


class PredictionModel(abc.ABC):
    """
    Abstract base class for prediction models.
    """
    
    @abc.abstractmethod
    def train(self, features: List[FeatureVector], labels: List[bool]) -> None:
        """
        Train the model on features and labels.
        """
        pass
    
    @abc.abstractmethod
    def predict(self, features: List[FeatureVector]) -> List[float]:
        """
        Predict failure probabilities for features.
        """
        pass
    
    @abc.abstractmethod
    def save(self, path: str) -> None:
        """
        Save the model to a file.
        """
        pass
    
    @abc.abstractmethod
    def load(self, path: str) -> None:
        """
        Load the model from a file.
        """
        pass


class RandomForestModel(PredictionModel):
    """
    Random Forest based prediction model.
    """
    
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    def _convert_features(self, features: List[FeatureVector]) -> np.ndarray:
        """
        Convert FeatureVector objects to numpy array.
        """
        X = []
        for feature in features:
            # Convert each feature to numerical values
            x = [
                feature.value_length,
                1 if feature.is_numeric else 0,
                1 if feature.has_special_chars else 0,
                feature.historical_fail_rate,
                feature.average_validation_time,
                feature.recent_failures
            ]
            
            # Add value range if available
            if feature.value_range:
                x.extend(feature.value_range)
            else:
                x.extend([0.0, 0.0])
            
            X.append(x)
        
        return np.array(X)
    
    def train(self, features: List[FeatureVector], labels: List[bool]) -> None:
        X = self._convert_features(features)
        y = np.array(labels)
        
        # Split into train and test sets for evaluation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"Model trained - Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
    
    def predict(self, features: List[FeatureVector]) -> List[float]:
        X = self._convert_features(features)
        probabilities = self.model.predict_proba(X)[:, 1]  # Probability of failure
        return list(probabilities)
    
    def save(self, path: str) -> None:
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load(self, path: str) -> None:
        with open(path, 'rb') as f:
            self.model = pickle.load(f)


class ValidationOptimizer:
    """
    Main validation optimizer class.
    """
    
    def __init__(self, feature_extractor: Optional[FeatureExtractor] = None, model: Optional[PredictionModel] = None):
        self.feature_extractor = feature_extractor or DefaultFeatureExtractor()
        self.model = model or RandomForestModel()
        self.history: List[ValidationHistory] = []
        self.enabled = True
    
    def record_history(self, entry: ValidationHistory) -> None:
        """
        Record a validation history entry.
        """
        self.history.append(entry)
    
    def train(self) -> None:
        """
        Train the prediction model using historical data.
        """
        if len(self.history) < 100:
            print("Not enough historical data to train model")
            return
        
        # Extract features
        features = self.feature_extractor.extract(self.history)
        if not features:
            print("No features extracted")
            return
        
        # Get labels (1 = failure, 0 = success)
        labels = []
        for feature in features:
            # Find the corresponding history entries
            field_entries = [e for e in self.history if e.field_name == feature.field_name]
            if field_entries:
                # Use the latest entry's validity as label
                labels.append(not field_entries[-1].is_valid)
        
        if len(labels) != len(features):
            print("Mismatch between features and labels")
            return
        
        # Train the model
        self.model.train(features, labels)
    
    def optimize_validation_order(self, model, data: Dict[str, Any]) -> List[str]:
        """
        Optimize the validation order of fields based on predicted failure probabilities.
        """
        if not self.enabled or not self.history:
            # Fall back to default order if optimization is disabled or no history
            return list(model.__pydantic_fields__.keys())
        
        # Create synthetic history entries for current data
        synthetic_history = []
        for field_name, value in data.items():
            if field_name in model.__pydantic_fields__:
                field = model.__pydantic_fields__[field_name]
                entry = ValidationHistory(
                    field_name=field_name,
                    field_type=str(field.annotation),
                    value=value,
                    is_valid=True,  # Assume valid for synthetic entry
                    validation_time=0.0,
                    timestamp=time.time()
                )
                synthetic_history.append(entry)
        
        # Extract features for current data
        features = self.feature_extractor.extract(synthetic_history)
        if not features:
            return list(model.__pydantic_fields__.keys())
        
        # Predict failure probabilities
        probabilities = self.model.predict(features)
        
        # Create a mapping from field name to failure probability
        field_probabilities = {}
        for feature, prob in zip(features, probabilities):
            field_probabilities[feature.field_name] = prob
        
        # Add any missing fields with default probability
        for field_name in model.__pydantic_fields__:
            if field_name not in field_probabilities:
                field_probabilities[field_name] = 0.5
        
        # Sort fields by failure probability in descending order
        optimized_order = sorted(field_probabilities.items(), key=lambda x: x[1], reverse=True)
        return [field for field, prob in optimized_order]
    
    def optimize_validation_precision(self, field_name: str, failure_probability: float) -> str:
        """
        Determine the validation precision based on failure probability.
        """
        if failure_probability < 0.2:
            return 'low'  # Simplified validation
        elif failure_probability < 0.6:
            return 'medium'  # Standard validation
        else:
            return 'high'  # Strict validation
    
    def save_model(self, path: str) -> None:
        """
        Save the trained model to a file.
        """
        self.model.save(path)
    
    def load_model(self, path: str) -> None:
        """
        Load a trained model from a file.
        """
        self.model.load(path)


# Global optimizer instance
_global_optimizer = ValidationOptimizer()

def get_optimizer() -> ValidationOptimizer:
    """
    Get the global validation optimizer instance.
    """
    return _global_optimizer


def optimize_validation_order(model, data: Dict[str, Any]) -> List[str]:
    """
    Optimize validation order using the global optimizer.
    """
    return _global_optimizer.optimize_validation_order(model, data)


def record_validation_history(entry: ValidationHistory) -> None:
    """
    Record validation history using the global optimizer.
    """
    _global_optimizer.record_history(entry)
