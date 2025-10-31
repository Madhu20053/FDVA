"""
Advanced Preprocessing Pipeline
Implements robust preprocessing with ColumnTransformer for production deployment
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')

class AdvancedPreprocessor:
    def __init__(self, target_column='will_purchase', test_size=0.2, random_state=42):
        """
        Initialize advanced preprocessing pipeline
        
        Args:
            target_column: Name of target column
            test_size: Test set size
            random_state: Random state for reproducibility
        """
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.preprocessor = None
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False
        
    def identify_feature_types(self, df):
        """Automatically identify numerical and categorical features"""
        # Exclude target and ID columns
        exclude_cols = [self.target_column, 'customer_id', 'product_category', 'spending_amount']
        if 'purchase_probability' in df.columns:
            exclude_cols.append('purchase_probability')
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        numerical_features = []
        categorical_features = []
        
        for col in feature_cols:
            if df[col].dtype in ['int64', 'float64']:
                # Check if it's actually categorical (like binary encoded)
                unique_vals = df[col].nunique()
                if unique_vals <= 10 and df[col].dtype == 'int64':
                    categorical_features.append(col)
                else:
                    numerical_features.append(col)
            else:
                categorical_features.append(col)
        
        print(f"📊 Identified {len(numerical_features)} numerical and {len(categorical_features)} categorical features")
        print(f"Numerical: {numerical_features[:5]}{'...' if len(numerical_features) > 5 else ''}")
        print(f"Categorical: {categorical_features[:5]}{'...' if len(categorical_features) > 5 else ''}")
        
        return numerical_features, categorical_features
    
    def create_preprocessing_pipeline(self, numerical_features, categorical_features):
        """Create comprehensive preprocessing pipeline"""
        
        # Numerical pipeline
        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical pipeline
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine pipelines
        self.preprocessor = ColumnTransformer([
            ('num', numerical_pipeline, numerical_features),
            ('cat', categorical_pipeline, categorical_features)
        ])
        
        return self.preprocessor
    
    def prepare_targets(self, df):
        """Prepare all target variables"""
        targets = {}
        
        # Binary classification target
        if self.target_column in df.columns:
            targets['binary'] = df[self.target_column].astype(int)
        
        # Multi-class classification target (product category)
        if 'product_category' in df.columns:
            # Handle missing values
            df['product_category'] = df['product_category'].fillna('No_Purchase')
            
            # Encode categories
            le_category = LabelEncoder()
            targets['multiclass'] = le_category.fit_transform(df['product_category'])
            self.label_encoders['category'] = le_category
            
            print(f"📋 Product categories: {list(le_category.classes_)}")
        
        # Regression target (spending amount)
        if 'spending_amount' in df.columns:
            targets['regression'] = df['spending_amount'].values
        
        return targets
    
    def fit_transform(self, df):
        """Fit preprocessing pipeline and transform data"""
        print("🔄 Fitting preprocessing pipeline...")
        
        # Identify feature types
        numerical_features, categorical_features = self.identify_feature_types(df)
        
        # Create preprocessing pipeline
        self.create_preprocessing_pipeline(numerical_features, categorical_features)
        
        # Prepare features
        X = df.drop(columns=[col for col in ['customer_id', self.target_column, 'product_category', 
                                           'spending_amount', 'purchase_probability'] if col in df.columns])
        
        # Fit and transform features
        X_processed = self.preprocessor.fit_transform(X)
        
        # Get feature names after preprocessing
        self.feature_names = self._get_feature_names(numerical_features, categorical_features)
        
        # Prepare targets
        targets = self.prepare_targets(df)
        
        self.is_fitted = True
        print(f"✅ Preprocessing pipeline fitted. Features shape: {X_processed.shape}")
        
        return X_processed, targets
    
    def transform(self, df):
        """Transform new data using fitted pipeline"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform. Call fit_transform first.")
        
        # Prepare features (same columns as training)
        X = df.drop(columns=[col for col in ['customer_id', self.target_column, 'product_category', 
                                           'spending_amount', 'purchase_probability'] if col in df.columns])
        
        # Transform features
        X_processed = self.preprocessor.transform(X)
        
        return X_processed
    
    def _get_feature_names(self, numerical_features, categorical_features):
        """Get feature names after preprocessing"""
        feature_names = []
        
        # Numerical features (unchanged names)
        feature_names.extend(numerical_features)
        
        # Categorical features (one-hot encoded names)
        if categorical_features:
            try:
                # Get feature names from OneHotEncoder
                cat_encoder = self.preprocessor.named_transformers_['cat']['onehot']
                if hasattr(cat_encoder, 'get_feature_names_out'):
                    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
                else:
                    # Fallback for older sklearn versions
                    cat_feature_names = [f"{cat}_{val}" for cat in categorical_features 
                                       for val in cat_encoder.categories_[categorical_features.index(cat)]]
                feature_names.extend(cat_feature_names)
            except:
                # Fallback: use generic names
                feature_names.extend([f"cat_feature_{i}" for i in range(len(categorical_features))])
        
        return feature_names
    
    def create_train_test_splits(self, X, targets):
        """Create train/test splits for all targets"""
        splits = {}
        
        # Use binary target for stratification if available
        stratify = targets.get('binary', None)
        
        # Create base split
        X_train, X_test = train_test_split(
            X, test_size=self.test_size, random_state=self.random_state, 
            stratify=stratify
        )
        
        # Split each target
        for target_name, target_values in targets.items():
            y_train, y_test = train_test_split(
                target_values, test_size=self.test_size, random_state=self.random_state,
                stratify=stratify
            )
            splits[target_name] = {
                'y_train': y_train,
                'y_test': y_test
            }
        
        splits['X_train'] = X_train
        splits['X_test'] = X_test
        
        print(f"📊 Train/test splits created:")
        print(f"   Training samples: {X_train.shape[0]}")
        print(f"   Test samples: {X_test.shape[0]}")
        print(f"   Features: {X_train.shape[1]}")
        
        return splits
    
    def save_pipeline(self, filepath='preprocessing_pipeline.joblib'):
        """Save preprocessing pipeline"""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before saving.")
        
        pipeline_data = {
            'preprocessor': self.preprocessor,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'target_column': self.target_column
        }
        
        joblib.dump(pipeline_data, filepath)
        print(f"💾 Preprocessing pipeline saved to '{filepath}'")
    
    def load_pipeline(self, filepath='preprocessing_pipeline.joblib'):
        """Load preprocessing pipeline"""
        pipeline_data = joblib.load(filepath)
        
        self.preprocessor = pipeline_data['preprocessor']
        self.label_encoders = pipeline_data['label_encoders']
        self.feature_names = pipeline_data['feature_names']
        self.target_column = pipeline_data['target_column']
        self.is_fitted = True
        
        print(f"📂 Preprocessing pipeline loaded from '{filepath}'")
    
    def get_feature_importance_names(self):
        """Get feature names for importance plotting"""
        if not self.feature_names:
            return [f"feature_{i}" for i in range(len(self.feature_names or []))]
        return self.feature_names
    
    def inverse_transform_target(self, encoded_target, target_type='multiclass'):
        """Inverse transform encoded targets back to original labels"""
        if target_type == 'multiclass' and 'category' in self.label_encoders:
            return self.label_encoders['category'].inverse_transform(encoded_target)
        return encoded_target

def main():
    """Demo preprocessing pipeline"""
    print("🔧 Advanced Preprocessing Pipeline Demo")
    print("="*50)
    
    # Load data
    try:
        df = pd.read_csv('customer_data_with_rfm.csv')
        print("📊 Loaded RFM-enhanced customer data")
    except FileNotFoundError:
        try:
            df = pd.read_csv('customer_data.csv')
            print("📊 Loaded basic customer data")
        except FileNotFoundError:
            print("❌ No customer data found. Please run data generation first.")
            return
    
    # Initialize preprocessor
    preprocessor = AdvancedPreprocessor(target_column='will_purchase')
    
    # Fit and transform data
    X_processed, targets = preprocessor.fit_transform(df)
    
    # Create train/test splits
    splits = preprocessor.create_train_test_splits(X_processed, targets)
    
    # Save pipeline
    preprocessor.save_pipeline()
    
    print("\n📈 PREPROCESSING SUMMARY:")
    print(f"Original features: {df.shape[1] - 1}")  # Exclude target
    print(f"Processed features: {X_processed.shape[1]}")
    print(f"Available targets: {list(targets.keys())}")
    
    if 'binary' in targets:
        print(f"Binary target distribution: {np.bincount(targets['binary'])}")
    
    if 'multiclass' in targets:
        print(f"Multiclass target classes: {len(np.unique(targets['multiclass']))}")
    
    if 'regression' in targets:
        print(f"Regression target range: ${targets['regression'].min():.2f} - ${targets['regression'].max():.2f}")
    
    return preprocessor, X_processed, targets, splits

if __name__ == "__main__":
    preprocessor, X_processed, targets, splits = main()