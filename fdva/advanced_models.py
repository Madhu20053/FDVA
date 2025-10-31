"""
Advanced Machine Learning Models with Hyperparameter Tuning
Implements XGBoost, LightGBM, and baseline models with RandomizedSearchCV
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score, roc_auc_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

class AdvancedModelTrainer:
    def __init__(self, random_state=42, n_jobs=-1):
        """
        Initialize advanced model trainer
        
        Args:
            random_state: Random state for reproducibility
            n_jobs: Number of parallel jobs
        """
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.models = {}
        self.best_params = {}
        self.cv_scores = {}
        
    def get_model_configs(self):
        """Get model configurations with hyperparameter search spaces"""
        
        # Binary Classification Models
        binary_models = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [0.001, 0.01, 0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2', 'elasticnet'],
                    'solver': ['liblinear', 'saga'],
                    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [50, 100, 200, 300],
                    'max_depth': [3, 5, 7, 10, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None]
                }
            },
            'xgboost': {
                'model': xgb.XGBClassifier(random_state=self.random_state, n_jobs=self.n_jobs, eval_metric='logloss'),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 4, 5, 6],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0],
                    'reg_alpha': [0, 0.1, 0.5],
                    'reg_lambda': [1, 1.5, 2]
                }
            },
            'lightgbm': {
                'model': lgb.LGBMClassifier(random_state=self.random_state, n_jobs=self.n_jobs, verbose=-1),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 4, 5, 6],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'num_leaves': [31, 50, 70],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0],
                    'reg_alpha': [0, 0.1, 0.5],
                    'reg_lambda': [0, 0.1, 0.5]
                }
            }
        }
        
        # Regression Models
        regression_models = {
            'linear_regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),  # Placeholder
                'params': {}
            },
            'random_forest_reg': {
                'model': RandomForestRegressor(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7, 10, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                }
            },
            'xgboost_reg': {
                'model': xgb.XGBRegressor(random_state=self.random_state, n_jobs=self.n_jobs),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 4, 5, 6],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0]
                }
            },
            'lightgbm_reg': {
                'model': lgb.LGBMRegressor(random_state=self.random_state, n_jobs=self.n_jobs, verbose=-1),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 4, 5, 6],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'num_leaves': [31, 50, 70],
                    'subsample': [0.8, 0.9, 1.0]
                }
            }
        }
        
        return binary_models, regression_models
    
    def train_binary_models(self, X_train, y_train, X_test, y_test, cv_folds=5, n_iter=20):
        """Train binary classification models with hyperparameter tuning"""
        print("🔄 Training binary classification models...")
        
        binary_models, _ = self.get_model_configs()
        results = {}
        
        for model_name, config in binary_models.items():
            print(f"\n🎯 Training {model_name}...")
            
            try:
                # Hyperparameter tuning
                if config['params']:
                    search = RandomizedSearchCV(
                        config['model'],
                        config['params'],
                        n_iter=n_iter,
                        cv=cv_folds,
                        scoring='roc_auc',
                        random_state=self.random_state,
                        n_jobs=self.n_jobs,
                        verbose=0
                    )
                    search.fit(X_train, y_train)
                    best_model = search.best_estimator_
                    self.best_params[f'{model_name}_binary'] = search.best_params_
                else:
                    best_model = config['model']
                    best_model.fit(X_train, y_train)
                
                # Cross-validation score
                cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv_folds, scoring='roc_auc')
                self.cv_scores[f'{model_name}_binary'] = cv_scores
                
                # Test predictions
                y_pred = best_model.predict(X_test)
                y_pred_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
                
                # Metrics
                test_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
                
                results[model_name] = {
                    'model': best_model,
                    'cv_score_mean': cv_scores.mean(),
                    'cv_score_std': cv_scores.std(),
                    'test_auc': test_auc,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                print(f"   ✅ CV AUC: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
                if test_auc:
                    print(f"   📊 Test AUC: {test_auc:.4f}")
                
            except Exception as e:
                print(f"   ❌ Error training {model_name}: {str(e)}")
                continue
        
        self.models['binary'] = results
        return results
    
    def train_regression_models(self, X_train, y_train, X_test, y_test, cv_folds=5, n_iter=20):
        """Train regression models with hyperparameter tuning"""
        print("\n🔄 Training regression models...")
        
        _, regression_models = self.get_model_configs()
        results = {}
        
        # Filter out zero values for regression (optional)
        mask = y_train > 0
        X_train_reg = X_train[mask] if len(X_train.shape) > 1 else X_train
        y_train_reg = y_train[mask]
        
        for model_name, config in regression_models.items():
            if model_name == 'linear_regression':  # Skip placeholder
                continue
                
            print(f"\n🎯 Training {model_name}...")
            
            try:
                # Hyperparameter tuning
                if config['params']:
                    search = RandomizedSearchCV(
                        config['model'],
                        config['params'],
                        n_iter=n_iter,
                        cv=cv_folds,
                        scoring='r2',
                        random_state=self.random_state,
                        n_jobs=self.n_jobs,
                        verbose=0
                    )
                    search.fit(X_train_reg, y_train_reg)
                    best_model = search.best_estimator_
                    self.best_params[f'{model_name}_regression'] = search.best_params_
                else:
                    best_model = config['model']
                    best_model.fit(X_train_reg, y_train_reg)
                
                # Cross-validation score
                cv_scores = cross_val_score(best_model, X_train_reg, y_train_reg, cv=cv_folds, scoring='r2')
                self.cv_scores[f'{model_name}_regression'] = cv_scores
                
                # Test predictions
                y_pred = best_model.predict(X_test)
                
                # Metrics
                test_r2 = r2_score(y_test, y_pred)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                
                results[model_name] = {
                    'model': best_model,
                    'cv_score_mean': cv_scores.mean(),
                    'cv_score_std': cv_scores.std(),
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'predictions': y_pred
                }
                
                print(f"   ✅ CV R²: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
                print(f"   📊 Test R²: {test_r2:.4f}, RMSE: {test_rmse:.2f}")
                
            except Exception as e:
                print(f"   ❌ Error training {model_name}: {str(e)}")
                continue
        
        self.models['regression'] = results
        return results
    
    def train_multiclass_models(self, X_train, y_train, X_test, y_test, cv_folds=5, n_iter=15):
        """Train multiclass classification models"""
        print("\n🔄 Training multiclass classification models...")
        
        binary_models, _ = self.get_model_configs()
        results = {}
        
        # Use subset of models for multiclass (faster training)
        selected_models = ['random_forest', 'xgboost', 'lightgbm']
        
        for model_name in selected_models:
            if model_name not in binary_models:
                continue
                
            config = binary_models[model_name]
            print(f"\n🎯 Training {model_name} (multiclass)...")
            
            try:
                # Adjust model for multiclass
                if model_name == 'xgboost':
                    config['model'] = xgb.XGBClassifier(
                        random_state=self.random_state, 
                        n_jobs=self.n_jobs, 
                        eval_metric='mlogloss',
                        objective='multi:softprob'
                    )
                elif model_name == 'lightgbm':
                    config['model'] = lgb.LGBMClassifier(
                        random_state=self.random_state, 
                        n_jobs=self.n_jobs, 
                        verbose=-1,
                        objective='multiclass'
                    )
                
                # Hyperparameter tuning (reduced iterations for speed)
                if config['params']:
                    search = RandomizedSearchCV(
                        config['model'],
                        config['params'],
                        n_iter=n_iter,
                        cv=cv_folds,
                        scoring='accuracy',
                        random_state=self.random_state,
                        n_jobs=self.n_jobs,
                        verbose=0
                    )
                    search.fit(X_train, y_train)
                    best_model = search.best_estimator_
                    self.best_params[f'{model_name}_multiclass'] = search.best_params_
                else:
                    best_model = config['model']
                    best_model.fit(X_train, y_train)
                
                # Cross-validation score
                cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv_folds, scoring='accuracy')
                self.cv_scores[f'{model_name}_multiclass'] = cv_scores
                
                # Test predictions
                y_pred = best_model.predict(X_test)
                
                # Metrics
                from sklearn.metrics import accuracy_score
                test_accuracy = accuracy_score(y_test, y_pred)
                
                results[model_name] = {
                    'model': best_model,
                    'cv_score_mean': cv_scores.mean(),
                    'cv_score_std': cv_scores.std(),
                    'test_accuracy': test_accuracy,
                    'predictions': y_pred
                }
                
                print(f"   ✅ CV Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
                print(f"   📊 Test Accuracy: {test_accuracy:.4f}")
                
            except Exception as e:
                print(f"   ❌ Error training {model_name}: {str(e)}")
                continue
        
        self.models['multiclass'] = results
        return results
    
    def get_best_models(self):
        """Get best performing model for each task"""
        best_models = {}
        
        # Binary classification
        if 'binary' in self.models:
            best_binary = max(self.models['binary'].items(), 
                            key=lambda x: x[1]['test_auc'] if x[1]['test_auc'] else 0)
            best_models['binary'] = best_binary
        
        # Multiclass classification
        if 'multiclass' in self.models:
            best_multiclass = max(self.models['multiclass'].items(), 
                                key=lambda x: x[1]['test_accuracy'])
            best_models['multiclass'] = best_multiclass
        
        # Regression
        if 'regression' in self.models:
            best_regression = max(self.models['regression'].items(), 
                                key=lambda x: x[1]['test_r2'])
            best_models['regression'] = best_regression
        
        return best_models
    
    def save_models(self, filepath_prefix='trained_models'):
        """Save all trained models"""
        for task_type, models in self.models.items():
            for model_name, model_data in models.items():
                filepath = f"{filepath_prefix}_{task_type}_{model_name}.joblib"
                joblib.dump(model_data['model'], filepath)
                print(f"💾 Saved {task_type} {model_name} model to '{filepath}'")
        
        # Save best parameters and CV scores
        metadata = {
            'best_params': self.best_params,
            'cv_scores': self.cv_scores
        }
        joblib.dump(metadata, f"{filepath_prefix}_metadata.joblib")
        print(f"💾 Saved model metadata to '{filepath_prefix}_metadata.joblib'")
    
    def load_model(self, filepath):
        """Load a specific model"""
        return joblib.load(filepath)
    
    def print_model_summary(self):
        """Print summary of all trained models"""
        print("\n" + "="*60)
        print("🏆 MODEL TRAINING SUMMARY")
        print("="*60)
        
        for task_type, models in self.models.items():
            print(f"\n📊 {task_type.upper()} MODELS:")
            print("-" * 40)
            
            for model_name, results in models.items():
                print(f"\n🔹 {model_name}:")
                print(f"   CV Score: {results['cv_score_mean']:.4f} (±{results['cv_score_std']:.4f})")
                
                if task_type == 'binary' and results.get('test_auc'):
                    print(f"   Test AUC: {results['test_auc']:.4f}")
                elif task_type == 'multiclass' and results.get('test_accuracy'):
                    print(f"   Test Accuracy: {results['test_accuracy']:.4f}")
                elif task_type == 'regression':
                    print(f"   Test R²: {results['test_r2']:.4f}")
                    print(f"   Test RMSE: {results['test_rmse']:.2f}")
        
        # Best models
        best_models = self.get_best_models()
        if best_models:
            print(f"\n🥇 BEST MODELS:")
            for task_type, (model_name, results) in best_models.items():
                print(f"   {task_type}: {model_name}")

def main():
    """Demo advanced model training"""
    print("🚀 Advanced Model Training Demo")
    print("="*50)
    
    # Load preprocessed data
    try:
        from advanced_preprocessing import AdvancedPreprocessor
        
        # Load data
        df = pd.read_csv('customer_data_with_rfm.csv')
        
        # Preprocess
        preprocessor = AdvancedPreprocessor()
        X_processed, targets = preprocessor.fit_transform(df)
        splits = preprocessor.create_train_test_splits(X_processed, targets)
        
        # Initialize model trainer
        trainer = AdvancedModelTrainer()
        
        # Train models
        if 'binary' in targets:
            trainer.train_binary_models(
                splits['X_train'], splits['binary']['y_train'],
                splits['X_test'], splits['binary']['y_test']
            )
        
        if 'multiclass' in targets:
            trainer.train_multiclass_models(
                splits['X_train'], splits['multiclass']['y_train'],
                splits['X_test'], splits['multiclass']['y_test']
            )
        
        if 'regression' in targets:
            trainer.train_regression_models(
                splits['X_train'], splits['regression']['y_train'],
                splits['X_test'], splits['regression']['y_test']
            )
        
        # Print summary
        trainer.print_model_summary()
        
        # Save models
        trainer.save_models()
        
        return trainer
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Please ensure data is available and preprocessing is complete.")
        return None

if __name__ == "__main__":
    trainer = main()