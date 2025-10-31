"""
Model Evaluation and Explainability with SHAP
Comprehensive evaluation metrics and SHAP explanations
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                           roc_curve, precision_recall_curve, mean_squared_error, 
                           r2_score, mean_absolute_error)
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self, models, X_test, y_test, feature_names=None):
        """
        Initialize model evaluator with SHAP explainability
        
        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test targets
            feature_names: List of feature names
        """
        self.models = models
        self.X_test = X_test
        self.y_test = y_test
        self.feature_names = feature_names or [f'feature_{i}' for i in range(X_test.shape[1])]
        self.shap_values = {}
        self.explainers = {}
        
    def evaluate_binary_classification(self, model_results, task_name='Binary Classification'):
        """Comprehensive binary classification evaluation"""
        print(f"\n📊 {task_name.upper()} EVALUATION")
        print("="*50)
        
        evaluation_results = {}
        
        for model_name, results in model_results.items():
            print(f"\n🔹 {model_name}:")
            
            model = results['model']
            y_pred = results['predictions']
            y_pred_proba = results.get('probabilities')
            
            # Basic metrics
            print(classification_report(self.y_test, y_pred, target_names=['No Purchase', 'Purchase']))
            
            # AUC Score
            if y_pred_proba is not None:
                auc_score = roc_auc_score(self.y_test, y_pred_proba)
                print(f"AUC Score: {auc_score:.4f}")
            
            evaluation_results[model_name] = {
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'auc_score': auc_score if y_pred_proba is not None else None
            }
        
        return evaluation_results
    
    def evaluate_regression(self, model_results, task_name='Regression'):
        """Comprehensive regression evaluation"""
        print(f"\n📊 {task_name.upper()} EVALUATION")
        print("="*50)
        
        evaluation_results = {}
        
        for model_name, results in model_results.items():
            print(f"\n🔹 {model_name}:")
            
            y_pred = results['predictions']
            
            # Regression metrics
            r2 = r2_score(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            mae = mean_absolute_error(self.y_test, y_pred)
            
            print(f"R² Score: {r2:.4f}")
            print(f"RMSE: {rmse:.2f}")
            print(f"MAE: {mae:.2f}")
            
            # Additional metrics
            mape = np.mean(np.abs((self.y_test - y_pred) / np.maximum(self.y_test, 1))) * 100
            print(f"MAPE: {mape:.2f}%")
            
            evaluation_results[model_name] = {
                'predictions': y_pred,
                'r2_score': r2,
                'rmse': rmse,
                'mae': mae,
                'mape': mape
            }
        
        return evaluation_results
    
    def create_shap_explanations(self, model, model_name, task_type='binary', max_samples=100):
        """Create SHAP explanations for model interpretability"""
        print(f"\n🔍 Creating SHAP explanations for {model_name}...")
        
        try:
            # Sample data for SHAP (for performance)
            if len(self.X_test) > max_samples:
                sample_idx = np.random.choice(len(self.X_test), max_samples, replace=False)
                X_sample = self.X_test[sample_idx]
            else:
                X_sample = self.X_test
            
            # Choose appropriate explainer
            if hasattr(model, 'predict_proba'):  # Tree-based models
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
                
                # For binary classification, use positive class
                if task_type == 'binary' and isinstance(shap_values, list):
                    shap_values = shap_values[1]
                    
            else:  # Linear models or others
                explainer = shap.LinearExplainer(model, self.X_test[:100])  # Background sample
                shap_values = explainer.shap_values(X_sample)
            
            self.explainers[model_name] = explainer
            self.shap_values[model_name] = {
                'values': shap_values,
                'data': X_sample,
                'feature_names': self.feature_names
            }
            
            print(f"✅ SHAP explanations created for {model_name}")
            return shap_values, X_sample
            
        except Exception as e:
            print(f"❌ Error creating SHAP explanations for {model_name}: {str(e)}")
            return None, None
    
    def plot_shap_summary(self, model_name, save_path=None, max_display=20):
        """Create SHAP summary plots"""
        if model_name not in self.shap_values:
            print(f"❌ No SHAP values available for {model_name}")
            return
        
        shap_data = self.shap_values[model_name]
        
        try:
            # Summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_data['values'], 
                shap_data['data'], 
                feature_names=shap_data['feature_names'][:max_display],
                max_display=max_display,
                show=False
            )
            
            if save_path:
                plt.savefig(f"{save_path}_{model_name}_shap_summary.png", 
                           dpi=300, bbox_inches='tight')
            plt.show()
            
            # Feature importance plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(
                shap_data['values'], 
                shap_data['data'], 
                feature_names=shap_data['feature_names'][:max_display],
                plot_type="bar",
                max_display=max_display,
                show=False
            )
            
            if save_path:
                plt.savefig(f"{save_path}_{model_name}_shap_importance.png", 
                           dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"📊 SHAP plots created for {model_name}")
            
        except Exception as e:
            print(f"❌ Error creating SHAP plots for {model_name}: {str(e)}")
    
    def create_evaluation_dashboard(self, all_results, save_path='evaluation_dashboard.png'):
        """Create comprehensive evaluation dashboard"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Model Evaluation Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Model Performance Comparison (Binary)
        if 'binary' in all_results:
            binary_results = all_results['binary']
            model_names = list(binary_results.keys())
            auc_scores = [results.get('auc_score', 0) for results in binary_results.values()]
            
            axes[0,0].bar(model_names, auc_scores, color='skyblue', alpha=0.7)
            axes[0,0].set_title('Binary Classification - AUC Scores')
            axes[0,0].set_ylabel('AUC Score')
            axes[0,0].tick_params(axis='x', rotation=45)
            axes[0,0].set_ylim(0, 1)
        
        # 2. ROC Curves
        if 'binary' in all_results:
            for model_name, results in binary_results.items():
                if results.get('probabilities') is not None:
                    fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
                    auc = results.get('auc_score', 0)
                    axes[0,1].plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})')
            
            axes[0,1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            axes[0,1].set_xlabel('False Positive Rate')
            axes[0,1].set_ylabel('True Positive Rate')
            axes[0,1].set_title('ROC Curves')
            axes[0,1].legend()
        
        # 3. Confusion Matrix (Best Binary Model)
        if 'binary' in all_results:
            best_model = max(binary_results.items(), key=lambda x: x[1].get('auc_score', 0))
            cm = confusion_matrix(self.y_test, best_model[1]['predictions'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,2])
            axes[0,2].set_title(f'Confusion Matrix - {best_model[0]}')
            axes[0,2].set_ylabel('Actual')
            axes[0,2].set_xlabel('Predicted')
        
        # 4. Regression Performance
        if 'regression' in all_results:
            reg_results = all_results['regression']
            model_names = list(reg_results.keys())
            r2_scores = [results.get('r2_score', 0) for results in reg_results.values()]
            
            axes[1,0].bar(model_names, r2_scores, color='lightcoral', alpha=0.7)
            axes[1,0].set_title('Regression - R² Scores')
            axes[1,0].set_ylabel('R² Score')
            axes[1,0].tick_params(axis='x', rotation=45)
        
        # 5. Actual vs Predicted (Best Regression Model)
        if 'regression' in all_results:
            best_reg_model = max(reg_results.items(), key=lambda x: x[1].get('r2_score', 0))
            y_pred = best_reg_model[1]['predictions']
            
            axes[1,1].scatter(self.y_test, y_pred, alpha=0.6)
            axes[1,1].plot([self.y_test.min(), self.y_test.max()], 
                          [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
            axes[1,1].set_xlabel('Actual Values')
            axes[1,1].set_ylabel('Predicted Values')
            axes[1,1].set_title(f'Actual vs Predicted - {best_reg_model[0]}')
        
        # 6. Feature Importance (if available)
        if hasattr(self, 'feature_importance'):
            top_features = self.feature_importance.head(10)
            axes[1,2].barh(range(len(top_features)), top_features.values)
            axes[1,2].set_yticks(range(len(top_features)))
            axes[1,2].set_yticklabels(top_features.index)
            axes[1,2].set_title('Top 10 Feature Importance')
            axes[1,2].set_xlabel('Importance')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📊 Evaluation dashboard saved as '{save_path}'")
    
    def generate_model_insights(self, all_results):
        """Generate business insights from model results"""
        insights = []
        
        # Binary classification insights
        if 'binary' in all_results:
            best_binary = max(all_results['binary'].items(), 
                            key=lambda x: x[1].get('auc_score', 0))
            insights.append(f"🎯 Best binary classifier: {best_binary[0]} (AUC: {best_binary[1].get('auc_score', 0):.3f})")
        
        # Regression insights
        if 'regression' in all_results:
            best_regression = max(all_results['regression'].items(), 
                                key=lambda x: x[1].get('r2_score', 0))
            insights.append(f"💰 Best spending predictor: {best_regression[0]} (R²: {best_regression[1].get('r2_score', 0):.3f})")
        
        # Feature importance insights
        if hasattr(self, 'feature_importance'):
            top_feature = self.feature_importance.index[0]
            insights.append(f"🔑 Most important feature: {top_feature}")
        
        return insights
    
    def save_evaluation_results(self, all_results, filepath='evaluation_results.joblib'):
        """Save evaluation results"""
        evaluation_data = {
            'results': all_results,
            'shap_values': self.shap_values,
            'feature_names': self.feature_names
        }
        
        joblib.dump(evaluation_data, filepath)
        print(f"💾 Evaluation results saved to '{filepath}'")

def main():
    """Demo model evaluation and explainability"""
    print("🔍 Model Evaluation and Explainability Demo")
    print("="*50)
    
    try:
        # Load trained models and data
        from advanced_models import AdvancedModelTrainer
        from advanced_preprocessing import AdvancedPreprocessor
        
        # This would typically load saved models and data
        print("📂 Loading models and data...")
        
        # For demo, we'll create a simple example
        # In practice, you'd load your actual trained models
        
        print("✅ Demo completed! Run the full pipeline to see complete evaluation.")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Please ensure models are trained and data is available.")

if __name__ == "__main__":
    main()