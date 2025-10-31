"""
Advanced Customer Purchase Prediction Pipeline
Complete ML pipeline with all 9 advanced features
"""
import os
import sys
from datetime import datetime

# Import all modules
from advanced_data_generator import AdvancedCustomerDataGenerator
from rfm_feature_engineering import RFMAnalyzer
from advanced_preprocessing import AdvancedPreprocessor
from advanced_models import AdvancedModelTrainer
from evaluate_and_explain import ModelEvaluator
from recommendation_engine import ProductRecommendationEngine

def run_complete_pipeline(n_customers=2000, quick_mode=False):
    """
    Run the complete advanced ML pipeline
    
    Args:
        n_customers: Number of customers to generate
        quick_mode: If True, use reduced iterations for faster execution
    """
    print("🚀 ADVANCED CUSTOMER PURCHASE PREDICTION PIPELINE")
    print("="*70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Customers: {n_customers}")
    print(f"Quick mode: {'ON' if quick_mode else 'OFF'}")
    print("="*70)
    
    results = {}
    
    try:
        # Step 1: Advanced Data Generation
        print("\n🔄 STEP 1: ADVANCED DATA GENERATION")
        print("-" * 50)
        
        if not os.path.exists('advanced_customer_data.csv'):
            generator = AdvancedCustomerDataGenerator(n_customers=n_customers)
            df = generator.generate_complete_dataset()
            df.to_csv('advanced_customer_data.csv', index=False)
            print(f"✅ Generated advanced dataset with {len(df)} customers")
        else:
            print("📊 Loading existing advanced customer data...")
            import pandas as pd
            df = pd.read_csv('advanced_customer_data.csv')
            print(f"✅ Loaded {len(df)} customer records")
        
        results['data'] = df
        
        # Step 2: RFM Feature Engineering
        print("\n🔄 STEP 2: RFM FEATURE ENGINEERING")
        print("-" * 50)
        
        rfm_analyzer = RFMAnalyzer()
        df_with_rfm = rfm_analyzer.calculate_rfm_features(df)
        
        # Create RFM visualizations
        rfm_analyzer.visualize_rfm_analysis(df_with_rfm, 'rfm_analysis_dashboard.png')
        
        # Save enhanced dataset
        df_with_rfm.to_csv('customer_data_with_rfm.csv', index=False)
        
        # Get RFM summary
        rfm_summary = rfm_analyzer.get_rfm_summary(df_with_rfm)
        results['rfm_analysis'] = rfm_summary
        
        print(f"✅ RFM analysis completed")
        print(f"   Average RFM Score: {rfm_summary['avg_rfm_score']:.2f}")
        print(f"   High Value Customers: {rfm_summary['high_value_customers']}")
        print(f"   At Risk Customers: {rfm_summary['at_risk_customers']}")
        
        # Step 3: Advanced Preprocessing Pipeline
        print("\n🔄 STEP 3: ADVANCED PREPROCESSING PIPELINE")
        print("-" * 50)
        
        preprocessor = AdvancedPreprocessor(target_column='will_purchase')
        X_processed, targets = preprocessor.fit_transform(df_with_rfm)
        splits = preprocessor.create_train_test_splits(X_processed, targets)
        
        # Save preprocessing pipeline
        preprocessor.save_pipeline('preprocessing_pipeline.joblib')
        
        results['preprocessing'] = {
            'original_features': df_with_rfm.shape[1] - 3,
            'processed_features': X_processed.shape[1],
            'targets': list(targets.keys())
        }
        
        print(f"✅ Preprocessing completed")
        print(f"   Original features: {results['preprocessing']['original_features']}")
        print(f"   Processed features: {results['preprocessing']['processed_features']}")
        print(f"   Available targets: {results['preprocessing']['targets']}")
        
        # Step 4: Advanced Model Training with Hyperparameter Tuning
        print("\n🔄 STEP 4: ADVANCED MODEL TRAINING")
        print("-" * 50)
        
        trainer = AdvancedModelTrainer()
        
        # Set iterations based on mode
        n_iter = 10 if quick_mode else 20
        cv_folds = 3 if quick_mode else 5
        
        # Train binary classification models
        if 'binary' in targets:
            print("🎯 Training binary classification models...")
            trainer.train_binary_models(
                splits['X_train'], splits['binary']['y_train'],
                splits['X_test'], splits['binary']['y_test'],
                cv_folds=cv_folds, n_iter=n_iter
            )
        
        # Train multiclass models (reduced for speed)
        if 'multiclass' in targets:
            print("🎯 Training multiclass classification models...")
            trainer.train_multiclass_models(
                splits['X_train'], splits['multiclass']['y_train'],
                splits['X_test'], splits['multiclass']['y_test'],
                cv_folds=cv_folds, n_iter=n_iter//2
            )
        
        # Train regression models
        if 'regression' in targets:
            print("🎯 Training regression models...")
            trainer.train_regression_models(
                splits['X_train'], splits['regression']['y_train'],
                splits['X_test'], splits['regression']['y_test'],
                cv_folds=cv_folds, n_iter=n_iter
            )
        
        # Save all models
        trainer.save_models('trained_models')
        
        # Get best models
        best_models = trainer.get_best_models()
        results['best_models'] = best_models
        
        # Print model summary
        trainer.print_model_summary()
        
        # Step 5: Model Evaluation and SHAP Explainability
        print("\n🔄 STEP 5: MODEL EVALUATION & EXPLAINABILITY")
        print("-" * 50)
        
        # Initialize evaluator
        evaluator = ModelEvaluator(
            trainer.models, 
            splits['X_test'], 
            splits['binary']['y_test'] if 'binary' in targets else None,
            preprocessor.get_feature_importance_names()
        )
        
        # Evaluate models and create SHAP explanations
        all_evaluation_results = {}
        
        if 'binary' in trainer.models:
            binary_results = evaluator.evaluate_binary_classification(trainer.models['binary'])
            all_evaluation_results['binary'] = binary_results
            
            # Create SHAP explanations for best binary model
            if best_models.get('binary'):
                best_binary_name, best_binary_data = best_models['binary']
                evaluator.create_shap_explanations(
                    best_binary_data['model'], 
                    best_binary_name, 
                    'binary'
                )
        
        # Create evaluation dashboard
        evaluator.create_evaluation_dashboard(all_evaluation_results, 'evaluation_dashboard.png')
        
        # Save evaluation results
        evaluator.save_evaluation_results(all_evaluation_results, 'evaluation_results.joblib')
        
        results['evaluation'] = all_evaluation_results
        
        print("✅ Model evaluation completed")
        
        # Step 6: Recommendation Engine
        print("\n🔄 STEP 6: RECOMMENDATION ENGINE")
        print("-" * 50)
        
        rec_engine = ProductRecommendationEngine()
        rec_results = rec_engine.create_recommendation_report(df_with_rfm)
        
        results['recommendations'] = rec_results
        
        print("✅ Recommendation engine completed")
        
        # Step 7: Generate Business Insights
        print("\n🔄 STEP 7: BUSINESS INSIGHTS GENERATION")
        print("-" * 50)
        
        insights = generate_business_insights(results)
        results['insights'] = insights
        
        print("✅ Business insights generated")
        
        # Final Summary
        print("\n" + "="*70)
        print("🏆 PIPELINE EXECUTION SUMMARY")
        print("="*70)
        
        print(f"✅ Data Generation: {len(df)} customers with {df.shape[1]} features")
        print(f"✅ RFM Analysis: {len(rfm_summary['segment_distribution'])} customer segments")
        print(f"✅ Preprocessing: {X_processed.shape[1]} processed features")
        print(f"✅ Model Training: {len(trainer.models)} model types trained")
        
        if best_models:
            print(f"✅ Best Models:")
            for task_type, (model_name, model_data) in best_models.items():
                score_key = 'test_auc' if task_type == 'binary' else 'test_accuracy' if task_type == 'multiclass' else 'test_r2'
                score = model_data.get(score_key, 0)
                print(f"   • {task_type.title()}: {model_name} ({score:.3f})")
        
        print(f"✅ Evaluation: Comprehensive metrics and SHAP explanations")
        print(f"✅ Recommendations: {rec_results['evaluation']['unique_items_recommended'] if rec_results else 0} unique items")
        
        print(f"\n📁 Generated Files:")
        files = [
            'advanced_customer_data.csv',
            'customer_data_with_rfm.csv',
            'preprocessing_pipeline.joblib',
            'trained_models_*.joblib',
            'rfm_analysis_dashboard.png',
            'evaluation_dashboard.png',
            'evaluation_results.joblib'
        ]
        for file in files:
            print(f"   • {file}")
        
        print(f"\n🎯 Next Steps:")
        print(f"   • Run Streamlit app: streamlit run streamlit_app.py")
        print(f"   • Load models for production inference")
        print(f"   • Implement real-time scoring pipeline")
        
        print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return results
        
    except Exception as e:
        print(f"\n❌ Pipeline failed at step: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def generate_business_insights(results):
    """Generate comprehensive business insights from pipeline results"""
    insights = {
        'executive_summary': [],
        'model_performance': {},
        'customer_segments': {},
        'recommendations': [],
        'roi_projections': {}
    }
    
    # Executive summary
    if 'best_models' in results:
        for task_type, (model_name, model_data) in results['best_models'].items():
            score_key = 'test_auc' if task_type == 'binary' else 'test_accuracy' if task_type == 'multiclass' else 'test_r2'
            score = model_data.get(score_key, 0)
            insights['executive_summary'].append(
                f"Best {task_type} model: {model_name} ({score:.1%} performance)"
            )
    
    # Customer segments insights
    if 'rfm_analysis' in results:
        rfm_data = results['rfm_analysis']
        insights['customer_segments'] = {
            'total_customers': rfm_data['total_customers'],
            'high_value_customers': rfm_data['high_value_customers'],
            'at_risk_customers': rfm_data['at_risk_customers'],
            'avg_clv': rfm_data['avg_clv']
        }
    
    # Strategic recommendations
    insights['recommendations'] = [
        "Implement predictive customer scoring using best performing models",
        "Focus retention campaigns on at-risk high-value customers",
        "Develop segment-specific marketing strategies",
        "Use recommendation engine for cross-selling opportunities",
        "Monitor model performance and retrain quarterly"
    ]
    
    return insights

def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Advanced Customer Purchase Prediction Pipeline')
    parser.add_argument('--customers', type=int, default=2000, help='Number of customers to generate')
    parser.add_argument('--quick', action='store_true', help='Quick mode with reduced iterations')
    parser.add_argument('--streamlit', action='store_true', help='Launch Streamlit app after pipeline')
    
    args = parser.parse_args()
    
    # Run the complete pipeline
    results = run_complete_pipeline(n_customers=args.customers, quick_mode=args.quick)
    
    if results is None:
        print("❌ Pipeline execution failed")
        sys.exit(1)
    
    # Launch Streamlit app if requested
    if args.streamlit:
        print("\n🚀 Launching Streamlit app...")
        os.system("streamlit run streamlit_app.py")
    
    return results

if __name__ == "__main__":
    results = main()