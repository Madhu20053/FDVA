# Setup Guide - Customer Purchase Prediction System

Complete setup instructions for the Advanced Customer Purchase Prediction System.

## 📋 Prerequisites

- **Python**: 3.8 or higher
- **pip**: Latest version
- **Git**: For cloning the repository
- **Virtual Environment**: Recommended

## 🚀 Quick Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/customer-purchase-prediction.git
cd customer-purchase-prediction
```

### 2. Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python test_imports.py
```

## 🎯 Running the System

### Option 1: Streamlit Web Interface (Recommended)
```bash
python -m streamlit run streamlit_app.py
```
Then open your browser to `http://localhost:8501`

### Option 2: Complete Pipeline
```bash
# Full pipeline with 2000 customers
python run_analysis.py --customers 2000

# Quick mode (faster execution)
python run_analysis.py --customers 1000 --quick

# With Streamlit launch
python run_analysis.py --streamlit
```

### Option 3: Individual Components
```bash
# Generate data
python advanced_data_generator.py

# RFM analysis
python rfm_feature_engineering.py

# Preprocessing
python advanced_preprocessing.py

# Train models
python advanced_models.py

# Recommendations
python recommendation_engine.py

# Complete demo
python demo_complete_system.py
```

## 📦 Dependencies

### Core Libraries
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning
- **xgboost**: Gradient boosting
- **lightgbm**: Gradient boosting
- **matplotlib**: Plotting
- **seaborn**: Statistical visualizations
- **plotly**: Interactive charts

### Advanced Features
- **shap**: Model explainability
- **streamlit**: Web interface
- **joblib**: Model persistence

### Optional
- **jupyter**: Notebook interface
- **optuna**: Advanced hyperparameter tuning

## 🔧 Configuration

### Environment Variables (Optional)
Create a `.env` file:
```bash
# Data settings
N_CUSTOMERS=2000
RANDOM_SEED=42

# Model settings
CV_FOLDS=5
N_ITER=20

# Streamlit settings
STREAMLIT_PORT=8501
```

### Custom Settings
Edit `run_analysis.py` to customize:
- Number of customers
- Model parameters
- Feature engineering options
- Output paths

## 🐛 Troubleshooting

### Issue: Import Errors
```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Check Python version
python --version  # Should be 3.8+
```

### Issue: Streamlit Not Found
```bash
# Install Streamlit explicitly
pip install streamlit

# Run with Python module
python -m streamlit run streamlit_app.py
```

### Issue: Model Training Fails
```bash
# Use quick mode
python run_analysis.py --quick

# Check available memory
# Reduce n_customers if needed
```

### Issue: Port Already in Use
```bash
# Use different port
streamlit run streamlit_app.py --server.port 8502
```

## 📊 Data Files

After first run, you'll have:
- `advanced_customer_data.csv` - Generated dataset
- `customer_data_with_rfm.csv` - RFM-enhanced data
- `preprocessing_pipeline.joblib` - Preprocessing pipeline
- `trained_models_*.joblib` - Trained ML models
- `rfm_analysis_dashboard.png` - RFM visualizations

## 🔄 Updating

```bash
# Pull latest changes
git pull origin main

# Update dependencies
pip install --upgrade -r requirements.txt

# Clear cache (if needed)
rm -rf __pycache__
rm *.joblib
```

## 🧪 Testing

```bash
# Test imports
python test_imports.py

# Run quick demo
python demo_complete_system.py

# Verify Streamlit
python -m streamlit run streamlit_app.py
```

## 📱 Platform-Specific Notes

### Windows
- Use `python` instead of `python3`
- Use `\` for paths instead of `/`
- Activate venv: `venv\Scripts\activate`

### macOS/Linux
- Use `python3` and `pip3`
- Use `/` for paths
- Activate venv: `source venv/bin/activate`
- May need `sudo` for some installations

## 🚀 Production Deployment

### Docker (Coming Soon)
```bash
docker build -t customer-prediction .
docker run -p 8501:8501 customer-prediction
```

### Cloud Deployment
- **AWS**: Use SageMaker or EC2
- **Google Cloud**: Use AI Platform or Compute Engine
- **Azure**: Use ML Studio or App Service
- **Heroku**: Use Streamlit deployment

## 💡 Tips

1. **Start with Streamlit**: Easiest way to explore the system
2. **Use Quick Mode**: For faster testing and development
3. **Check Logs**: Look at console output for debugging
4. **Save Models**: Models are automatically saved as `.joblib` files
5. **Backup Data**: Keep copies of generated datasets

## 📚 Next Steps

1. ✅ Complete setup
2. 📊 Generate sample data
3. 🔧 Run preprocessing
4. 🤖 Train models
5. 🔮 Make predictions
6. 📈 Explore insights

## 🆘 Getting Help

- **Issues**: Open a GitHub issue
- **Documentation**: Check README.md and SYSTEM_SUMMARY.md
- **Examples**: See demo_complete_system.py
- **Community**: Join discussions

---

**Setup complete! Start exploring your ML-powered customer analytics system!** 🎉