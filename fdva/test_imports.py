"""Test imports for debugging"""
try:
    from rfm_feature_engineering import RFMAnalyzer
    print("✅ RFMAnalyzer import successful")
    
    # Test instantiation
    analyzer = RFMAnalyzer()
    print("✅ RFMAnalyzer instantiation successful")
    
except Exception as e:
    print(f"❌ Import error: {e}")
    import traceback
    traceback.print_exc()

try:
    from advanced_data_generator import AdvancedCustomerDataGenerator
    print("✅ AdvancedCustomerDataGenerator import successful")
except Exception as e:
    print(f"❌ AdvancedCustomerDataGenerator import error: {e}")

try:
    from advanced_preprocessing import AdvancedPreprocessor
    print("✅ AdvancedPreprocessor import successful")
except Exception as e:
    print(f"❌ AdvancedPreprocessor import error: {e}")

print("Import test completed")