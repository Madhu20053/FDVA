"""
Advanced Customer Data Generator with Rich Features
Generates comprehensive customer dataset with behavioral patterns
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

class AdvancedCustomerDataGenerator:
    def __init__(self, n_customers=2000, random_seed=42):
        self.n_customers = n_customers
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        # Product categories with seasonal patterns
        self.categories = {
            'Electronics': {'base_price': 800, 'seasonality': [1.2, 0.9, 0.8, 1.1, 1.0, 0.9, 0.8, 0.9, 1.1, 1.3, 1.5, 1.4]},
            'Clothing': {'base_price': 150, 'seasonality': [0.8, 0.9, 1.2, 1.3, 1.1, 1.0, 0.7, 0.8, 1.1, 1.2, 1.4, 1.3]},
            'Home': {'base_price': 300, 'seasonality': [1.1, 1.0, 1.2, 1.3, 1.4, 1.2, 1.0, 0.9, 1.1, 1.2, 1.3, 1.2]},
            'Books': {'base_price': 25, 'seasonality': [1.0, 1.0, 1.1, 1.0, 0.9, 0.8, 0.7, 0.8, 1.3, 1.2, 1.1, 1.0]},
            'Sports': {'base_price': 120, 'seasonality': [0.8, 0.9, 1.2, 1.4, 1.5, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7]},
            'Beauty': {'base_price': 80, 'seasonality': [1.0, 1.2, 1.1, 1.0, 1.1, 1.0, 0.9, 0.9, 1.0, 1.1, 1.3, 1.4]}
        }
        
    def generate_customer_demographics(self):
        """Generate realistic customer demographics"""
        customers = []
        
        for i in range(self.n_customers):
            # Age with realistic distribution
            age_group = np.random.choice(['young', 'middle', 'senior'], p=[0.3, 0.5, 0.2])
            if age_group == 'young':
                age = np.random.normal(28, 5)
                age = max(18, min(35, age))
            elif age_group == 'middle':
                age = np.random.normal(45, 8)
                age = max(36, min(60, age))
            else:
                age = np.random.normal(68, 7)
                age = max(61, min(85, age))
            
            # Income correlated with age and education
            education_level = np.random.choice(['high_school', 'bachelor', 'master', 'phd'], 
                                             p=[0.3, 0.4, 0.25, 0.05])
            education_multiplier = {'high_school': 0.8, 'bachelor': 1.0, 'master': 1.3, 'phd': 1.6}
            
            base_income = 30000 + (age - 18) * 1200
            income = base_income * education_multiplier[education_level] * np.random.uniform(0.7, 1.5)
            income = max(20000, income)
            
            # Geographic location affects behavior
            location = np.random.choice(['urban', 'suburban', 'rural'], p=[0.4, 0.45, 0.15])
            location_income_mult = {'urban': 1.2, 'suburban': 1.0, 'rural': 0.8}
            income *= location_income_mult[location]
            
            customers.append({
                'customer_id': f'CUST_{i:05d}',
                'age': int(age),
                'income': int(income),
                'education': education_level,
                'location': location,
                'age_group': age_group
            })
        
        return pd.DataFrame(customers)
    
    def generate_behavioral_features(self, df):
        """Generate behavioral and engagement features"""
        # Digital engagement patterns
        df['email_opens_last_month'] = np.random.poisson(5, len(df))
        df['email_clicks_last_month'] = np.random.poisson(2, len(df))
        df['website_visits_last_month'] = np.random.poisson(8, len(df))
        df['mobile_app_usage_hours'] = np.random.exponential(2, len(df))
        
        # Purchase history
        df['total_purchases_lifetime'] = np.random.poisson(12, len(df))
        df['days_since_last_purchase'] = np.random.exponential(45, len(df))
        df['average_order_value'] = np.random.lognormal(5, 0.8)
        
        # Customer service interactions
        df['support_tickets_last_year'] = np.random.poisson(1, len(df))
        df['satisfaction_score'] = np.random.beta(8, 2) * 5  # Skewed towards higher satisfaction
        
        # Social media engagement
        df['social_media_follower'] = np.random.choice([0, 1], len(df), p=[0.7, 0.3])
        df['referrals_made'] = np.random.poisson(0.5, len(df))
        
        return df
    
    def generate_rfm_features(self, df):
        """Generate RFM (Recency, Frequency, Monetary) features"""
        # Recency (days since last purchase)
        df['recency'] = df['days_since_last_purchase']
        
        # Frequency (purchase frequency)
        df['frequency'] = df['total_purchases_lifetime'] / np.maximum(1, df['days_since_last_purchase'] / 30)
        
        # Monetary (average spending)
        df['monetary'] = df['average_order_value']
        
        # RFM Scores (1-5 scale)
        df['recency_score'] = pd.qcut(df['recency'], 5, labels=[5,4,3,2,1])  # Lower recency = higher score
        df['frequency_score'] = pd.qcut(df['frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
        df['monetary_score'] = pd.qcut(df['monetary'].rank(method='first'), 5, labels=[1,2,3,4,5])
        
        # Combined RFM Score
        df['rfm_score'] = (df['recency_score'].astype(int) + 
                          df['frequency_score'].astype(int) + 
                          df['monetary_score'].astype(int)) / 3
        
        return df
    
    def generate_seasonal_features(self, df):
        """Generate seasonal and time-based features"""
        # Current month for seasonality
        current_month = np.random.randint(1, 13, len(df))
        df['current_month'] = current_month
        df['is_holiday_season'] = ((current_month >= 11) | (current_month <= 1)).astype(int)
        df['is_summer'] = ((current_month >= 6) & (current_month <= 8)).astype(int)
        
        # Day of week preference
        df['preferred_shopping_day'] = np.random.choice(['weekday', 'weekend'], len(df), p=[0.6, 0.4])
        
        return df
    
    def generate_targets(self, df):
        """Generate target variables with realistic relationships"""
        targets = []
        
        for _, customer in df.iterrows():
            # Purchase probability based on multiple factors
            base_prob = 0.3
            
            # Age influence
            if customer['age_group'] == 'middle':
                base_prob += 0.2
            elif customer['age_group'] == 'senior':
                base_prob += 0.1
            
            # Income influence
            income_factor = min(0.3, (customer['income'] - 30000) / 100000)
            base_prob += income_factor
            
            # Engagement influence
            engagement_score = (customer['email_opens_last_month'] + 
                              customer['website_visits_last_month'] + 
                              customer['mobile_app_usage_hours']) / 20
            base_prob += min(0.2, engagement_score)
            
            # RFM influence
            base_prob += (customer['rfm_score'] - 3) * 0.1
            
            # Seasonal influence
            if customer['is_holiday_season']:
                base_prob += 0.15
            
            # Satisfaction influence
            base_prob += (customer['satisfaction_score'] - 3) * 0.05
            
            # Cap probability
            purchase_prob = min(0.95, max(0.05, base_prob))
            will_purchase = np.random.random() < purchase_prob
            
            if will_purchase:
                # Determine category based on demographics and season
                category_probs = self._get_category_probabilities(customer)
                category = np.random.choice(list(self.categories.keys()), p=category_probs)
                
                # Calculate spending amount
                base_price = self.categories[category]['base_price']
                seasonal_mult = self.categories[category]['seasonality'][customer['current_month'] - 1]
                income_mult = 1 + (customer['income'] - 50000) / 200000
                rfm_mult = customer['rfm_score'] / 3
                
                spending = base_price * seasonal_mult * income_mult * rfm_mult * np.random.uniform(0.5, 2.0)
                spending = max(10, spending)  # Minimum spending
            else:
                category = 'No_Purchase'
                spending = 0
            
            targets.append({
                'will_purchase': will_purchase,
                'product_category': category,
                'spending_amount': round(spending, 2),
                'purchase_probability': purchase_prob
            })
        
        target_df = pd.DataFrame(targets)
        return pd.concat([df, target_df], axis=1)
    
    def _get_category_probabilities(self, customer):
        """Get category probabilities based on customer characteristics"""
        base_probs = [0.2, 0.2, 0.15, 0.1, 0.15, 0.2]  # Electronics, Clothing, Home, Books, Sports, Beauty
        
        # Age-based preferences
        if customer['age_group'] == 'young':
            base_probs[0] += 0.1  # Electronics
            base_probs[1] += 0.1  # Clothing
            base_probs[4] += 0.05  # Sports
        elif customer['age_group'] == 'middle':
            base_probs[2] += 0.15  # Home
            base_probs[0] += 0.05  # Electronics
        else:  # senior
            base_probs[3] += 0.1  # Books
            base_probs[2] += 0.1  # Home
            base_probs[5] += 0.05  # Beauty
        
        # Income-based preferences
        if customer['income'] > 70000:
            base_probs[0] += 0.1  # Electronics
            base_probs[2] += 0.05  # Home
        
        # Normalize probabilities
        total = sum(base_probs)
        return [p/total for p in base_probs]
    
    def generate_complete_dataset(self):
        """Generate complete customer dataset with all features"""
        print("🔄 Generating comprehensive customer dataset...")
        
        # Generate base demographics
        df = self.generate_customer_demographics()
        print(f"✅ Generated demographics for {len(df)} customers")
        
        # Add behavioral features
        df = self.generate_behavioral_features(df)
        print("✅ Added behavioral features")
        
        # Add RFM features
        df = self.generate_rfm_features(df)
        print("✅ Added RFM features")
        
        # Add seasonal features
        df = self.generate_seasonal_features(df)
        print("✅ Added seasonal features")
        
        # Generate targets
        df = self.generate_targets(df)
        print("✅ Generated target variables")
        
        print(f"📊 Final dataset shape: {df.shape}")
        print(f"📈 Purchase rate: {df['will_purchase'].mean():.2%}")
        
        return df

if __name__ == "__main__":
    generator = AdvancedCustomerDataGenerator(n_customers=2000)
    df = generator.generate_complete_dataset()
    df.to_csv('advanced_customer_data.csv', index=False)
    print("💾 Dataset saved as 'advanced_customer_data.csv'")