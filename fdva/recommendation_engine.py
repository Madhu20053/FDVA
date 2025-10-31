"""
Product Recommendation Engine
Collaborative filtering and rules-based recommendations
"""
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

class ProductRecommendationEngine:
    def __init__(self):
        """Initialize recommendation engine"""
        self.customer_item_matrix = None
        self.item_similarity_matrix = None
        self.product_categories = None
        self.association_rules = None
        
    def prepare_data(self, df):
        """Prepare data for recommendation algorithms"""
        print("🔄 Preparing recommendation data...")
        
        # Create customer-item interaction matrix
        # For demo, we'll use product categories as items
        customers_with_purchases = df[df['will_purchase'] == True].copy()
        
        if len(customers_with_purchases) == 0:
            print("❌ No purchase data available for recommendations")
            return None
        
        # Create binary interaction matrix
        self.customer_item_matrix = pd.crosstab(
            customers_with_purchases['customer_id'], 
            customers_with_purchases['product_category']
        )
        
        # Fill NaN with 0 (no interaction)
        self.customer_item_matrix = self.customer_item_matrix.fillna(0)
        
        # Convert to binary (1 if purchased, 0 if not)
        self.customer_item_matrix = (self.customer_item_matrix > 0).astype(int)
        
        print(f"✅ Created interaction matrix: {self.customer_item_matrix.shape}")
        print(f"   Customers: {self.customer_item_matrix.shape[0]}")
        print(f"   Product categories: {self.customer_item_matrix.shape[1]}")
        
        return self.customer_item_matrix
    
    def calculate_item_similarity(self):
        """Calculate item-item similarity matrix"""
        if self.customer_item_matrix is None:
            print("❌ No interaction matrix available")
            return None
        
        print("🔄 Calculating item similarity...")
        
        # Calculate cosine similarity between items (product categories)
        item_matrix = self.customer_item_matrix.T  # Transpose to get items as rows
        self.item_similarity_matrix = cosine_similarity(item_matrix)
        
        # Convert to DataFrame for easier handling
        self.item_similarity_matrix = pd.DataFrame(
            self.item_similarity_matrix,
            index=self.customer_item_matrix.columns,
            columns=self.customer_item_matrix.columns
        )
        
        print("✅ Item similarity matrix calculated")
        return self.item_similarity_matrix
    
    def generate_association_rules(self, min_support=0.1, min_confidence=0.5):
        """Generate simple association rules (A -> B)"""
        if self.customer_item_matrix is None:
            return None
        
        print("🔄 Generating association rules...")
        
        rules = []
        items = self.customer_item_matrix.columns
        n_customers = len(self.customer_item_matrix)
        
        for item_a in items:
            for item_b in items:
                if item_a != item_b:
                    # Calculate support for A
                    support_a = self.customer_item_matrix[item_a].sum() / n_customers
                    
                    # Calculate support for A and B together
                    support_ab = ((self.customer_item_matrix[item_a] == 1) & 
                                 (self.customer_item_matrix[item_b] == 1)).sum() / n_customers
                    
                    # Calculate confidence (A -> B)
                    if support_a > 0:
                        confidence = support_ab / support_a
                        
                        # Only keep rules that meet minimum thresholds
                        if support_ab >= min_support and confidence >= min_confidence:
                            rules.append({
                                'antecedent': item_a,
                                'consequent': item_b,
                                'support': support_ab,
                                'confidence': confidence,
                                'lift': confidence / (self.customer_item_matrix[item_b].sum() / n_customers)
                            })
        
        self.association_rules = pd.DataFrame(rules)
        
        if len(self.association_rules) > 0:
            # Sort by confidence and lift
            self.association_rules = self.association_rules.sort_values(['confidence', 'lift'], ascending=False)
            print(f"✅ Generated {len(self.association_rules)} association rules")
        else:
            print("⚠️ No association rules found with current thresholds")
        
        return self.association_rules
    
    def recommend_for_customer(self, customer_id, n_recommendations=3):
        """Generate recommendations for a specific customer"""
        if self.customer_item_matrix is None or customer_id not in self.customer_item_matrix.index:
            return []
        
        customer_purchases = self.customer_item_matrix.loc[customer_id]
        purchased_items = customer_purchases[customer_purchases == 1].index.tolist()
        
        if not purchased_items:
            return self._get_popular_items(n_recommendations)
        
        recommendations = {}
        
        # Item-based collaborative filtering
        if self.item_similarity_matrix is not None:
            for item in purchased_items:
                similar_items = self.item_similarity_matrix[item].sort_values(ascending=False)
                
                for similar_item, similarity in similar_items.items():
                    if similar_item not in purchased_items and similarity > 0:
                        if similar_item not in recommendations:
                            recommendations[similar_item] = 0
                        recommendations[similar_item] += similarity
        
        # Association rules-based recommendations
        if self.association_rules is not None:
            for item in purchased_items:
                relevant_rules = self.association_rules[self.association_rules['antecedent'] == item]
                
                for _, rule in relevant_rules.iterrows():
                    consequent = rule['consequent']
                    if consequent not in purchased_items:
                        if consequent not in recommendations:
                            recommendations[consequent] = 0
                        recommendations[consequent] += rule['confidence'] * rule['lift']
        
        # Sort recommendations by score
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        
        return [item for item, score in sorted_recommendations[:n_recommendations]]
    
    def recommend_for_new_customer(self, customer_profile, n_recommendations=3):
        """Generate recommendations for a new customer based on profile"""
        # Simple demographic-based recommendations
        age = customer_profile.get('age', 35)
        income = customer_profile.get('income', 50000)
        
        # Age-based preferences
        if age < 30:
            base_recommendations = ['Electronics', 'Clothing', 'Books']
        elif age < 50:
            base_recommendations = ['Home', 'Electronics', 'Clothing']
        else:
            base_recommendations = ['Home', 'Books', 'Beauty']
        
        # Income-based adjustments
        if income > 70000:
            if 'Electronics' not in base_recommendations:
                base_recommendations.insert(0, 'Electronics')
        
        return base_recommendations[:n_recommendations]
    
    def _get_popular_items(self, n_items=3):
        """Get most popular items as fallback recommendations"""
        if self.customer_item_matrix is None:
            return ['Electronics', 'Clothing', 'Home'][:n_items]
        
        popularity = self.customer_item_matrix.sum().sort_values(ascending=False)
        return popularity.head(n_items).index.tolist()
    
    def get_recommendation_explanation(self, customer_id, recommendations):
        """Provide explanations for recommendations"""
        explanations = []
        
        if customer_id not in self.customer_item_matrix.index:
            return ["Based on popular products"]
        
        customer_purchases = self.customer_item_matrix.loc[customer_id]
        purchased_items = customer_purchases[customer_purchases == 1].index.tolist()
        
        for rec in recommendations:
            explanation = f"Recommended {rec}"
            
            # Check similarity-based reasons
            if self.item_similarity_matrix is not None:
                for purchased_item in purchased_items:
                    similarity = self.item_similarity_matrix.loc[purchased_item, rec]
                    if similarity > 0.3:  # Threshold for meaningful similarity
                        explanation += f" (similar to your {purchased_item} purchases)"
                        break
            
            # Check association rule reasons
            if self.association_rules is not None:
                for purchased_item in purchased_items:
                    relevant_rule = self.association_rules[
                        (self.association_rules['antecedent'] == purchased_item) & 
                        (self.association_rules['consequent'] == rec)
                    ]
                    if not relevant_rule.empty:
                        confidence = relevant_rule.iloc[0]['confidence']
                        explanation += f" (customers who bought {purchased_item} also bought this {confidence:.0%} of the time)"
                        break
            
            explanations.append(explanation)
        
        return explanations
    
    def evaluate_recommendations(self, test_customers=None):
        """Evaluate recommendation quality"""
        if self.customer_item_matrix is None:
            return {}
        
        # Simple evaluation: coverage and diversity
        all_items = set(self.customer_item_matrix.columns)
        
        if test_customers is None:
            test_customers = self.customer_item_matrix.index[:min(50, len(self.customer_item_matrix))]
        
        recommended_items = set()
        total_recommendations = 0
        
        for customer_id in test_customers:
            recs = self.recommend_for_customer(customer_id, n_recommendations=3)
            recommended_items.update(recs)
            total_recommendations += len(recs)
        
        coverage = len(recommended_items) / len(all_items) if all_items else 0
        avg_recommendations_per_customer = total_recommendations / len(test_customers) if test_customers else 0
        
        return {
            'coverage': coverage,
            'avg_recommendations_per_customer': avg_recommendations_per_customer,
            'unique_items_recommended': len(recommended_items),
            'total_items_available': len(all_items)
        }
    
    def create_recommendation_report(self, df):
        """Create comprehensive recommendation analysis report"""
        print("\n" + "="*60)
        print("🎯 RECOMMENDATION ENGINE ANALYSIS")
        print("="*60)
        
        # Prepare data
        self.prepare_data(df)
        
        if self.customer_item_matrix is None:
            print("❌ Cannot create recommendations without purchase data")
            return None
        
        # Calculate similarities and rules
        self.calculate_item_similarity()
        self.generate_association_rules()
        
        # Evaluation
        evaluation = self.evaluate_recommendations()
        
        print(f"\n📊 RECOMMENDATION SYSTEM METRICS:")
        print(f"   Coverage: {evaluation['coverage']:.2%}")
        print(f"   Avg recommendations per customer: {evaluation['avg_recommendations_per_customer']:.1f}")
        print(f"   Unique items recommended: {evaluation['unique_items_recommended']}")
        
        # Top association rules
        if self.association_rules is not None and len(self.association_rules) > 0:
            print(f"\n🔗 TOP ASSOCIATION RULES:")
            top_rules = self.association_rules.head(5)
            for _, rule in top_rules.iterrows():
                print(f"   {rule['antecedent']} → {rule['consequent']} "
                      f"(confidence: {rule['confidence']:.2%}, lift: {rule['lift']:.2f})")
        
        # Sample recommendations
        print(f"\n🎯 SAMPLE RECOMMENDATIONS:")
        sample_customers = self.customer_item_matrix.index[:3]
        
        for customer_id in sample_customers:
            recs = self.recommend_for_customer(customer_id, n_recommendations=3)
            explanations = self.get_recommendation_explanation(customer_id, recs)
            
            print(f"\n   Customer {customer_id}:")
            purchased = self.customer_item_matrix.loc[customer_id]
            purchased_items = purchased[purchased == 1].index.tolist()
            print(f"     Previously purchased: {', '.join(purchased_items)}")
            print(f"     Recommendations: {', '.join(recs)}")
        
        return {
            'interaction_matrix': self.customer_item_matrix,
            'similarity_matrix': self.item_similarity_matrix,
            'association_rules': self.association_rules,
            'evaluation': evaluation
        }

def main():
    """Demo recommendation engine"""
    print("🛒 Product Recommendation Engine Demo")
    print("="*50)
    
    try:
        # Load customer data
        df = pd.read_csv('customer_data_with_rfm.csv')
        print(f"📊 Loaded data for {len(df)} customers")
        
        # Initialize recommendation engine
        rec_engine = ProductRecommendationEngine()
        
        # Create comprehensive analysis
        results = rec_engine.create_recommendation_report(df)
        
        # Demo individual recommendations
        print(f"\n🔮 INDIVIDUAL RECOMMENDATION DEMO:")
        
        # New customer recommendation
        new_customer_profile = {
            'age': 28,
            'income': 65000,
            'location': 'urban'
        }
        
        new_customer_recs = rec_engine.recommend_for_new_customer(new_customer_profile)
        print(f"\nNew customer (age 28, income $65k):")
        print(f"Recommendations: {', '.join(new_customer_recs)}")
        
        return rec_engine, results
        
    except FileNotFoundError:
        print("❌ Customer data not found. Please run data generation first.")
        return None, None
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None, None

if __name__ == "__main__":
    rec_engine, results = main()