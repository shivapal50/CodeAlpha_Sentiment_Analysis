import pandas as pd
import numpy as np
import re
import string
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)

class SentimentAnalyzer:
    """Complete Sentiment Analysis Pipeline"""
    
    def __init__(self):
        """Initialize analyzer with sample data"""
        print("=" * 60)
        print("🧠 SENTIMENT ANALYSIS DASHBOARD")
        print("=" * 60)
        
        self.vader = SentimentIntensityAnalyzer()
        self.create_sample_data()
        self.create_output_folder()
    
    def create_output_folder(self):
        """Create folder for output files"""
        import os
        if not os.path.exists('sentiment_output'):
            os.makedirs('sentiment_output')
        print("📁 Output folder: sentiment_output/")
    
    def create_sample_data(self):
        """Generate sample product reviews"""
        print("\n📝 Generating Sample Reviews...")
        
        # Sample reviews - mix of positive, negative, neutral
        reviews = [
            # Positive Reviews
            "This product is absolutely amazing! Best purchase I've ever made.",
            "I love this product! It exceeded all my expectations.",
            "Excellent quality and very durable. Highly recommend!",
            "This is a game changer! Works perfectly and looks great.",
            "Fantastic product! Customer service was also very helpful.",
            "Best investment ever! My life has become so much easier.",
            "Absolutely love it! Will definitely buy again.",
            "Perfect! Exactly what I was looking for.",
            "Great value for money. Highly satisfied with the purchase.",
            "Outstanding product! Exceeded all expectations.",
            "Love it! The quality is top-notch.",
            "Excellent product, very happy with my purchase.",
            "This is the best product in its category. Highly impressed!",
            "Works like a charm! Highly recommend to everyone.",
            "Incredible value! Best decision I made.",
            
            # Negative Reviews
            "Terrible product! Stopped working after a week.",
            "Very disappointing. Poor quality and bad customer service.",
            "Waste of money. Would not recommend to anyone.",
            "Horrible experience! The product broke within days.",
            "Not worth the price. Very cheap quality material.",
            "I regret buying this. It's completely useless.",
            "Worst product ever! Do not buy this.",
            "Very poor quality. It fell apart in no time.",
            "Disappointed! Not as described at all.",
            "Complete waste of time and money.",
            "Terrible customer support and poor product quality.",
            "Don't waste your money on this garbage.",
            "Very dissatisfied with the quality and performance.",
            "False advertising! Doesn't work as claimed.",
            "Horrible quality! Avoid at all costs.",
            
            # Neutral Reviews
            "It's okay, nothing special. Works fine.",
            "Average product. Gets the job done.",
            "Not bad, not great. Middle of the road.",
            "Decent product for the price. Nothing extraordinary.",
            "It works as expected, nothing more.",
            "Good but not great. Satisfied but not impressed.",
            "Fair quality. Does what it says.",
            "Not worth the hype, but it's acceptable.",
            "It's alright. I'm neither happy nor disappointed.",
            "Standard product. Does the job adequately.",
            "Basic product, works fine for basic needs.",
            "Fair product for the price point.",
            "It's decent, but I've seen better.",
            "Not impressive, but not terrible either.",
            "Average performance, average quality."
        ]
        
        # Categories
        categories = ['Electronics', 'Clothing', 'Books', 'Home & Kitchen', 'Toys']
        
        # Create DataFrame
        data = []
        for i, review in enumerate(reviews):
            data.append({
                'review_id': i + 1,
                'review_text': review,
                'category': np.random.choice(categories),
                'rating': np.random.randint(1, 6),
                'reviewer': f'User_{i+1}'
            })
        
        self.df = pd.DataFrame(data)
        print(f"✅ Generated {len(self.df)} reviews")
        print(f"📊 Categories: {self.df['category'].unique().tolist()}")
        print("-" * 40)
    
    # ==================== TEXT PREPROCESSING ====================
    
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    # ==================== SENTIMENT ANALYSIS ====================
    
    def analyze_sentiments(self):
        """Perform sentiment analysis using multiple methods"""
        print("\n🧠 Analyzing Sentiments...")
        
        sentiments = []
        
        for _, row in self.df.iterrows():
            text = self.preprocess_text(row['review_text'])
            
            # TextBlob Analysis
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity
            subjectivity = blob.sentiment.subjectivity
            
            if polarity > 0.1:
                textblob_sentiment = 'Positive'
            elif polarity < -0.1:
                textblob_sentiment = 'Negative'
            else:
                textblob_sentiment = 'Neutral'
            
            # VADER Analysis
            vader_scores = self.vader.polarity_scores(text)
            compound = vader_scores['compound']
            
            if compound >= 0.05:
                vader_sentiment = 'Positive'
            elif compound <= -0.05:
                vader_sentiment = 'Negative'
            else:
                vader_sentiment = 'Neutral'
            
            sentiments.append({
                'textblob_polarity': polarity,
                'textblob_subjectivity': subjectivity,
                'textblob_sentiment': textblob_sentiment,
                'vader_compound': compound,
                'vader_pos': vader_scores['pos'],
                'vader_neg': vader_scores['neg'],
                'vader_neu': vader_scores['neu'],
                'vader_sentiment': vader_sentiment
            })
        
        # Add to DataFrame
        sentiment_df = pd.DataFrame(sentiments)
        self.df = pd.concat([self.df, sentiment_df], axis=1)
        
        # Combined sentiment (majority voting)
        self.df['combined_sentiment'] = self.df.apply(
            lambda row: row['textblob_sentiment'] 
            if row['textblob_sentiment'] == row['vader_sentiment']
            else 'Neutral' if row['textblob_sentiment'] == 'Neutral' 
                          or row['vader_sentiment'] == 'Neutral'
            else 'Mixed',
            axis=1
        )
        
        print(f"✅ Analyzed {len(self.df)} reviews")
        self.show_sentiment_summary()
    
    def show_sentiment_summary(self):
        """Display sentiment analysis summary"""
        print("\n" + "=" * 60)
        print("📊 SENTIMENT ANALYSIS SUMMARY")
        print("=" * 60)
        
        # VADER Sentiment Distribution
        vader_dist = self.df['vader_sentiment'].value_counts()
        print("\n📌 VADER Sentiment Distribution:")
        for sentiment, count in vader_dist.items():
            pct = count/len(self.df)*100
            print(f"   {sentiment}: {count} ({pct:.1f}%)")
        
        # TextBlob Sentiment Distribution
        textblob_dist = self.df['textblob_sentiment'].value_counts()
        print("\n📌 TextBlob Sentiment Distribution:")
        for sentiment, count in textblob_dist.items():
            pct = count/len(self.df)*100
            print(f"   {sentiment}: {count} ({pct:.1f}%)")
        
        # Combined Sentiment Distribution
        combined_dist = self.df['combined_sentiment'].value_counts()
        print("\n📌 Combined Sentiment Distribution:")
        for sentiment, count in combined_dist.items():
            pct = count/len(self.df)*100
            print(f"   {sentiment}: {count} ({pct:.1f}%)")
        
        # Average Scores
        print("\n📊 Average Scores:")
        print(f"   TextBlob Polarity: {self.df['textblob_polarity'].mean():.3f}")
        print(f"   TextBlob Subjectivity: {self.df['textblob_subjectivity'].mean():.3f}")
        print(f"   VADER Compound: {self.df['vader_compound'].mean():.3f}")
        print("=" * 60)
    
    # ==================== CHART 1: SENTIMENT DISTRIBUTION ====================
    
    def chart_1_sentiment_distribution(self):
        """Sentiment Distribution Charts"""
        print("\n📊 1. Creating Sentiment Distribution Charts...")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        colors = {'Positive': '#2ECC71', 'Neutral': '#F1C40F', 
                  'Negative': '#E74C3C', 'Mixed': '#9B59B6'}
        
        # 1. VADER Sentiment
        vader_dist = self.df['vader_sentiment'].value_counts()
        axes[0].bar(vader_dist.index, vader_dist.values, 
                   color=[colors.get(s, '#95A5A6') for s in vader_dist.index])
        axes[0].set_title('VADER Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Count')
        for i, (idx, val) in enumerate(vader_dist.items()):
            axes[0].text(i, val + 1, str(val), ha='center', fontsize=10)
        
        # 2. TextBlob Sentiment
        textblob_dist = self.df['textblob_sentiment'].value_counts()
        axes[1].bar(textblob_dist.index, textblob_dist.values,
                   color=[colors.get(s, '#95A5A6') for s in textblob_dist.index])
        axes[1].set_title('TextBlob Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Count')
        for i, (idx, val) in enumerate(textblob_dist.items()):
            axes[1].text(i, val + 1, str(val), ha='center', fontsize=10)
        
        # 3. Combined Sentiment
        combined_dist = self.df['combined_sentiment'].value_counts()
        axes[2].bar(combined_dist.index, combined_dist.values,
                   color=[colors.get(s, '#95A5A6') for s in combined_dist.index])
        axes[2].set_title('Combined Sentiment Distribution', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Count')
        for i, (idx, val) in enumerate(combined_dist.items()):
            axes[2].text(i, val + 1, str(val), ha='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('sentiment_output/01_sentiment_distribution.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 01_sentiment_distribution.png")
        plt.show()
    
    # ==================== CHART 2: SENTIMENT BY CATEGORY ====================
    
    def chart_2_sentiment_by_category(self):
        """Sentiment Analysis by Category"""
        print("\n📊 2. Creating Sentiment by Category Chart...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. Stacked Bar - VADER Sentiment by Category
        crosstab = pd.crosstab(self.df['category'], self.df['vader_sentiment'], 
                              normalize='index') * 100
        crosstab.plot(kind='bar', stacked=True, ax=axes[0], 
                     color=['#E74C3C', '#F1C40F', '#2ECC71'])
        axes[0].set_title('Sentiment by Category (VADER)', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Category')
        axes[0].set_ylabel('Percentage (%)')
        axes[0].legend(title='Sentiment', bbox_to_anchor=(1, 1))
        axes[0].grid(True, alpha=0.3)
        
        # 2. Average Sentiment Score by Category
        avg_sentiment = self.df.groupby('category')['vader_compound'].mean().sort_values()
        colors = ['#E74C3C' if x < 0 else '#F1C40F' if x < 0.1 else '#2ECC71' 
                 for x in avg_sentiment.values]
        axes[1].bar(avg_sentiment.index, avg_sentiment.values, color=colors)
        axes[1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[1].axhline(y=0.1, color='green', linestyle='--', alpha=0.3, label='Positive Threshold')
        axes[1].axhline(y=-0.1, color='red', linestyle='--', alpha=0.3, label='Negative Threshold')
        axes[1].set_title('Average Sentiment Score by Category', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('VADER Compound Score')
        axes[1].legend()
        for i, (idx, val) in enumerate(avg_sentiment.items()):
            axes[1].text(i, val + 0.02, f'{val:.2f}', ha='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('sentiment_output/02_sentiment_by_category.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 02_sentiment_by_category.png")
        plt.show()
    
    # ==================== CHART 3: POLARITY VS SUBJECTIVITY ====================
    
    def chart_3_polarity_subjectivity(self):
        """Polarity vs Subjectivity Scatter Plot"""
        print("\n📊 3. Creating Polarity vs Subjectivity Chart...")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        colors = {'Positive': '#2ECC71', 'Neutral': '#F1C40F', 'Negative': '#E74C3C'}
        scatter = ax.scatter(
            self.df['textblob_polarity'],
            self.df['textblob_subjectivity'],
            c=self.df['vader_sentiment'].map(colors),
            alpha=0.6,
            s=80,
            edgecolors='black',
            linewidth=0.5
        )
        
        # Add reference lines
        ax.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Annotate regions
        ax.text(0.5, 0.9, 'Positive & Subjective', ha='center', fontsize=10, alpha=0.5)
        ax.text(-0.5, 0.9, 'Negative & Subjective', ha='center', fontsize=10, alpha=0.5)
        ax.text(0.5, 0.1, 'Positive & Objective', ha='center', fontsize=10, alpha=0.5)
        ax.text(-0.5, 0.1, 'Negative & Objective', ha='center', fontsize=10, alpha=0.5)
        
        ax.set_xlabel('Polarity', fontsize=12)
        ax.set_ylabel('Subjectivity', fontsize=12)
        ax.set_title('🎯 Polarity vs Subjectivity Analysis', fontsize=16, fontweight='bold')
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True, alpha=0.3)
        
        # Create legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#2ECC71', label='Positive'),
            Patch(facecolor='#F1C40F', label='Neutral'),
            Patch(facecolor='#E74C3C', label='Negative')
        ]
        ax.legend(handles=legend_elements, loc='upper left')
        
        plt.tight_layout()
        plt.savefig('sentiment_output/03_polarity_subjectivity.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 03_polarity_subjectivity.png")
        plt.show()
    
    # ==================== CHART 4: RATING VS SENTIMENT ====================
    
    def chart_4_rating_vs_sentiment(self):
        """Rating vs Sentiment Analysis"""
        print("\n📊 4. Creating Rating vs Sentiment Chart...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. Average Sentiment Score by Rating
        rating_sentiment = self.df.groupby('rating')['vader_compound'].mean()
        axes[0].scatter(rating_sentiment.index, rating_sentiment.values, 
                       s=150, c=rating_sentiment.values, cmap='RdYlGn', 
                       edgecolors='black', linewidth=1)
        axes[0].plot(rating_sentiment.index, rating_sentiment.values, 
                    '--', alpha=0.3, color='gray')
        axes[0].axhline(y=0, color='black', linestyle='-', alpha=0.5)
        axes[0].set_title('Avg Sentiment Score by Rating', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Customer Rating (1-5)')
        axes[0].set_ylabel('VADER Compound Score')
        axes[0].grid(True, alpha=0.3)
        for idx, val in rating_sentiment.items():
            axes[0].text(idx, val + 0.05, f'{val:.2f}', ha='center', fontsize=10)
        
        # 2. Sentiment Distribution by Rating (Stacked Bar)
        crosstab = pd.crosstab(self.df['rating'], self.df['vader_sentiment'])
        crosstab.plot(kind='bar', stacked=True, ax=axes[1],
                     color=['#E74C3C', '#F1C40F', '#2ECC71'])
        axes[1].set_title('Sentiment Distribution by Rating', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Customer Rating')
        axes[1].set_ylabel('Count')
        axes[1].legend(title='Sentiment', bbox_to_anchor=(1, 1))
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('sentiment_output/04_rating_vs_sentiment.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 04_rating_vs_sentiment.png")
        plt.show()
    
    # ==================== CHART 5: WORD CLOUDS ====================
    
    def chart_5_wordclouds(self):
        """Word Clouds for Sentiment Analysis"""
        print("\n📊 5. Creating Word Clouds...")
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Combine text by sentiment
        positive_text = ' '.join(self.df[self.df['vader_sentiment'] == 'Positive']['review_text'])
        neutral_text = ' '.join(self.df[self.df['vader_sentiment'] == 'Neutral']['review_text'])
        negative_text = ' '.join(self.df[self.df['vader_sentiment'] == 'Negative']['review_text'])
        
        # Generate word clouds
        wordclouds = []
        for text, color in [(positive_text, 'Greens'), 
                           (neutral_text, 'Oranges'), 
                           (negative_text, 'Reds')]:
            if text.strip():
                wc = WordCloud(width=400, height=300, 
                              background_color='white',
                              colormap=color,
                              max_words=100,
                              random_state=42).generate(text)
                wordclouds.append(wc)
            else:
                wordclouds.append(None)
        
        # Display word clouds
        titles = ['😊 Positive Reviews', '😐 Neutral Reviews', '😞 Negative Reviews']
        for i, (wc, title) in enumerate(zip(wordclouds, titles)):
            if wc:
                axes[i].imshow(wc, interpolation='bilinear')
                axes[i].set_title(title, fontsize=14, fontweight='bold')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('sentiment_output/05_wordclouds.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 05_wordclouds.png")
        plt.show()
    
    # ==================== CHART 6: SENTIMENT TRENDS ====================
    
    def chart_6_sentiment_heatmap(self):
        """Sentiment Correlation Heatmap"""
        print("\n📊 6. Creating Sentiment Heatmap...")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Select columns for correlation
        corr_df = self.df[['textblob_polarity', 'textblob_subjectivity', 
                          'vader_compound', 'vader_pos', 'vader_neg', 
                          'vader_neu', 'rating']].copy()
        
        correlation = corr_df.corr()
        
        # Create heatmap
        sns.heatmap(
            correlation,
            annot=True,
            fmt='.2f',
            cmap='RdBu_r',
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={"shrink": 0.8}
        )
        
        ax.set_title('📊 Sentiment Metrics Correlation Heatmap', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('sentiment_output/06_sentiment_heatmap.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 06_sentiment_heatmap.png")
        plt.show()
    
    # ==================== CHART 7: SENTIMENT PIE CHART ====================
    
    def chart_7_sentiment_pie(self):
        """Sentiment Pie Chart with Details"""
        print("\n📊 7. Creating Sentiment Pie Chart...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. VADER Sentiment Pie
        vader_dist = self.df['vader_sentiment'].value_counts()
        colors = {'Positive': '#2ECC71', 'Neutral': '#F1C40F', 'Negative': '#E74C3C'}
        axes[0].pie(vader_dist.values, labels=vader_dist.index, 
                   autopct='%1.1f%%', colors=[colors.get(s) for s in vader_dist.index],
                   startangle=90, explode=[0.02] * len(vader_dist))
        axes[0].set_title('VADER Sentiment Distribution', fontsize=14, fontweight='bold')
        
        # 2. Combined Sentiment Pie
        combined_dist = self.df['combined_sentiment'].value_counts()
        colors2 = {'Positive': '#2ECC71', 'Neutral': '#F1C40F', 
                  'Negative': '#E74C3C', 'Mixed': '#9B59B6'}
        axes[1].pie(combined_dist.values, labels=combined_dist.index, 
                   autopct='%1.1f%%', colors=[colors2.get(s) for s in combined_dist.index],
                   startangle=90, explode=[0.02] * len(combined_dist))
        axes[1].set_title('Combined Sentiment Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('sentiment_output/07_sentiment_pie.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 07_sentiment_pie.png")
        plt.show()
    
    # ==================== CHART 8: SENTIMENT SCORE DISTRIBUTION ====================
    
    def chart_8_score_distribution(self):
        """Sentiment Score Distribution"""
        print("\n📊 8. Creating Score Distribution Chart...")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. VADER Compound Score Distribution
        axes[0].hist(self.df['vader_compound'], bins=20, color='#3498DB', 
                    alpha=0.7, edgecolor='black')
        axes[0].axvline(x=0, color='black', linestyle='-', alpha=0.5)
        axes[0].axvline(x=0.05, color='green', linestyle='--', alpha=0.3, label='Positive Threshold')
        axes[0].axvline(x=-0.05, color='red', linestyle='--', alpha=0.3, label='Negative Threshold')
        axes[0].set_title('VADER Compound Score Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Compound Score')
        axes[0].set_ylabel('Frequency')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 2. TextBlob Polarity Distribution
        axes[1].hist(self.df['textblob_polarity'], bins=20, color='#2ECC71', 
                    alpha=0.7, edgecolor='black')
        axes[1].axvline(x=0, color='black', linestyle='-', alpha=0.5)
        axes[1].axvline(x=0.1, color='green', linestyle='--', alpha=0.3, label='Positive Threshold')
        axes[1].axvline(x=-0.1, color='red', linestyle='--', alpha=0.3, label='Negative Threshold')
        axes[1].set_title('TextBlob Polarity Distribution', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Polarity Score')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('sentiment_output/08_score_distribution.png', dpi=300, bbox_inches='tight')
        print("   ✅ Saved: 08_score_distribution.png")
        plt.show()
    
    # ==================== GENERATE INSIGHTS ====================
    
    def generate_insights(self):
        """Generate actionable insights from sentiment analysis"""
        print("\n" + "=" * 60)
        print("💡 ACTIONABLE INSIGHTS")
        print("=" * 60)
        
        # Overall sentiment
        total = len(self.df)
        pos_pct = (self.df['vader_sentiment'] == 'Positive').mean() * 100
        neu_pct = (self.df['vader_sentiment'] == 'Neutral').mean() * 100
        neg_pct = (self.df['vader_sentiment'] == 'Negative').mean() * 100
        
        print(f"\n📌 Overall Sentiment Breakdown:")
        print(f"   😊 Positive: {pos_pct:.1f}%")
        print(f"   😐 Neutral: {neu_pct:.1f}%")
        print(f"   😞 Negative: {neg_pct:.1f}%")
        
        # Category insights
        print(f"\n📌 Category-wise Sentiment:")
        for category in self.df['category'].unique():
            cat_df = self.df[self.df['category'] == category]
            pos = (cat_df['vader_sentiment'] == 'Positive').mean() * 100
            avg_score = cat_df['vader_compound'].mean()
            status = "✅ Strong" if pos > 60 else "⚠️ Needs Improvement" if pos < 40 else "🟡 Moderate"
            print(f"   • {category}:")
            print(f"     - Positive Reviews: {pos:.1f}%")
            print(f"     - Avg Sentiment Score: {avg_score:.3f}")
            print(f"     - Status: {status}")
        
        # Rating correlation
        rating_sentiment = self.df.groupby('rating')['vader_compound'].mean()
        print(f"\n📌 Rating vs Sentiment Correlation:")
        for rating, score in rating_sentiment.items():
            bar = '█' * int(abs(score) * 10)
            print(f"   {rating}★: {score:.3f} {bar}")
        
        # Top positive review
        top_pos = self.df.nlargest(1, 'vader_compound')
        if not top_pos.empty:
            print(f"\n🌟 Top Positive Review:")
            print(f"   \"{top_pos['review_text'].iloc[0][:80]}...\"")
            print(f"   Score: {top_pos['vader_compound'].iloc[0]:.3f}")
        
        # Top negative review
        top_neg = self.df.nsmallest(1, 'vader_compound')
        if not top_neg.empty:
            print(f"\n⚠️ Top Negative Review:")
            print(f"   \"{top_neg['review_text'].iloc[0][:80]}...\"")
            print(f"   Score: {top_neg['vader_compound'].iloc[0]:.3f}")
        
        # Recommendations
        print(f"\n📌 Recommendations:")
        if pos_pct > 70:
            print("   ✅ Excellent overall sentiment! Maintain quality.")
        elif pos_pct < 40:
            print("   ⚠️ Low positive sentiment. Investigate quality issues.")
        else:
            print("   🟡 Moderate sentiment. Focus on improvement areas.")
        
        if neg_pct > 30:
            print("   ⚠️ High negative sentiment - address customer complaints.")
        elif neg_pct < 10:
            print("   ✅ Low negative sentiment - customers are satisfied.")
        
        print("=" * 60)
    
    # ==================== SAVE DATA ====================
    
    def save_data(self):
        """Save sentiment analysis results"""
        self.df.to_csv('sentiment_output/sentiment_analysis_results.csv', index=False)
        print("\n💾 Saved: sentiment_output/sentiment_analysis_results.csv")
        
        # Save summary
        summary = pd.DataFrame({
            'Metric': ['Total Reviews', 'Positive (%)', 'Neutral (%)', 'Negative (%)',
                      'Avg Polarity', 'Avg Subjectivity', 'Avg VADER Score'],
            'Value': [
                len(self.df),
                f"{(self.df['vader_sentiment'] == 'Positive').mean()*100:.1f}%",
                f"{(self.df['vader_sentiment'] == 'Neutral').mean()*100:.1f}%",
                f"{(self.df['vader_sentiment'] == 'Negative').mean()*100:.1f}%",
                f"{self.df['textblob_polarity'].mean():.3f}",
                f"{self.df['textblob_subjectivity'].mean():.3f}",
                f"{self.df['vader_compound'].mean():.3f}"
            ]
        })
        summary.to_csv('sentiment_output/sentiment_summary.csv', index=False)
        print("💾 Saved: sentiment_output/sentiment_summary.csv")
    
    # ==================== RUN ALL ====================
    
    def run_all(self):
        """Run complete sentiment analysis pipeline"""
        print("\n" + "=" * 60)
        print("🚀 RUNNING SENTIMENT ANALYSIS PIPELINE")
        print("=" * 60)
        
        # Analyze sentiments
        self.analyze_sentiments()
        
        # Generate all charts
        self.chart_1_sentiment_distribution()
        self.chart_2_sentiment_by_category()
        self.chart_3_polarity_subjectivity()
        self.chart_4_rating_vs_sentiment()
        self.chart_5_wordclouds()
        self.chart_6_sentiment_heatmap()
        self.chart_7_sentiment_pie()
        self.chart_8_score_distribution()
        
        # Generate insights
        self.generate_insights()
        
        # Save data
        self.save_data()
        
        print("\n" + "=" * 60)
        print("✅ SENTIMENT ANALYSIS COMPLETED!")
        print("📁 Files saved in 'sentiment_output' folder")
        print("=" * 60)
        
        # List files
        import os
        print("\n📁 Generated Files:")
        for f in sorted(os.listdir('sentiment_output')):
            print(f"   📄 {f}")
        print("=" * 60)


if __name__ == "__main__":
    analyzer = SentimentAnalyzer()
    analyzer.run_all()