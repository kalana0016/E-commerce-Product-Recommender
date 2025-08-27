import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# 1. Load datasets
products = pd.read_csv("products.csv")  # Replace with your product dataset path
reviews = pd.read_csv("reviews.csv")   # Your uploaded reviews dataset
print("Dataset loaded ✅")
print("Columns in products dataset:", products.columns.tolist())
print("Columns in reviews dataset:", reviews.columns.tolist())

# 2. Preprocess text features
text_features = ['title', 'about_item', 'brand_name', 'breadcrumbs', 'product_description']
for col in text_features:
    products[col] = products[col].fillna('') if col in products.columns else ''

# Combine text features
products['combined'] = (
    products['title'].fillna('') + " " +
    products['about_item'].fillna('') + " " +
    products['brand_name'].fillna('') + " " +
    products['breadcrumbs'].fillna('') + " " +
    products['product_description'].fillna('')
)

# 3. Vectorize text
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(products['combined'])

# 4. Compute similarity
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# 5. Aggregate review sentiment (using 'asin' instead of 'productASIN')
# Map product ASIN to average sentiment score
reviews_by_asin = reviews.groupby('productASIN')['sentiment_score'].mean().to_dict()
products['avg_sentiment'] = products['asin'].map(reviews_by_asin).fillna(0.0)

# 6. Recommendation function with sentiment weighting
def get_recommendations(product_name, top_n=5):
    # Partial, case-insensitive match
    mask = products['title'].str.contains(product_name, case=False, na=False)
    if not mask.any():
        print(f"❌ Product not found in dataset: '{product_name}'")
        return pd.DataFrame()

    idx = products[mask].index[0]

    # Compute similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]  # Exclude self
    product_indices = [i[0] for i in sim_scores]

    # Get recommendations with sentiment weighting
    recommendations = products.iloc[product_indices].copy()
    recommendations['similarity_score'] = [cosine_sim[idx][i] for i in product_indices]
    recommendations = recommendations.sort_values(
        by=['avg_sentiment', 'similarity_score'], ascending=[False, False]
    ).head(top_n)

    return recommendations[['title', 'brand_name', 'price_value', 'rating_stars', 
                           'product_url', 'all_images', 'avg_sentiment']]

# 7. Test the recommender
search_name = "Apple iPhone"
print(f"\n🔎 Testing recommendation for: '{search_name}'")
recommendations = get_recommendations(search_name, top_n=5)
print(recommendations)