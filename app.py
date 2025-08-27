import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# 1. Load datasets
@st.cache_data
def load_data():
    products = pd.read_csv("products.csv")
    reviews = pd.read_csv("reviews.csv")
    return products, reviews

products, reviews = load_data()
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
@st.cache_data
def vectorize_text():
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(products['combined'])
    return tfidf, tfidf_matrix

tfidf, tfidf_matrix = vectorize_text()

# 4. Compute similarity
@st.cache_data
def compute_similarity():
    return linear_kernel(tfidf_matrix, tfidf_matrix)

cosine_sim = compute_similarity()

# 5. Aggregate review sentiment
reviews_by_asin = reviews.groupby('productASIN')['sentiment_score'].mean().to_dict()
products['avg_sentiment'] = products['asin'].map(reviews_by_asin).fillna(0.0)

# 6. Recommendation function with sentiment weighting
def get_recommendations(product_name, top_n=5):
    mask = products['title'].str.contains(product_name, case=False, na=False)
    if not mask.any():
        st.write(f"❌ Product not found in dataset: '{product_name}'")
        return pd.DataFrame()

    idx = products[mask].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    product_indices = [i[0] for i in sim_scores]

    recommendations = products.iloc[product_indices].copy()
    recommendations['similarity_score'] = [cosine_sim[idx][i] for i in product_indices]
    recommendations = recommendations.sort_values(
        by=['avg_sentiment', 'similarity_score'], ascending=[False, False]
    ).head(top_n)

    return recommendations[['title', 'brand_name', 'price_value', 'rating_stars', 
                           'product_url', 'all_images', 'avg_sentiment']]

# 7. Streamlit UI
st.title("E-commerce Product Recommender")

selected_product = st.selectbox("Select a product:", products['title'].dropna().tolist())

if st.button("Get Recommendations"):
    recommendations = get_recommendations(selected_product, top_n=5)
    if not recommendations.empty:
        st.write("### Similar Products:")
        for _, row in recommendations.iterrows():
            st.write(f"{row['title']} (Brand: {row['brand_name']}, Sentiment: {row['avg_sentiment']:.2f})")
            if pd.notna(row['product_url']):
                st.write(f"[View Product]({row['product_url']})")
    else:
        st.write("No similar products found.")