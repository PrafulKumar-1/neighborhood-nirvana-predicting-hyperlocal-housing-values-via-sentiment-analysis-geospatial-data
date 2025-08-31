import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import re

# Download required NLTK data (only needs to be done once)
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# 1. Synthetic Data Generation
np.random.seed(42)
n_samples = 100

data = {
    'house_id': range(1, n_samples + 1),
    'latitude': np.random.uniform(34.0, 34.1, n_samples),  # Example neighborhood latitude
    'longitude': np.random.uniform(-118.3, -118.2, n_samples), # Example neighborhood longitude
    'sqft': np.random.randint(800, 2500, n_samples),
    'bedrooms': np.random.randint(1, 5, n_samples),
    'bathrooms': np.random.uniform(1, 4, n_samples),
    'distance_to_park': np.random.uniform(0.1, 2, n_samples), # Distance in km
    'distance_to_school': np.random.uniform(0.2, 1.5, n_samples), # Distance in km
    'social_media_text': [
        "Great neighborhood! Love the schools.",
        "Too noisy at night.",
        "Parks are well-maintained.",
        "Traffic is terrible.",
        "Friendly neighbors and good community events.",
        "Lots of construction happening.",
        "Excellent restaurants nearby.",
        "Could use more green spaces.",
        "Safe and quiet streets.",
        "Public transportation is lacking."
    ] * 10 # Repeat the sample texts
}

df = pd.DataFrame(data)

# 2. Sentiment Analysis
sid = SentimentIntensityAnalyzer()

def clean_text(text):
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    text = text.lower()
    stop_words = set(stopwords.words('english'))
    word_tokens = word_tokenize(text)
    filtered_text = [w for w in word_tokens if not w in stop_words]
    return " ".join(filtered_text)

df['cleaned_text'] = df['social_media_text'].apply(clean_text)

df['sentiment_score'] = df['cleaned_text'].apply(lambda text: sid.polarity_scores(text)['compound'])

# 3. Geospatial Feature Engineering (Simplified)
# Using a central point as a proxy for neighborhood center
neighborhood_center = (34.05, -118.25) # Example coordinates

def calculate_distance(lat, lon, center):
    house_location = (lat, lon)
    return geodesic(house_location, center).km

df['distance_to_center'] = df.apply(lambda row: calculate_distance(row['latitude'], row['longitude'], neighborhood_center), axis=1)

# 4. Feature Selection and Model Training
features = ['sqft', 'bedrooms', 'bathrooms', 'distance_to_park', 'distance_to_school', 'sentiment_score', 'distance_to_center']
X = df[features]

# Create a target variable (house price) based on features
df['house_price'] = 100000 + (df['sqft'] * 200) + (df['bedrooms'] * 10000) - (df['distance_to_park'] * 5000) + (df['sentiment_score'] * 20000)
y = df['house_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# 5. Model Evaluation
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse}")

# 6. Prediction Example (for a new house)
new_house = pd.DataFrame({
    'sqft': [1500],
    'bedrooms': [3],
    'bathrooms': [2],
    'distance_to_park': [0.5],
    'distance_to_school': [0.7],
    'sentiment_score': [0.8],
    'distance_to_center': [1.0]
})

predicted_price = model.predict(new_house)[0]
print(f"Predicted House Price: ${predicted_price:,.2f}")