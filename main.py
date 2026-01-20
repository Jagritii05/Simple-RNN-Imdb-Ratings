import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import SimpleRNN
import streamlit as st

# Custom function to handle deprecated time_major parameter
def load_model_with_fix(filepath):
    """
    Load model while handling deprecated parameters like time_major
    """
    # Define a custom SimpleRNN class that ignores time_major
    class SimpleRNNFixed(SimpleRNN):
        def __init__(self, *args, **kwargs):
            # Remove time_major if present
            kwargs.pop('time_major', None)
            super().__init__(*args, **kwargs)
    
    # Use custom_objects to handle the deprecated parameter
    custom_objects = {'SimpleRNN': SimpleRNNFixed}
    
    try:
        model = load_model(filepath, custom_objects=custom_objects)
        return model
    except Exception as e:
        # If that doesn't work, try loading with compile=False
        try:
            model = load_model(filepath, custom_objects=custom_objects, compile=False)
            return model
        except Exception as e2:
            st.error(f"Error loading model: {str(e2)}")
            raise

word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

# Load model with the fix
model = load_model_with_fix('simple_rnn.h5')

# Function to preprocess user input
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i-3, '?') for i in encoded_review])

# Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)
    prediction = model.predict(preprocessed_input, verbose=0)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]

st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative')

user_input = st.text_area('Movie Review')

if st.button('Classify'):
    if user_input.strip():
        preprocessed_input = preprocess_text(user_input)
        prediction = model.predict(preprocessed_input, verbose=0)
        sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
        
        st.write(f'Sentiment: {sentiment}')
        st.write(f'Prediction Score: {prediction[0][0]:.4f}')
    else:
        st.write('Please enter a movie review')
else:
    st.write('Please enter a movie review')
