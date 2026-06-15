Amazon Review Sentiment Analysis

This project implements a sentiment analysis workflow using Amazon review data. The objective is to classify reviews as either positive or negative using Logistic Regression, comparing two different text vectorization techniques.
Project Workflow

The implementation is structured into the following stages:
1. Data Loading and Preprocessing

    Data Selection: Loads training and test datasets from CSV files, utilizing a subset of the data (100,000 training samples and 20,000 test samples) to manage computational resources.

    Label Mapping: Converts the original labels to a binary format where '0' represents negative sentiment and '1' represents positive sentiment.

    Feature Engineering: Combines the 'Title' and 'Review' text columns into a single clear_text column to provide complete context for the model.

    Missing Value Handling: Converts all text data to string format prior to processing to prevent errors from missing or null values.

2. Text Preprocessing

    Cleaning: Removes non-alphabetic characters and standard English stopwords.

    Stemming: Utilizes the NLTK PorterStemmer to reduce words to their base or root form, reducing vocabulary size and feature sparsity.

3. Feature Extraction

The text data is converted into numerical representations using two distinct methods:

    Bag of Words (CountVectorizer): Represents text based on token frequencies.

    TF-IDF (Term Frequency-Inverse Document Frequency): Scores words based on their frequency within a document relative to their frequency across the entire corpus, reducing the weight of highly common words.

4. Model Training and Evaluation

    Classification: Trains a Logistic Regression model on both the Bag of Words and TF-IDF representations.

    Metrics: Evaluates model performance using accuracy scores.

    Error Analysis: Generates and visualizes confusion matrices using Seaborn heatmaps to observe the distribution of true positives, true negatives, false positives, and false negatives.

5. Model Comparison & Export

    Comparison: Includes a bar chart to compare the classification accuracy between the BoW and TF-IDF approaches.

    Serialization: Saves the trained Logistic Regression model (associated with the TF-IDF vectorizer) using the pickle library for potential deployment or future inference.

Prerequisites

To run this notebook, the following Python libraries are required:

    pandas

    numpy

    nltk

    scikit-learn

    matplotlib

    seaborn

You will also need to download the necessary NLTK resource:
code Python

import nltk
nltk.download('stopwords')

Usage

    Place the training and testing datasets in the designated directory.

    Execute the notebook cells sequentially to preprocess the data, train the models, and visualize the comparative results.

    The final trained model will be exported as a .pkl file.
