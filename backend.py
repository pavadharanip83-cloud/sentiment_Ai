# backend.py
import pandas as pd
import nltk
from nltk.corpus import stopwords
import nltk.classify
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, f1_score, precision_score, recall_score
import numpy as np

nltk.download('stopwords', quiet=True)

class SentimentModel:
    def __init__(self):
        self.classifier = None
        self.extract_features = None
        self.word_features = None
        self.word_features_list = None

    def train(self, data):
        df = data[data['sentiment'].isin(['Positive', 'Negative'])]
        train_data, test_data = train_test_split(df, test_size=0.2, random_state=42, stratify=df['sentiment'])

        stopwords_set = set(stopwords.words("english"))
        tweets = []
        for _, row in train_data.iterrows():
            words = [w.lower() for w in str(row['text']).split() if len(w) >= 3]
            words = [w for w in words if 'http' not in w and not w.startswith('@') and not w.startswith('#') and w != 'RT']
            words = [w for w in words if w not in stopwords_set]
            tweets.append((words, row['sentiment']))

        all_words = [word for words, _ in tweets for word in words]
        self.word_features = list(nltk.FreqDist(all_words).keys())
        self.word_features_list = self.word_features

        def extract_features(document):
            document_words = set(document)
            return {f'contains({word})': (word in document_words) for word in self.word_features}

        self.extract_features = extract_features
        training_set = nltk.classify.apply_features(extract_features, tweets)
        self.classifier = nltk.NaiveBayesClassifier.train(training_set)

        # Store test data for metrics
        self.test_data = test_data
        return self.classifier

    def predict(self, text):
        words = [w.lower() for w in text.split() if len(w) >= 3]
        cleaned = [w for w in words if 'http' not in w and not w.startswith('@') and not w.startswith('#') and w != 'RT']
        features = self.extract_features(cleaned)
        result = self.classifier.classify(features)
        prob_dist = self.classifier.prob_classify(features)
        confidence = max(prob_dist.prob('Positive'), prob_dist.prob('Negative')) * 100

        # Top contributing words
        feature_weights = [(word, prob_dist.prob('Positive') if result == 'Positive' else prob_dist.prob('Negative')) 
                          for word in cleaned if f'contains({word})' in features]
        top_words = sorted(feature_weights, key=lambda x: x[1], reverse=True)[:8]

        return result, confidence, top_words

    def get_performance_metrics(self):
        test_texts = self.test_data['text'].tolist()
        true_labels = self.test_data['sentiment'].tolist()
        predictions = []
        
        for text in test_texts:
            words = [w.lower() for w in str(text).split() if len(w) >= 3]
            cleaned = [w for w in words if 'http' not in w and not w.startswith('@') and not w.startswith('#') and w != 'RT']
            features = self.extract_features(cleaned)
            pred = self.classifier.classify(features)
            predictions.append(pred)

        cm = confusion_matrix(true_labels, predictions, labels=['Positive', 'Negative'])
        report = classification_report(true_labels, predictions, output_dict=True)
        
        return {
            'confusion_matrix': cm,
            'f1': report['macro avg']['f1-score'],
            'precision': report['macro avg']['precision'],
            'recall': report['macro avg']['recall'],
            'accuracy': report['accuracy']
        }