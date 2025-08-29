
import pandas as pd, re, os, pickle
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF
import gensim
from gensim import corpora, models
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

def preprocess_texts(texts):
    import nltk
    try:
        nltk.data.find('tokenizers/punkt')
    except:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except:
        nltk.download('stopwords')
    try:
        nltk.data.find('corpora/wordnet')
    except:
        nltk.download('wordnet')
    stop = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    processed = []
    for doc in texts:
        text = str(doc).lower()
        text = re.sub(r'http\S+',' ', text)
        text = re.sub(r'[^a-z\s]',' ', text)
        tokens = word_tokenize(text)
        tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop and len(t)>2]
        processed.append(tokens)
    return processed

def train_lda(texts, num_topics=6, passes=10):
    processed = preprocess_texts(texts)
    dictionary = corpora.Dictionary(processed)
    corpus = [dictionary.doc2bow(text) for text in processed]
    lda = gensim.models.LdaModel(corpus=corpus, id2word=dictionary, num_topics=num_topics, random_state=42, passes=passes)
    return lda, corpus, dictionary, processed

def train_nmf(texts, num_topics=6):
    # Use TF-IDF + NMF
    vect = TfidfVectorizer(stop_words='english', max_df=0.9)
    X = vect.fit_transform(texts)
    nmf = NMF(n_components=num_topics, random_state=42, init='nndsvda', max_iter=400)
    W = nmf.fit_transform(X)
    H = nmf.components_
    return nmf, vect, W, H

def get_top_words_nmf(H, vectorizer, topn=10):
    words = vectorizer.get_feature_names_out()
    topics = []
    for topic_idx, topic in enumerate(H):
        top_indices = topic.argsort()[::-1][:topn]
        topics.append([words[i] for i in top_indices])
    return topics

def get_top_words_lda(lda_model, dictionary, topn=10):
    topics = []
    for t in range(lda_model.num_topics):
        terms = lda_model.show_topic(t, topn)
        topics.append([term for term, prob in terms])
    return topics
