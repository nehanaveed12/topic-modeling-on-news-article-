
import streamlit as st
import pandas as pd, os
from topic_modeling import train_lda, train_nmf, get_top_words_lda, get_top_words_nmf
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import gensim
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
import tempfile

st.set_page_config(page_title='Topic Modeling (BBC)', layout='wide', initial_sidebar_state='expanded')

st.sidebar.title('Controls')
num_topics = st.sidebar.slider('Number of topics', 2, 12, 6)
model_choice = st.sidebar.selectbox('Model', ['LDA (Gensim)','NMF (Sklearn)'])
use_sample = st.sidebar.checkbox('Use included mini BBC dataset', value=True)
uploaded = st.sidebar.file_uploader('Or upload CSV (text column)', type=['csv'])

if use_sample and uploaded is None:
    df = pd.read_csv('data/mini_bbc.csv')
else:
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        st.warning('No dataset selected. Using sample.')
        df = pd.read_csv('data/mini_bbc.csv')

st.title('Topic Modeling on BBC News ')
st.markdown('Preprocessing: tokenization, stopword removal, lemmatization. Visualize with pyLDAvis and WordClouds.')

with st.expander('Dataset preview'):
    st.dataframe(df.head())

texts = df['text'].astype(str).tolist()

if st.button('Run Model'):
    with st.spinner('Training model... this may take a moment'):
        if model_choice == 'LDA (Gensim)':
            lda, corpus, dictionary, processed = train_lda(texts, num_topics=num_topics, passes=15)
            topics = get_top_words_lda(lda, dictionary, topn=10)
            st.success('LDA model trained.')
            # show topics
            for i, t in enumerate(topics):
                st.subheader(f'Topic {i}')
                st.write(', '.join(t))
            # pyLDAvis
            vis = gensimvis.prepare(lda, corpus, dictionary)
            html = pyLDAvis.prepared_data_to_html(vis)
            st.components.v1.html(html, height=600, scrolling=True)
            # wordclouds per topic: generate by combining top words
            for i, t in enumerate(topics):
                wc = WordCloud(width=600, height=300).generate(' '.join(t))
                st.image(wc.to_array(), caption=f'Topic {i} wordcloud')
        else:
            nmf, vect, W, H = train_nmf(texts, num_topics=num_topics)
            topics = get_top_words_nmf(H, vect, topn=10)
            st.success('NMF model trained.')
            for i, t in enumerate(topics):
                st.subheader(f'Topic {i}')
                st.write(', '.join(t))
            for i, t in enumerate(topics):
                wc = WordCloud(width=600, height=300).generate(' '.join(t))
                st.image(wc.to_array(), caption=f'Topic {i} wordcloud')

st.sidebar.markdown('---')
st.sidebar.markdown('Made for Task 5 - Topic Modeling') 
