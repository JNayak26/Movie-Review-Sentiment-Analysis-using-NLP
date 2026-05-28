import pandas as pd
import pickle as pk
from sklearn.feature_extraction.text import TfidfVectorizer

import streamlit as st

model1= pk.load(open('model.pkl','rb'))
scaler= pk.load(open('scaler.pkl','rb'))
st.title("MOVIE REVIEW PREDICTOR")
review= st.text_input(' Enter Movie Review ')

def add_bg_from_url():
    st.markdown(
         f"""
         <style>
         .stApp {{
             background-image: url("https://png.pngtree.com/thumb_back/fh260/background/20230706/pngtree-gritty-cinematic-backdrop-a-luxurious-and-elegant-3d-rendering-of-a-image_3805012.jpg");
             background-attachment: fixed;
             background-size: cover
         }}
         </style>
         """,
         unsafe_allow_html=True
     )

add_bg_from_url()
if st.button('Predict'):
    review_scale= scaler.transform([review]).toarray()
    result = model1.predict(review_scale)
    if result[0]==0:
        st.write('Negative Review')
    else :
         st.write('Positive Review')

        
   