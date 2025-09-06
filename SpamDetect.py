import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stButton>button {
        background-color:#76B679;
        color: black;
        font-size: 20px;
        border-radius: 8px;
        padding: 0.5em 2em;
        margin-top: 1em;
    }
    .result {
        font-size: 22px;
        font-weight: bold;
        color: black;
            background-color: #2196F3;
        border-radius: 8px;
        padding: 0.5em 1em;
        margin-top: 1em;
        display: inline-block;
    }
    </style>
""", unsafe_allow_html=True)

data = pd.read_csv(r"C:\Users\Sinchana N S\OneDrive\Desktop\SpamDetection\spam.csv")

data.drop_duplicates(inplace=True)
data['Category']=data['Category'].replace(['ham','spam'],['Not spam','spam'])

mes=data['Message']
cat=data['Category']

(mes_train,mes_test,cat_train,cat_test)=train_test_split(mes,cat,test_size=0.2)

cv=CountVectorizer(stop_words='english')
features=cv.fit_transform(mes_train)

#creating Model
model=MultinomialNB()
model.fit(features,cat_train)

#Testing Our model
features_test=cv.transform(mes_test)
#print("Model Accuracy:",model.score(features_test,cat_test))

#predict the Data
def predict(message):
     input_message=cv.transform([message]).toarray()
     result=model.predict(input_message)
     return result



st.header("Spam Detection")
input_mes =st.text_input("Enter Mesaage Here")
if st.button("Predict"):
     output=predict(input_mes)
     color = "#D5524F" if output == "spam" else "#76B679"
     st.markdown(
            f'<div class="result" style="background-color:{color};">'
            f'Prediction: {output}'
            f'</div>',
            unsafe_allow_html=True
        )
     
     


