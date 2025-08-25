import pandas as pd
import numpy as np
import streamlit as st
from os import path
#import joblib
import pickle

st.title("Flower Species Predictor")
petal_length=st.number_input("Petal length",placeholder="please enter a valid value between 1.0 and 6.9",min_value=1.0,max_value=6.9,value=None)
petal_width=st.number_input("Petal width",placeholder="please enter a valid value between 0.1 and 2.5",min_value=0.1,max_value=2.5,value=None)
sepal_length=st.number_input("Sepal length",placeholder="please enter a valid value between 4.3 and 7.9",min_value=4.3,max_value=7.9,value=None)
sepal_width=st.number_input("Sepal width",placeholder="please enter a valid value between 2.0 and 4.4",min_value=2.0,max_value=4.4,value=None)

#prepare the dataframe for prediction
df_user_input= pd.DataFrame([[sepal_length,sepal_width,petal_length,petal_width]],columns=['sepal_length','sepal_width','petal_length','petal_width'])
#using the .pkl file, creating an ML model named "iris predictor"
#iris_predictor= joblib.load(path.join("Model","iris_classifier.pkl"))
st.write(df_user_input)

model_path=path.join("Model","iris_classifier.pkl")
with open(model_path, 'rb') as file:
    iris_predictor=pickle.load(file)
dict_species={0:'setosa',1:'versicolor',2:'virginica'}
if st.button("predict species"):
    if((petal_length==None)or(petal_width==None)
        or (sepal_length==None)or(sepal_width==None)):#will be executed when any of the values is not entered properly
        st.write("please enter a valid value")
    else:
        #prediction can be done here, we are expecting a dataframe
        predicted_species=iris_predictor.predict(df_user_input)
        #predicted_species[0] will give us the value in the dataframe
        #we use that value to find the corresponding species from the dictionary 'dict_species'
        st.write("the species is: ",dict_species[predicted_species[0]])