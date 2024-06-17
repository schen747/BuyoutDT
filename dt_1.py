
import streamlit as st
import pandas as pd
import sklearn as sk
from sklearn.tree import DecisionTreeClassifier, plot_tree
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

st.set_page_config(page_title="Buyout Predictor")
st.subheader("Please enter the latest and prospective funds information.:")

old, new = st.columns([1,1])

with old:
    fund_1_name     = st.text_input("Latest Fund Name", "ABC Fund I")
    fund_1_size       = st.number_input ("Prior Fund Name size in million.", 2000)
with new:
    fund_2_name     = st.text_input("Prospective Fund Name", "ABC Fund II")
    fund_2_size       = st.number_input ("Current Fund Name size in million.", 2500)

st.subheader("Latest fund quartiles: ")

a, b, c = st.columns ([1,1,1])

with a:
    irr    = st.radio('IRR Quartile: ',['1', '2','3', '4'])
with b:
    tvpi    = st.radio('TVPI Quartile: ',['1', '2','3', '4'])
with c:
    dpi    = st.radio('DPI Quartile: ',['1', '2','3', '4'])

file = st.file_uploader("Upload your training data", type="csv")

if file:
    df = pd.read_csv (file)
    df.drop (columns=['Unnamed: 0'], inplace=True)
    st.dataframe(df)

def buildTree ( outputColumn ):
    X = df.iloc [:, 2:7 ] # 2=Size_1, 3=IRR, 4=TVPI, 5=DPI, 6=Size_2
    y= df.iloc[:, outputColumn]   # 7 is IRR Quartile, 8 is TVPI
    x_train, x_test, y_train, y_test = train_test_split (X, y, test_size=0.20, random_state=40 )

    model = DecisionTreeClassifier (max_depth=3) # max_depth=3
    model.fit(x_train, y_train)
    return model, x_test, y_test

selection, sub_button = st.columns([1,1])

with selection:
    youSelection = st.radio('Select the target', ['IRR','TVPI'])
with sub_button:
    submited = st.button ("Predict !")

if submited and file:
    st.balloons()
    # st.snow()
    
    if youSelection == "IRR":
        model, x_test, y_test = buildTree (7)
        myPrediction = model.predict ([[fund_1_size, irr, tvpi, dpi, fund_2_size]])[0]
        message = fund_2_name + f" will be {myPrediction} quartile in term of IRR !"
        st.success(message)

    elif youSelection == "TVPI":
        model, x_test, y_test = buildTree (8)
        myPrediction = model.predict ([[fund_1_size, irr, tvpi, dpi, fund_2_size]])[0]
        message = fund_2_name + f" will be {myPrediction} quartile in term of TVPI !"
        st.success(message)

    y_pred = model.predict(x_test)
    labels_order =[1,2,3,4]
    f1 = f1_score (y_true=y_test, y_pred=y_pred, labels=labels_order, average='weighted')
    acc = round(accuracy_score (y_true=y_test, y_pred=y_pred),2)*100
    st.write (f"Accuracy:  {acc}%")
     

