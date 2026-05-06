import streamlit as st
import requests

st.title("E-commerce Return Predictor")

data = {
    "Product_Price": st.number_input("Price", 1.0),
    "Order_Quantity": st.number_input("Quantity", 1),
    "User_Age": st.slider("Age", 10, 100),
    "Discount_Applied": st.number_input("Discount", 0.0),

    "Product_Category": st.selectbox("Category",
        ['Electronics', 'Clothing', 'Home', 'Books', 'Toys']),
    "User_Gender": st.selectbox("Gender", ["Male", "Female"]),
    "User_Location": st.text_input("Location"),
    "Payment_Method": st.selectbox("Payment",
        ['Credit Card', 'Debit Card', 'PayPal', 'Gift Card']),
    "Shipping_Method": st.selectbox("Shipping",
        ['Standard', 'Express', 'Next-Day'])
}

if st.button("Predict"):
    try:
        res = requests.post("http://127.0.0.1:8000/predict", json=data, timeout=5)

        if res.status_code == 200:
            result = res.json()
            st.write("Return Probability:", result["return_probability"])
            st.write("Will Return:", result["will_return"])
            st.write("Risk Level:", result["risk_level"])
        else:
            st.error(res.text)

    except requests.exceptions.ConnectionError:
        st.error("FastAPI server is not running")

    except requests.exceptions.Timeout:
        st.error("Request timed out")