TARGET = "Return_Status"

#scaled
NUM_FEATURES = [
    "Product_Price", "Order_Quantity", "User_Age", "Discount_Applied",
    "price_per_unit", "discount_ratio", "actual_price",
    "is_high_discount", "is_bulk_order", "is_young_user"
]

#onehotencoding
CAT_FEATURES = [
    "Product_Category", "User_Gender", "User_Location",
    "Payment_Method", "Shipping_Method"
]

#drop
DROP_COLUMNS = [
    "Order_ID",              #indirect cols
    "Product_ID",
    "User_ID",
    "Order_Date",
    "Return_Date",            #only after a return
    "Return_Reason",
    "Days_to_Return"
]