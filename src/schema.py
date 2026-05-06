from pydantic import BaseModel, Field, field_validator
from typing import Literal


#Pydantic model that validates every incoming API request
class OrderInput(BaseModel):
    Product_Price: float = Field(gt=0)
    Order_Quantity: int = Field(gt=0)
    User_Age: int = Field(ge=10, le=100)
    Discount_Applied: float = Field(ge=0)

    Product_Category: Literal["Electronics", "Clothing", "Home", "Books", "Toys"]
    User_Gender:      Literal["Male", "Female"]
    Payment_Method:   Literal["Credit Card", "Debit Card", "PayPal", "Gift Card"]
    Shipping_Method:  Literal["Standard", "Express", "Next-Day"]
    User_Location: str = Field(min_length=1)

    @field_validator("User_Location")           #pass ul data here before performing other validations or assigning the value
    @classmethod
    def clean_location(cls, v: str) -> str:
        #remove accidental spaces from breaking category matching
        return v.strip()

#What the API sends back after a successful prediction
class PredictResponse(BaseModel):
    return_probability: float   # e.g. 0.73
    will_return:        bool    # True if probability >= 0.5
    risk_level:         str     # "low" / "medium" / "high"