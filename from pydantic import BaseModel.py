from pydantic import BaseModel

class Item(BaseModel):
    name: str
    description: str
    price: float

item = Item(name = "hat", description= "blue", price=150)
print(item)

