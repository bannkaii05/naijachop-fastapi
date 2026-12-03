"""
NaijaChop Food Ordering API
---------------------------
A FastAPI REST API for managing meals and customer orders.
All data lives in Python lists/dictionaries (in-memory) - no database is used,
so everything resets when the server restarts.

Run with:  uvicorn main:app --reload
Docs at:   http://127.0.0.1:8000/docs
"""

from enum import Enum
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Response, status
from pydantic import BaseModel, ConfigDict, EmailStr, Field, StrictBool

app = FastAPI(
    title="NaijaChop API",
    description="Manage meals and customer food orders for NaijaChop.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class OrderStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    cancelled = "cancelled"


class PaymentMethod(str, Enum):
    cash = "cash"
    bank_transfer = "bank_transfer"
    card = "card"


# ---------------------------------------------------------------------------
# Meal models
# ---------------------------------------------------------------------------
class MealCreate(BaseModel):
    """Payload for creating a meal. Also used as the base for responses."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=2, description="Name of the meal (min 2 characters)")
    description: str = Field(min_length=1, description="Short description (cannot be empty)")
    price: float = Field(gt=0, description="Price in Naira (must be greater than 0)")
    category: str = Field(min_length=1, description="e.g. local, continental, snacks")
    is_available: StrictBool = Field(default=True, description="Is the meal currently available?")


class MealUpdate(BaseModel):
    """Payload for updating a meal. Send only the fields you want to change."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: Optional[str] = Field(default=None, min_length=2)
    description: Optional[str] = Field(default=None, min_length=1)
    price: Optional[float] = Field(default=None, gt=0)
    category: Optional[str] = Field(default=None, min_length=1)
    is_available: Optional[StrictBool] = None


class MealResponse(MealCreate):
    id: int


# ---------------------------------------------------------------------------
# Order models (nested)
# ---------------------------------------------------------------------------
class Customer(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Customer name (cannot be empty)")
    email: EmailStr
    phone: str = Field(min_length=7, description="Customer phone number")


class DeliveryAddress(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    street: str = Field(min_length=1)
    city: str = Field(min_length=1)
    state: str = Field(min_length=1)


class OrderedMeal(BaseModel):
    meal_id: int = Field(gt=0, description="ID of the meal being ordered")
    quantity: int = Field(gt=0, description="Number of portions (must be greater than 0)")


class OrderCreate(BaseModel):
    customer: Customer
    delivery_address: DeliveryAddress
    items: List[OrderedMeal] = Field(min_length=1, description="At least one meal is required")
    payment_method: PaymentMethod


class OrderUpdate(BaseModel):
    """Payload for updating an order. Send only the fields you want to change."""

    customer: Optional[Customer] = None
    delivery_address: Optional[DeliveryAddress] = None
    items: Optional[List[OrderedMeal]] = Field(default=None, min_length=1)
    payment_method: Optional[PaymentMethod] = None
    status: Optional[OrderStatus] = None


class OrderResponse(BaseModel):
    order_id: int
    customer: Customer
    delivery_address: DeliveryAddress
    items: List[OrderedMeal]
    total_amount: float
    payment_method: PaymentMethod
    status: OrderStatus


# ---------------------------------------------------------------------------
# In-memory storage
# ---------------------------------------------------------------------------
meals: List[dict] = [
    {"id": 1, "name": "Jollof Rice", "description": "Smoky party jollof rice served with fried plantain",
     "price": 2500.0, "category": "local", "is_available": True},
    {"id": 2, "name": "Egusi Soup with Pounded Yam", "description": "Rich melon seed soup with assorted meat",
     "price": 4000.0, "category": "local", "is_available": True},
    {"id": 3, "name": "Pepper Soup", "description": "Spicy goat meat pepper soup",
     "price": 3000.0, "category": "local", "is_available": False},
    {"id": 4, "name": "Chicken Burger", "description": "Grilled chicken burger with fries",
     "price": 3500.0, "category": "continental", "is_available": True},
    {"id": 5, "name": "Meat Pie", "description": "Flaky pastry filled with minced beef",
     "price": 800.0, "category": "snacks", "is_available": True},
    {"id": 6, "name": "Chin Chin", "description": "Crunchy fried dough snack",
     "price": 500.0, "category": "snacks", "is_available": True},
]
orders: List[dict] = []

# Counters guarantee unique IDs that are never reused, even after deletions.
id_counters = {"meal": len(meals), "order": 0}


def next_id(kind: str) -> int:
    id_counters[kind] += 1
    return id_counters[kind]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def find_meal(meal_id: int) -> Optional[dict]:
    return next((meal for meal in meals if meal["id"] == meal_id), None)


def get_meal_or_404(meal_id: int) -> dict:
    meal = find_meal(meal_id)
    if meal is None:
        raise HTTPException(status_code=404, detail=f"Meal with ID {meal_id} not found.")
    return meal


def get_order_or_404(order_id: int) -> dict:
    order = next((o for o in orders if o["order_id"] == order_id), None)
    if order is None:
        raise HTTPException(status_code=404, detail=f"Order with ID {order_id} not found.")
    return order


def validate_items_and_get_total(items: List[OrderedMeal]) -> float:
    """Check every ordered meal exists and is available, then compute the total."""
    total = 0.0
    for item in items:
        meal = find_meal(item.meal_id)
        if meal is None:
            raise HTTPException(
                status_code=404,
                detail=f"Cannot place order: meal with ID {item.meal_id} does not exist.",
            )
        if not meal["is_available"]:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot place order: '{meal['name']}' (ID {item.meal_id}) is currently unavailable.",
            )
        total += meal["price"] * item.quantity
    return round(total, 2)


def ensure_order_is_editable(order: dict) -> None:
    if order["status"] in (OrderStatus.cancelled.value, OrderStatus.completed.value):
        raise HTTPException(
            status_code=400,
            detail=f"Order {order['order_id']} is already {order['status']} and cannot be modified.",
        )


# ---------------------------------------------------------------------------
# General endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["General"])
def read_root():
    return {"message": "Welcome to the NaijaChop API. Visit /docs to explore the endpoints."}


@app.get("/health", tags=["General"])
def health_check():
    return {"status": "healthy", "service": "NaijaChop API", "version": app.version}


# ---------------------------------------------------------------------------
# Meal endpoints
# ---------------------------------------------------------------------------
@app.get("/meals", response_model=List[MealResponse], tags=["Meals"])
def get_meals(
    category: Optional[str] = None,
    is_available: Optional[bool] = None,
    search: Optional[str] = None,
):
    """List meals. Optional filters: category, is_available, search (by name)."""
    results = meals
    if category is not None:
        results = [m for m in results if m["category"].lower() == category.strip().lower()]
    if is_available is not None:
        results = [m for m in results if m["is_available"] == is_available]
    if search is not None:
        results = [m for m in results if search.strip().lower() in m["name"].lower()]
    return results


@app.get("/meals/{meal_id}", response_model=MealResponse, tags=["Meals"])
def get_meal(meal_id: int):
    return get_meal_or_404(meal_id)


@app.post("/meals", response_model=MealResponse, status_code=status.HTTP_201_CREATED, tags=["Meals"])
def create_meal(meal: MealCreate):
    new_meal = meal.model_dump()
    new_meal["id"] = next_id("meal")
    meals.append(new_meal)
    return new_meal


@app.put("/meals/{meal_id}", response_model=MealResponse, tags=["Meals"])
def update_meal(meal_id: int, updates: MealUpdate):
    meal = get_meal_or_404(meal_id)
    changes = updates.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(status_code=400, detail="No fields provided to update.")
    meal.update(changes)
    return meal


@app.delete("/meals/{meal_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Meals"])
def delete_meal(meal_id: int):
    meal = get_meal_or_404(meal_id)
    meals.remove(meal)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Order endpoints
# ---------------------------------------------------------------------------
@app.get("/orders", response_model=List[OrderResponse], tags=["Orders"])
def get_orders(
    status: Optional[OrderStatus] = None,
    customer_email: Optional[str] = None,
):
    """List orders. Optional filters: status, customer_email."""
    results = orders
    if status is not None:
        results = [o for o in results if o["status"] == status.value]
    if customer_email is not None:
        wanted = customer_email.strip().lower()
        results = [o for o in results if o["customer"]["email"].lower() == wanted]
    return results


@app.get("/orders/{order_id}", response_model=OrderResponse, tags=["Orders"])
def get_order(order_id: int):
    return get_order_or_404(order_id)


@app.post("/orders", response_model=OrderResponse, status_code=201, tags=["Orders"])
def create_order(order: OrderCreate):
    total_amount = validate_items_and_get_total(order.items)
    new_order = {
        "order_id": next_id("order"),
        "customer": order.customer.model_dump(mode="json"),
        "delivery_address": order.delivery_address.model_dump(mode="json"),
        "items": [item.model_dump() for item in order.items],
        "total_amount": total_amount,
        "payment_method": order.payment_method.value,
        "status": OrderStatus.pending.value,
    }
    orders.append(new_order)
    return new_order


@app.put("/orders/{order_id}", response_model=OrderResponse, tags=["Orders"])
def update_order(order_id: int, updates: OrderUpdate):
    order = get_order_or_404(order_id)
    ensure_order_is_editable(order)

    if not updates.model_dump(exclude_none=True):
        raise HTTPException(status_code=400, detail="No fields provided to update.")

    # Validate new items first so a bad request never leaves the order half-updated.
    if updates.items is not None:
        new_total = validate_items_and_get_total(updates.items)
        order["items"] = [item.model_dump() for item in updates.items]
        order["total_amount"] = new_total
    if updates.customer is not None:
        order["customer"] = updates.customer.model_dump(mode="json")
    if updates.delivery_address is not None:
        order["delivery_address"] = updates.delivery_address.model_dump(mode="json")
    if updates.payment_method is not None:
        order["payment_method"] = updates.payment_method.value
    if updates.status is not None:
        order["status"] = updates.status.value
    return order


@app.delete("/orders/{order_id}", response_model=OrderResponse, tags=["Orders"])
def cancel_order(order_id: int):
    """Cancel an order. The record is kept and its status becomes 'cancelled'."""
    order = get_order_or_404(order_id)
    if order["status"] == OrderStatus.cancelled.value:
        raise HTTPException(status_code=400, detail=f"Order {order_id} is already cancelled.")
    if order["status"] == OrderStatus.completed.value:
        raise HTTPException(status_code=400, detail=f"Order {order_id} is completed and cannot be cancelled.")
    order["status"] = OrderStatus.cancelled.value
    return order
