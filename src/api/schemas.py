from pydantic import BaseModel, Field


class FlashSaleRequest(BaseModel):
    user_id: str = Field(..., min_length=1, examples=["user_001"])
    item_id: int = Field(..., ge=1, examples=[1])
    quantity: int = Field(default=1, ge=1, le=20)
    user_longitude: float = Field(default=115.8150)
    user_latitude: float = Field(default=28.6680)


class RiderLocationUpdate(BaseModel):
    longitude: float
    latitude: float


class ServiceChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1, examples=["user_001"])
    message: str = Field(..., min_length=1, max_length=1000, examples=["我的外卖怎么还没到，帮忙催一下"])
    order_id: str | None = None
    session_id: str | None = None