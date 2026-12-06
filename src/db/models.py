from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Store(Base):
    """外卖门店表（含经纬度坐标，供 LBS 派单与门店菜单多级缓存使用）。"""

    __tablename__ = "stores"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    category: Mapped[str] = mapped_column(String(50), nullable=False)
    rating: Mapped[float] = mapped_column(Float, default=4.8)
    delivery_fee_cents: Mapped[int] = mapped_column(Integer, default=300)
    avg_prep_minutes: Mapped[int] = mapped_column(Integer, default=15)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    is_open: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    menu_items: Mapped[list["MenuItem"]] = relationship(
        back_populates="store", cascade="all, delete-orphan"
    )


class MenuItem(Base):
    """菜品与限量爆品表（阶段二 Redis Lua 原子扣减核心对象）。"""

    __tablename__ = "menu_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    price_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    stock: Mapped[int] = mapped_column(Integer, default=100)
    is_flash_sale: Mapped[bool] = mapped_column(Boolean, default=False)
    per_user_limit: Mapped[int] = mapped_column(Integer, default=10)
    description: Mapped[str] = mapped_column(Text, default="")

    store: Mapped["Store"] = relationship(back_populates="menu_items")


class Rider(Base):
    """骑手基础档案表（实时位置由阶段三 Redis Geo 维护）。"""

    __tablename__ = "riders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(60), nullable=False)
    phone: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="IDLE")  # IDLE / BUSY / OFFLINE
    rating: Mapped[float] = mapped_column(Float, default=4.9)


class Order(Base):
    """外卖订单主表（贯穿异步削峰落库、派单、超时关单与智能客服查询）。"""

    __tablename__ = "orders"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    store_id: Mapped[int] = mapped_column(ForeignKey("stores.id"), nullable=False, index=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("menu_items.id"), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
    total_cents: Mapped[int] = mapped_column(Integer, nullable=False)
    # PENDING_PAY -> PAID -> DISPATCHED -> DELIVERING -> COMPLETED / CANCELLED_TIMEOUT / REFUNDED
    status: Mapped[str] = mapped_column(String(32), default="PENDING_PAY", index=True)
    rider_id: Mapped[int | None] = mapped_column(ForeignKey("riders.id"), nullable=True)
    user_longitude: Mapped[float] = mapped_column(Float, default=115.8579)
    user_latitude: Mapped[float] = mapped_column(Float, default=28.6829)
    promised_minutes: Mapped[int] = mapped_column(Integer, default=35)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)