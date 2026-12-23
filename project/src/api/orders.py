"""Order endpoints: receive orders and report what happened to them."""

from __future__ import annotations

import hmac
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Response, Security
from fastapi.security import APIKeyHeader
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from src.api.dependencies import OrderStoreDep, SettingsDep
from src.live_orders import LiveOrderStore, OrderConflictError, QueueFullError
from src.logging_config import get_logger

logger = get_logger(__name__)
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
OrderId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class OrderItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stock_code: str = Field(min_length=1, max_length=32)
    quantity: int = Field(gt=0, le=1_000_000)
    unit_price: float = Field(gt=0, le=100_000, allow_inf_nan=False)


class Order(BaseModel):
    """One customer order. The order id makes resending it safe."""

    model_config = ConfigDict(extra="forbid")

    order_id: OrderId
    customer_id: int = Field(ge=1, le=2**53)
    ordered_at: AwareDatetime = Field(description="When it was placed, with a time zone.")
    country: str = Field(min_length=1, max_length=60)
    items: list[OrderItem] = Field(min_length=1, max_length=500)

    @field_validator("ordered_at")
    @classmethod
    def _plausible(cls, value: datetime) -> datetime:
        if value.year < 2000:
            raise ValueError("ordered_at is too old")
        if value > datetime.now(timezone.utc) + timedelta(days=1):
            raise ValueError("ordered_at is in the future")
        return value

    def to_record(self) -> dict:
        """Plain values for the queue, with the time in UTC like the batch data."""
        record = self.model_dump(mode="json")
        utc = self.ordered_at.astimezone(timezone.utc).replace(tzinfo=None)
        return record | {"ordered_at": utc.isoformat()}


class OrderReceipt(BaseModel):
    order_id: str
    result: Literal["accepted", "already_received"]


class OrderStatus(BaseModel):
    order_id: str
    customer_id: int
    status: Literal["pending", "working", "done", "failed"]
    attempts: int
    error: str | None


def authorised_store(
    settings: SettingsDep, store: OrderStoreDep, key: Annotated[str | None, Security(_key_header)]
) -> LiveOrderStore:
    """Allow only senders with the key. Without a configured key, nothing is open."""
    if settings.orders_api_key is None or store is None:
        raise HTTPException(503, "Order intake is off. Set ORDERS_API_KEY to turn it on.")
    expected = settings.orders_api_key.get_secret_value().encode()
    if not hmac.compare_digest((key or "").encode(), expected):
        raise HTTPException(401, "Missing or wrong API key", headers={"WWW-Authenticate": "ApiKey"})
    return store


StoreDep = Annotated[LiveOrderStore, Depends(authorised_store)]
router = APIRouter(prefix="/orders")


@router.post("", status_code=202, response_model=OrderReceipt, summary="Receive an order")
def receive_order(order: Order, store: StoreDep, response: Response) -> OrderReceipt:
    """Queue an order. Resending the same one is safe and returns 200."""
    try:
        new = store.accept(order.to_record())
    except OrderConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except QueueFullError as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": "5"}) from exc
    except store.unavailable as exc:
        logger.exception("Order queue unavailable")
        raise HTTPException(
            503, "The order was not stored. Send it again.", headers={"Retry-After": "5"}
        ) from exc
    if not new:
        response.status_code = 200
    return OrderReceipt(
        order_id=order.order_id, result="accepted" if new else "already_received")


@router.get("/{order_id}", response_model=OrderStatus, summary="What happened to an order")
def order_status(store: StoreDep, order_id: Annotated[str, Path(max_length=64)]) -> OrderStatus:
    status = store.status(order_id)
    if status is None:
        raise HTTPException(404, f"No order {order_id}")
    return OrderStatus(**status)
