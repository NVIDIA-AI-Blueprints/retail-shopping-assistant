# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import time
from contextlib import asynccontextmanager

import anyio.to_thread
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from shared.commerce_contracts import AddCartItemInput, AddCatalogItemInput, CommerceError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from .catalog_check import CatalogUnavailable, vet_add, vet_resize
from .conversations import create_conversation_router, sweep_abandoned_turns
from .database import (
    DATABASE_URL,
    Base,
    SessionLocal,
    begin_write_transaction,
    build_engine,
    configured_max_concurrent_requests,
    engine,
)
from .migrations import (
    cart_mutation_digest,
    expected_schema_version,
    run_schema_migrations,
)
from .models import (
    CartItem,
    CartMutation,
    CartQuantityIdempotency,
    ConversationEvent,
    ConversationProjection,
    ConversationTurn,
    SchemaMigration,
    User,
)

__all__ = (
    "Base",
    "CartItem",
    "CartMutation",
    "CartQuantityIdempotency",
    "ConversationEvent",
    "ConversationProjection",
    "ConversationTurn",
    "DATABASE_URL",
    "SchemaMigration",
    "User",
    "build_engine",
)


def _run_schema_migrations() -> None:
    run_schema_migrations(engine)



def _sweep_abandoned_turns(
    *,
    now: float | None = None,
    timeout_seconds: int | None = None,
) -> int:
    return sweep_abandoned_turns(
        SessionLocal,
        now=now,
        timeout_seconds=timeout_seconds,
    )



class CartQuantityUpdate(BaseModel):
    quantity: int = Field(ge=0)
    idempotency_key: str = Field(..., min_length=1)

MAX_ITEMS = 10

class CartItemRequest(BaseModel):
    """A product, size and quantity: the catalog supplies the name and price."""

    product_id: str = Field(..., min_length=1)
    quantity: int = Field(default=1, ge=1)
    size: str | None = Field(default=None, max_length=32)

class CartItemsAdd(BaseModel):
    items: list[CartItemRequest] = Field(..., min_length=1, max_length=MAX_ITEMS)
    idempotency_key: str = Field(..., min_length=1)

class CartLineRemoval(BaseModel):
    cart_line_id: str = Field(..., min_length=1)
    #: The whole line if left out; more than the line holds removes the line.
    quantity: int | None = Field(default=None, ge=1)

class CartLinesRemove(BaseModel):
    lines: list[CartLineRemoval] = Field(..., min_length=1, max_length=MAX_ITEMS)
    idempotency_key: str = Field(..., min_length=1)

    @field_validator("lines")
    @classmethod
    def _each_line_once(cls, lines: list[CartLineRemoval]) -> list[CartLineRemoval]:
        ids = [line.cart_line_id for line in lines]
        if len(set(ids)) != len(ids):
            raise ValueError("name each cart line once")
        return lines

class CartSizeChange(BaseModel):
    size: str = Field(..., min_length=1, max_length=32)
    #: The line's quantity if left out.
    quantity: int | None = Field(default=None, ge=1)
    idempotency_key: str = Field(..., min_length=1)

def _match_threadpool_to_the_connection_pool() -> None:
    """Stop the threadpool admitting more work than there are connections.

    Every endpoint here takes ``get_db``, a synchronous dependency, so FastAPI
    runs it in anyio's threadpool. That pool defaults to forty threads and knows
    nothing about how many database connections exist, so it will happily start
    more sessions than the pool can supply and leave the surplus blocking. Tie
    it to the same number the engine was built with.
    """

    anyio.to_thread.current_default_thread_limiter().total_tokens = (
        configured_max_concurrent_requests()
    )


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _match_threadpool_to_the_connection_pool()
    _run_schema_migrations()
    _sweep_abandoned_turns()
    yield


app = FastAPI(lifespan=_lifespan)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

app.include_router(create_conversation_router(get_db))


def _cart_item_dict(item: CartItem) -> dict:
    result = {
        "cart_line_id": item.cart_line_id,
        "item": item.item,
        "amount": item.amount,
        "price": item.price,
    }
    if item.product_id:
        result["product_id"] = item.product_id
    if item.size:
        result["size"] = item.size
    return result


def _lock_cart(db, user_id: int) -> None:
    """Serialise mutations of one cart: each reads a line, then writes it."""

    begin_write_transaction(db, f"cart:{user_id}")


def _replay_cart_mutation(
    db,
    user_id: int,
    idempotency_key: str,
    operation: str,
    stable_target_id: str,
    canonical_digest: str,
) -> dict | None:
    """The first answer to this key, under the cart lock; 409 if it was another change."""
    return _recorded_answer(
        db, user_id, idempotency_key, operation, stable_target_id, canonical_digest
    )


def _recorded_answer(
    db,
    user_id: int,
    idempotency_key: str,
    operation: str,
    stable_target_id: str,
    canonical_digest: str,
) -> dict | None:
    record = db.query(CartMutation).filter(
        CartMutation.user_id == user_id,
        CartMutation.idempotency_key == idempotency_key,
    ).first()
    if record is None:
        return None
    if (
        record.operation != operation
        or record.stable_target_id != stable_target_id
        or record.canonical_digest != canonical_digest
    ):
        raise HTTPException(
            status_code=409,
            detail="Idempotency key was already used for a different cart mutation",
        )
    return json.loads(record.response_body)


def _commit_cart_mutation(
    db,
    *,
    user_id: int,
    idempotency_key: str,
    operation: str,
    stable_target_id: str,
    canonical_digest: str,
    response: dict,
) -> dict:
    db.add(
        CartMutation(
            user_id=user_id,
            idempotency_key=idempotency_key,
            operation=operation,
            stable_target_id=stable_target_id,
            canonical_digest=canonical_digest,
            response_body=json.dumps(response),
        )
    )
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        replay = _replay_cart_mutation(
            db,
            user_id,
            idempotency_key,
            operation,
            stable_target_id,
            canonical_digest,
        )
        if replay is None:
            raise
        return replay
    return response


def _cart_item_for_add(
    db, user_id: int, product_id: str, size: str | None = None
) -> CartItem | None:
    """Find the line this add should merge into.

    Keyed on size as well as product: a 6 and an 8 of one dress are two things
    the shopper owns, not one line of quantity two.
    """

    return db.query(CartItem).filter(
        CartItem.user_id == user_id,
        CartItem.product_id == product_id,
        CartItem.size.is_(None) if size is None else CartItem.size == size,
    ).first()


@app.get("/user/{user_id}/cart")
def report_cart(user_id: int, db=Depends(get_db)):
    cart_items = db.query(CartItem).filter(CartItem.user_id == user_id).all()
    if not cart_items:
        return {
            "user_id": user_id,
            "cart": []
        }
    else:
        return {
            "user_id": user_id,
            "cart": [_cart_item_dict(item) for item in cart_items]
        }

@app.post("/user/{user_id}/cart/items/remove")
def remove_cart_lines(user_id: int, request: CartLinesRemove, db=Depends(get_db)):
    """Remove from every line named, or from none.

    A line the cart does not hold refuses the whole request with a 404 that
    names the missing lines.
    """

    key = request.idempotency_key
    lines = [line.model_dump() for line in request.lines]
    digest = cart_mutation_digest("remove_lines", "lines", {"lines": lines})
    try:
        _lock_cart(db, user_id)
        replay = _replay_cart_mutation(db, user_id, key, "remove_lines", "lines", digest)
        if replay is not None:
            return replay
        ids = [line.cart_line_id for line in request.lines]
        held = {
            row.cart_line_id: row
            for row in db.query(CartItem).filter(
                CartItem.user_id == user_id, CartItem.cart_line_id.in_(ids)
            )
        }
        missing = [line_id for line_id in ids if line_id not in held]
        if missing:
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "cart_line_not_found",
                    "message": "Nothing was removed: the cart does not hold every line named.",
                    "cart_line_ids": missing,
                },
            )
        changed = []
        removed = []
        for line in request.lines:
            row = held[line.cart_line_id]
            taken = min(row.amount, line.quantity or row.amount)
            remaining = row.amount - taken
            cart_line = _cart_item_dict(row)
            cart_line["amount"] = remaining
            changed.append(cart_line)
            removed.append(f"{taken} of '{row.item}'")
            if remaining == 0:
                db.delete(row)
            else:
                row.amount = remaining
        response = {
            "user_id": user_id,
            "cart_lines": changed,
            "message": "Removed " + ", ".join(removed),
        }
        return _commit_cart_mutation(
            db,
            user_id=user_id,
            idempotency_key=key,
            operation="remove_lines",
            stable_target_id="lines",
            canonical_digest=digest,
            response=response,
        )
    except Exception:
        db.rollback()
        raise

@app.put("/user/{user_id}/cart/{cart_line_id}/quantity")
def update_cart_quantity(
    user_id: int,
    cart_line_id: str,
    quantity_update: CartQuantityUpdate,
    db=Depends(get_db),
):
    canonical_digest = cart_mutation_digest(
        "update",
        cart_line_id,
        {"quantity": quantity_update.quantity},
    )
    try:
        _lock_cart(db, user_id)
        replay = _replay_cart_mutation(
            db,
            user_id,
            quantity_update.idempotency_key,
            "update",
            cart_line_id,
            canonical_digest,
        )
        if replay is not None:
            return replay
        cart_item = db.query(CartItem).filter(
            CartItem.cart_line_id == cart_line_id,
            CartItem.user_id == user_id,
        ).first()
        if not cart_item:
            raise HTTPException(status_code=404, detail="Cart line not found")
        item = cart_item.item
        cart_line = _cart_item_dict(cart_item)
        cart_line["amount"] = quantity_update.quantity
        if quantity_update.quantity == 0:
            db.delete(cart_item)
        else:
            cart_item.amount = quantity_update.quantity
        response = {
            "user_id": user_id,
            "cart_line": cart_line,
            "message": f"Updated '{item}' to quantity {quantity_update.quantity}.",
        }
        return _commit_cart_mutation(
            db,
            user_id=user_id,
            idempotency_key=quantity_update.idempotency_key,
            operation="update",
            stable_target_id=cart_line_id,
            canonical_digest=canonical_digest,
            response=response,
        )
    except Exception:
        db.rollback()
        raise

def _catalog_unavailable(exc: CatalogUnavailable) -> HTTPException:
    return HTTPException(
        status_code=503,
        detail={"error": "catalog_unavailable", "message": f"The catalog could not answer: {exc}"},
    )


def _refused(refused: list[dict]) -> HTTPException:
    return HTTPException(
        status_code=422,
        detail={
            "error": "refused",
            "message": "Nothing was added: the catalog does not allow every item.",
            "refused": refused,
        },
    )


def _refusal(error: CommerceError) -> dict:
    sizes = error.details.get("sizes")
    return {"error": error.code, "message": error.message, **({"sizes": sizes} if sizes else {})}


def _put_line(db, user_id: int, item: AddCartItemInput) -> CartItem:
    """Merge into the line of this product and size, or start one, at the catalog's price."""
    price = item.unit_price.amount if item.unit_price else None
    line = _cart_item_for_add(db, user_id, item.product_id, item.size)
    if line:
        line.amount += item.quantity
        line.price = price
    else:
        line = CartItem(
            user_id=user_id,
            product_id=item.product_id,
            item=item.display_name,
            amount=item.quantity,
            price=price,
            size=item.size,
        )
        db.add(line)
    db.flush()
    return line


@app.post("/user/{user_id}/cart/items")
def add_cart_items(user_id: int, request: CartItemsAdd, db=Depends(get_db)):
    """Add every item or none, each checked against the catalog.

    A product the catalog does not have, has no price for, does not sell in
    the size asked, or marks out of stock refuses the whole request with a 422
    that lists each refused item. Adding a product and size the cart holds adds
    to that line.
    """

    key = request.idempotency_key
    items = [item.model_dump() for item in request.items]
    digest = cart_mutation_digest("add_items", "items", {"items": items})
    # A retry answers as before without asking the catalog again; the lock
    # below checks once more.
    replay = _recorded_answer(db, user_id, key, "add_items", "items", digest)
    if replay is not None:
        return replay

    vetted: list[AddCartItemInput] = []
    refused: list[dict] = []
    try:
        for index, item in enumerate(request.items):
            result = vet_add(
                AddCatalogItemInput(
                    user_id=str(user_id),
                    product_id=item.product_id,
                    quantity=item.quantity,
                    size=item.size,
                    idempotency_key=f"{key}:{index}",
                )
            )
            if isinstance(result, CommerceError):
                refused.append({"index": index, "product_id": item.product_id, **_refusal(result)})
            else:
                vetted.append(result)
    except CatalogUnavailable as exc:
        raise _catalog_unavailable(exc) from None
    if refused:
        raise _refused(refused)

    try:
        _lock_cart(db, user_id)
        replay = _replay_cart_mutation(db, user_id, key, "add_items", "items", digest)
        if replay is not None:
            return replay
        lines = [_put_line(db, user_id, item) for item in vetted]
        response = {
            "user_id": user_id,
            "cart_lines": [_cart_item_dict(line) for line in lines],
            "message": "Added " + ", ".join(f"{i.quantity} of '{i.display_name}'" for i in vetted),
        }
        return _commit_cart_mutation(
            db,
            user_id=user_id,
            idempotency_key=key,
            operation="add_items",
            stable_target_id="items",
            canonical_digest=digest,
            response=response,
        )
    except Exception:
        db.rollback()
        raise


@app.put("/user/{user_id}/cart/{cart_line_id}/size")
def change_cart_line_size(
    user_id: int, cart_line_id: str, request: CartSizeChange, db=Depends(get_db)
):
    """Move a line to another size the catalog sells, in one step.

    The new size merges into a line the cart already holds of it; the old line
    goes. Both happen or neither does.
    """

    key = request.idempotency_key
    digest = cart_mutation_digest(
        "resize", cart_line_id, {"size": request.size, "quantity": request.quantity}
    )
    replay = _recorded_answer(db, user_id, key, "resize", cart_line_id, digest)
    if replay is not None:
        return replay
    held = db.query(CartItem).filter(
        CartItem.user_id == user_id, CartItem.cart_line_id == cart_line_id
    ).first()
    if held is None:
        raise HTTPException(status_code=404, detail="Cart line not found")
    try:
        result = vet_resize(
            AddCatalogItemInput(
                user_id=str(user_id),
                product_id=held.product_id,
                quantity=request.quantity or held.amount,
                size=request.size,
                idempotency_key=key,
            )
        )
    except CatalogUnavailable as exc:
        raise _catalog_unavailable(exc) from None
    if isinstance(result, CommerceError):
        raise HTTPException(status_code=422, detail=_refusal(result))

    try:
        _lock_cart(db, user_id)
        replay = _replay_cart_mutation(db, user_id, key, "resize", cart_line_id, digest)
        if replay is not None:
            return replay
        held = (
            db.query(CartItem)
            .populate_existing()
            .filter(CartItem.user_id == user_id, CartItem.cart_line_id == cart_line_id)
            .first()
        )
        if held is None:
            raise HTTPException(status_code=404, detail="Cart line not found")
        quantity = request.quantity or held.amount
        result = result.model_copy(update={"quantity": quantity})
        if (held.size or "").casefold() == (result.size or "").casefold():
            held.amount = quantity
            line = held
        else:
            db.delete(held)
            db.flush()
            line = _put_line(db, user_id, result)
        response = {
            "user_id": user_id,
            "cart_line": _cart_item_dict(line),
            "replaced_cart_line_id": None if line is held else cart_line_id,
            "message": f"Changed '{line.item}' to size {line.size}.",
        }
        return _commit_cart_mutation(
            db,
            user_id=user_id,
            idempotency_key=key,
            operation="resize",
            stable_target_id=cart_line_id,
            canonical_digest=digest,
            response=response,
        )
    except Exception:
        db.rollback()
        raise


@app.post("/user/{user_id}/clear")
def clear_user(user_id: int, db=Depends(get_db)):
    # The cart goes explicitly. `CartItem.user_id` carries no foreign key onto
    # `users`, so deleting the user cascades nothing.
    cart_lines = (
        db.query(CartItem).filter(CartItem.user_id == user_id).delete(
            synchronize_session=False
        )
    )
    user = db.query(User).filter(User.id == user_id).first()
    if not user and not cart_lines:
        raise HTTPException(status_code=404, detail="User not found")
    if user:
        db.delete(user)
    db.commit()
    return {
        "user_id": user_id,
        "deleted_cart_lines": cart_lines,
        "deleted_context": bool(user),
        "message": (
            f"In response to the user's request, deleted {cart_lines} cart "
            f"line(s) and the stored context for user {user_id}"
        ),
    }

@app.get("/ready")
def readiness_check(db=Depends(get_db)):
    """Readiness, which unlike /health is allowed to say no.

    Liveness answers "is this process alive"; readiness answers "should this pod
    be sent shopper traffic". They need different answers during a rollout: a
    pod that has started but not finished its migrations is alive and must not
    receive requests, and with only /health a load balancer cannot tell.

    It checks what this pod needs in order to serve, and nothing downstream. A
    readiness probe that checks its dependencies turns one service's outage into
    every service's outage, and takes the whole deployment out rather than the
    part that is actually broken.
    """

    expected = expected_schema_version()
    try:
        applied = db.execute(
            text("SELECT MAX(version) FROM schema_migrations")
        ).scalar()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"database unavailable: {type(exc).__name__}",
        ) from exc

    if applied is None or applied < expected:
        raise HTTPException(
            status_code=503,
            detail=f"schema at {applied}, needs {expected}",
        )
    return {"status": "ready", "schema_version": applied}


@app.get("/health")
async def health_check():
    """Liveness, and deliberately the one endpoint still on the event loop.

    Every other endpoint here is a plain `def`, so FastAPI runs it in the
    threadpool and sixty-four of them can be in flight. This one stays on the
    loop so that a busy service still answers it instantly: a liveness probe
    that queues behind sixty-four database calls reports a loaded pod as a dead
    one and gets it killed. Left here, it fails only when the event loop itself
    is stuck, which is the condition worth restarting a pod for -- and is
    exactly how the connection-pool wedge was caught.

    It is not a readiness probe; see /ready, which is allowed to say no.
    """
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": "1.0.0"
    }
