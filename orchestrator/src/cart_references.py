# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which product, and which size, a cart request refers to."""

from __future__ import annotations

import re
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, ValidationError
from shared.commerce_contracts import CommerceError, ProductSummary
from shared.commerce_tools import ONE_SIZE, catalog_sizes, size_change_refusal, sold_size

from .agenttypes import Cart
from .catalog_format import _format_product_refs
from .product_records import (
    _normalize_product_name,
    _product_name_tokens,
    _product_name_tokens_match,
)

if TYPE_CHECKING:
    from .conversation_products import ProductEvidence


class AddCartItemsToolItemInput(BaseModel):
    product_ref: str = Field(
        ...,
        min_length=1,
        description="PRODUCT_REF returned by search_catalog_tool in this conversation.",
    )
    quantity: int = Field(
        default=1,
        ge=1,
        description="Quantity of this product to add.",
    )
    expected_display_name: str | None = Field(
        default=None,
        description=(
            "Shopper-facing product name the agent intends to add. When the "
            "shopper explicitly names the product, copy that exact product name."
        ),
    )
    size: str | None = Field(
        default=None,
        max_length=32,
        description=(
            "The size to add, exactly as the product lists it. Required when "
            "the product carries real sizes, and omitted when its only size "
            "is 'onesize' -- asking what size handbag someone wants is worse "
            "than not asking. Use only a size that product actually comes in; "
            "the sizes differ per product and are in its details."
        ),
    )


def _normalize_cart_add_tool_items(
    items: list[AddCartItemsToolItemInput] | list[dict[str, Any]],
) -> dict[tuple[str, str | None], dict[str, Any]]:
    normalized: dict[tuple[str, str | None], dict[str, Any]] = {}
    for item in items or []:
        try:
            parsed = (
                item
                if isinstance(item, AddCartItemsToolItemInput)
                else AddCartItemsToolItemInput.model_validate(item)
            )
            quantity = max(1, int(parsed.quantity or 1))
        except (TypeError, ValueError, ValidationError) as exc:
            raise ValueError("each item must include a PRODUCT_REF and quantity") from exc
        # Keyed on size as well as reference: asking for a 6 and an 8 of one
        # dress is two lines, and merging them would quietly halve the order.
        size = (parsed.size or "").strip() or None
        entry = normalized.setdefault(
            (parsed.product_ref, size),
            {
                "quantity": 0,
                "size": size,
                "expected_display_name": (
                    parsed.expected_display_name.strip()
                    if parsed.expected_display_name
                    else ""
                ),
            },
        )
        entry["quantity"] += quantity
        if not entry["expected_display_name"] and parsed.expected_display_name:
            entry["expected_display_name"] = parsed.expected_display_name.strip()
    return normalized


def _cart_add_scope_failures(
    user_query: str,
    requested_products: list[tuple[str, ProductSummary]],
    available_products: Any,
) -> list[tuple[str, str]]:
    """(ref, message) for requested products outside this turn's explicit request."""

    explicitly_named = _explicitly_named_products(user_query, available_products)
    if not explicitly_named:
        return []

    explicit_names = {
        _normalize_product_name(product.display_name) for product in explicitly_named
    }
    failures: list[tuple[str, str]] = []
    for product_ref, product in requested_products:
        if _normalize_product_name(product.display_name) in explicit_names:
            continue
        failures.append(
            (
                product_ref,
                f"- PRODUCT_REF '{product_ref}': selected '{product.display_name}' "
                "is outside the current explicit add request. The current request "
                f"names: {_format_product_refs(explicitly_named)}. Retry with "
                "matching PRODUCT_REF values only, or ask a clarification.",
            )
        )
    return failures


def _newest_showing(state: Any) -> dict[str, Any]:
    """The last set of products put in front of the shopper, or {}."""

    sets = [
        entry
        for entry in (getattr(state, "historical_product_sets", None) or [])
        if isinstance(entry, dict) and isinstance(entry.get("products"), list)
    ]
    return max(sets, key=lambda entry: entry.get("turn_seq") or 0) if sets else {}


def _identified_in_the_current_showing(state: Any) -> set[str]:
    """Products the record picked from the newest showing.

    Filed against the showing it was made from, so a newer showing retires
    the older set's choices without a rule to remember.
    """

    newest = _newest_showing(state)
    return {str(ref) for ref in (newest.get("system_identified") or []) if ref}


def _reference_candidates(
    evidence: ProductEvidence,
    recently_shown: Sequence[Any] = (),
) -> list[Any]:
    """The products a reference in this turn could be pointing at."""

    candidates = list(evidence.values())
    seen = {candidate.product_id for candidate in candidates}
    for entry in recently_shown or ():
        ref = entry.get("ref") if isinstance(entry, dict) else None
        name = entry.get("name") if isinstance(entry, dict) else None
        if not ref or not name or ref in seen:
            continue
        seen.add(ref)
        candidates.append(SimpleNamespace(product_id=ref, display_name=name))
    return candidates


def _the_only_one_on_screen_in_that_size(
    product: Any,
    size: str | None,
    recently_shown: Sequence[Any] = (),
) -> bool:
    """Whether the size given leaves exactly one product on screen it could be.

    Counts, from the sizes recorded with the newest showing, which products
    come in that size; it does not read what the shopper meant. Products the
    turn fetched afterwards were not on screen and do not count.
    """

    from .conversation_products import _same_reference

    wanted = (size or "").strip().casefold()
    if not wanted:
        return False
    fits: list[str] = []
    for entry in recently_shown or ():
        if not isinstance(entry, dict):
            continue
        ref, sizes = entry.get("ref"), entry.get("sizes")
        if not ref or not isinstance(sizes, list) or not sizes:
            # A showing that never recorded its sizes cannot narrow anything,
            # and guessing from silence is how a wrong dress reaches a cart.
            return False
        values = {str(value).strip().casefold() for value in sizes}
        if values != {ONE_SIZE} and wanted in values:
            fits.append(str(ref))
    return len(fits) == 1 and _same_reference(fits[0], str(product.product_id))


def _products_named_exactly(text: str, candidates: Any) -> list[Any]:
    """Candidates whose full catalog name the shopper actually wrote."""

    normalized_text = _normalize_product_name(text)
    if not normalized_text:
        return []
    padded = f" {normalized_text} "
    named: list[Any] = []
    seen: set[str] = set()
    for candidate in candidates:
        name = _normalize_product_name(getattr(candidate, "display_name", ""))
        if not name or f" {name} " not in padded:
            continue
        key = getattr(candidate, "product_id", None) or name
        if key in seen:
            continue
        seen.add(key)
        named.append(candidate)
    return named


def _explicitly_named_products(
    text: str,
    available_products: Any,
) -> list[ProductSummary]:
    """Exact name matches, then products whose name tokens overlap the text.

    The overlap half lets a shortened or misspelt name land; it is a reading,
    used for out-of-scope detection and never to choose what is written.
    """

    if not _normalize_product_name(text):
        return []
    products = list(available_products)
    matches: list[ProductSummary] = _products_named_exactly(text, products)
    seen = {product.product_id or product.display_name for product in matches}
    query_tokens = set(_product_name_tokens(text))
    for product in products:
        key = product.product_id or product.display_name
        if key in seen:
            continue
        product_tokens = _product_name_tokens(product.display_name)
        required_overlap = 3 if len(product_tokens) > 3 and matches else 2
        if not _product_name_tokens_match(
            query_tokens,
            product_tokens,
            required_overlap=required_overlap,
        ):
            continue
        seen.add(key)
        matches.append(product)
    return matches


def _shopper_words_this_conversation(state: Any) -> str:
    """Everything the shopper has typed, this turn and before.

    A size settled on an earlier turn ("do you have it in a 6?", then "yes, add
    it") still settles the add.
    """

    parts = [str(getattr(state, "query", "") or "")]
    for turn in getattr(state, "dialogue", None) or []:
        text = getattr(turn, "shopper_text", "")
        if text:
            parts.append(str(text))
    return "\n".join(parts)


def _most_recently_shown(state: Any) -> list[dict]:
    """The products of the newest showing."""

    return [
        item for item in _newest_showing(state).get("products") or [] if isinstance(item, dict)
    ]


def _cart_product_choice_note(
    product: Any,
    shopper_text: str,
    evidence: ProductEvidence,
    recently_shown: Sequence[Any] = (),
    already_identified: Sequence[str] = (),
    size: str | None = None,
) -> str:
    """Say when a product reached the cart from a description rather than a name.

    Discloses rather than refuses: a wrong line is visible and one click to
    remove, while a refusal costs a turn whenever it misjudges. Silent when the
    choice is settled by something checkable:

    - only one product it could have been
    - the shopper wrote the catalog's own name for it
    - the record picked it, by a ref it minted or a position it wrote down
    - they chose it earlier and no newer showing has retired that
    - the size they gave leaves one thing on screen it could be
    """

    candidates = _reference_candidates(evidence, recently_shown)
    if len(candidates) <= 1:
        return ""
    if _the_only_one_on_screen_in_that_size(product, size, recently_shown):
        return ""
    if any(
        getattr(match, "product_id", None) == product.product_id
        for match in _products_named_exactly(shopper_text, candidates)
    ):
        return ""
    if evidence.identified_by_the_system(product.product_id):
        return ""
    if str(product.product_id) in {str(ref) for ref in (already_identified or ())}:
        return ""
    return (
        f"CHOSEN FROM A DESCRIPTION: the shopper did not name "
        f"'{product.display_name}', and {len(candidates)} products were in "
        "play. It has been added. Say which one you took them to mean and "
        "offer to change it."
    )


def _cart_size_issue(
    product: Any,
    size: str | None,
    catalog_vocabulary: str = "",
) -> str:
    """Say why this size cannot be added, or "" if it can.

    Whether the store sells the size is the store's rule (`sold_size`, the one
    the gateway applies). On top of it, the shopper's own words must settle
    the size, by naming it on any turn or by their own "smallest" or
    "largest": a size the model picked from the range is asked for instead.
    """

    sold = sold_size(product, size)
    if isinstance(sold, CommerceError):
        return _store_refusal(sold, product, size)
    if sold is None:
        return ""
    chosen = (size or "").strip()
    sizes = catalog_sizes(product)
    if catalog_vocabulary and not _size_the_conversation_settles(
        chosen, sizes, catalog_vocabulary
    ):
        return (
            f"SIZE NOT CHOSEN. The shopper has not said what size, so "
            f"'{chosen}' is yours rather than theirs. "
            f"'{product.display_name}' is sold in {', '.join(sizes)}. Ask "
            "which one. Nothing was added."
        )
    return ""


def _store_refusal(error: CommerceError, product: Any, size: str | None) -> str:
    """The store's refusal of a cart change, in the words the model acts on."""

    name = product.display_name
    sizes = ", ".join(error.details.get("sizes") or catalog_sizes(product))
    if error.code == "size_required":
        return (
            f"SIZE REQUIRED. '{name}' is sold in {sizes}. Ask the shopper "
            "which size and add it then. Nothing was added."
        )
    if error.code == "size_not_sold":
        return (
            f"SIZE '{(size or '').strip()}' is not sold for '{name}'. "
            f"Available: {sizes}. Ask the shopper which of those they want. "
            "Nothing was added."
        )
    if error.code == "no_other_size":
        return (
            f"'{name}' is sold in one size, so this line has no size to "
            "change. If the shopper meant a different item, call "
            "get_cart_tool and use that line's CART_LINE_ID."
        )
    if error.code == "out_of_stock":
        return (
            f"OUT OF STOCK. {error.message} Tell the shopper, and offer "
            "another size or product. Nothing was added."
        )
    return f"{error.message} Nothing was added."


def _one_size_note(product: Any, size: str | None) -> str:
    """Say a size was dropped because this product comes in only one.

    Not a refusal, but the dropped size must not be repeated back as the
    product's size.
    """

    chosen = (size or "").strip()
    if not chosen or catalog_sizes(product) != [ONE_SIZE]:
        return ""
    if chosen.casefold() == ONE_SIZE:
        return ""
    return (
        f"- {product.display_name}: added as one size. This product is sold "
        f"in one size only, so the '{chosen}' was not applied and must not be "
        "described to the shopper as its size."
    )


#: The shopper's own way of naming a size without saying the number.
_SMALLEST_WORDS = ("smallest", "littlest", "tiniest")
_LARGEST_WORDS = ("largest", "biggest")


def _size_the_conversation_settles(
    chosen: str,
    sizes: list[str],
    catalog_vocabulary: str,
) -> bool:
    """Whether the shopper's own words settle on this size.

    Matched on word boundaries, so "5" inside "$159.99" is not a size.
    """

    if re.search(rf"\b{re.escape(chosen)}\b", catalog_vocabulary, flags=re.IGNORECASE):
        return True
    spoken = catalog_vocabulary.casefold()
    if any(word in spoken for word in _SMALLEST_WORDS):
        return chosen.casefold() == sizes[0].casefold()
    if any(word in spoken for word in _LARGEST_WORDS):
        return chosen.casefold() == sizes[-1].casefold()
    return False


def _cart_resize_issue(product: Any, size: str) -> str:
    """Say why this line cannot move to this size, or "" if it can.

    The store's rule (`size_change_refusal`, the one the gateway applies):
    stricter than an add, since a product sold in one size has no second
    size to move to, so a resize against it is a misread line.
    """

    refusal = size_change_refusal(product, size)
    return _store_refusal(refusal, product, size) if refusal else ""


def _cart_line_by_id(cart_line_id: str, cart: Cart) -> dict[str, Any] | None:
    if not cart.contents:
        return None
    target = (cart_line_id or "").strip()
    if not target:
        return None
    for item in cart.contents:
        if str(item.get("cart_line_id") or "").strip() == target:
            return item
    return None
