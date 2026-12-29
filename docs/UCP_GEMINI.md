# Gemini and UCP: What a UCP Layer Would Add

This store does not implement the
[Universal Commerce Protocol (UCP)](https://ucp.dev/). Gemini shops it today
as a custom MCP app; see [Gemini over MCP](GEMINI_MCP.md). This page explains
what UCP would add, and sketches how a UCP layer would fit this store. It is a
design note, not a description of running code.

The store's address appears as `shop.example.com`; put your own store's
address in its place.

## Contents

- [Two ways Gemini can reach a store](#two-ways-gemini-can-reach-a-store)
- [Which UCP feature fits this store](#which-ucp-feature-fits-this-store)
- [The proposed design](#the-proposed-design)
- [What it would take to go live](#what-it-would-take-to-go-live)
- [Later: native checkout](#later-native-checkout)

## Two ways Gemini can reach a store

| | Custom MCP app (built) | UCP (not built) |
| --- | --- | --- |
| Who connects the store | The shopper, in Gemini's Developer Mode | Google, after the store is approved in Merchant Center |
| Who can use it | Shoppers who added the app | Gemini and AI Mode in Search shoppers |
| Who calls whom | Gemini calls the store's tools during the chat | Google calls the store's UCP API at checkout |
| Where the cart lives | In the store, from the first add | With Google while the shopper browses; in the store after transfer |
| Protocol | MCP tools named by the store | UCP: standard shapes for carts and checkouts |
| How the shopper pays | On the store's page, from the checkout link | On the store's page (cart transfer) or in Google's checkout with Google Pay (native checkout) |

The two can run side by side. They would share the catalog, the cart service
and the checkout link.

## Which UCP feature fits this store

Google offers two UCP integrations:

- **[Cart transfer](https://developers.google.com/merchant/ucp/guides/overview/cart-overview)**
  (`dev.ucp.shopping.cart`). The shopper builds a basket in Gemini or AI Mode;
  Google keeps it and makes no store calls while they browse. When the
  shopper chooses "Checkout on merchant", Google sends one `POST /carts` with
  every item. The store creates the cart and answers with a `continue_url`
  to its own cart page, and Google sends the shopper there. Payment handlers
  and orders are not required.
- **[Native checkout](https://developers.google.com/merchant/ucp/guides/overview/native-checkout)**
  (`dev.ucp.shopping.checkout`). Google shows its own checkout screen and the
  shopper pays with Google Pay. The store must create and update checkout
  sessions, take the payment and place the order, within Google's latency
  targets.

**Cart transfer fits this store.** It matches what the store already does:
the checkout link is a `continue_url` with an expiry. Native checkout needs
payments and orders, which this reference store doesn't have.

## The proposed design

### Where it lives

A new door in the agent gateway, next to the Poppy and MCP doors. The
retailer's agent (orchestrator) is not involved: like MCP, this is a direct
call with no AI on the store's side.

```mermaid
sequenceDiagram
    participant S as Shopper
    participant Gm as Gemini or AI Mode (Google)
    participant G as Agent gateway (UCP door)
    participant C as Catalog
    participant K as Cart service
    S->>Gm: browses, adds items to Google's basket
    Note over Gm: no store calls while browsing
    S->>Gm: "Checkout on merchant"
    Gm->>G: POST /ucp/v1/carts (line_items)
    G->>C: check each item and size
    G->>K: create a cart with the items
    G-->>Gm: cart, totals, continue_url, expires_at
    Gm-->>S: opens continue_url
    S->>G: GET /cart/... (the store's cart page)
```

### The parts

| Part | What it does | Reuses |
| --- | --- | --- |
| `GET /.well-known/ucp` | Publishes the store's UCP profile: version `2026-04-08`, the REST endpoint, and the cart capability. Public, no sign-in. | How `/.well-known/poppy.json` is served |
| `POST /ucp/v1/carts` | Checks every line, creates a new cart, and returns it with a `continue_url` | The batch add's checks, the cart service, `checkout.expiring_link` |
| A product feed for Merchant Center | Lists every product and size with an ID that the store can read back | The catalog |
| Gateway settings | Turns the door on and holds the credential Google uses | `agent_gateway` settings, rate limits and the trace |

The profile would look like this:

```json
{
  "ucp": {
    "version": "2026-04-08",
    "services": {
      "dev.ucp.shopping": [
        {
          "version": "2026-04-08",
          "spec": "https://ucp.dev/2026-04-08/specification/overview",
          "transport": "rest",
          "endpoint": "https://shop.example.com/ucp/v1",
          "schema": "https://ucp.dev/2026-04-08/services/shopping/rest.openapi.json"
        }
      ]
    },
    "capabilities": {
      "dev.ucp.shopping.cart": [
        {
          "version": "2026-04-08",
          "spec": "https://ucp.dev/2026-04-08/specification/cart",
          "schema": "https://ucp.dev/2026-04-08/schemas/shopping/cart.json"
        }
      ]
    }
  }
}
```

### One cart transfer

Google sends the items:

```json
{ "line_items": [ { "item": { "id": "generated:3185c59c1cab8b83:6" }, "quantity": 2 } ] }
```

The store answers with the cart and where to send the shopper:

```json
{
  "ucp": { "version": "2026-04-08", "capabilities": { "dev.ucp.shopping.cart": [{ "version": "2026-04-08" }] } },
  "id": "<cart id>",
  "line_items": [
    {
      "id": "<line id>",
      "item": { "id": "generated:3185c59c1cab8b83:6", "title": "Black Satin Lace-Up Dress", "price": 6999 },
      "quantity": 2,
      "totals": [ { "type": "subtotal", "amount": 13998 }, { "type": "total", "amount": 13998 } ]
    }
  ],
  "currency": "USD",
  "totals": [
    { "type": "subtotal", "amount": 13998 },
    { "type": "total", "amount": 13998, "display_text": "Estimated total (taxes calculated at checkout)" }
  ],
  "continue_url": "https://shop.example.com/cart/<signed link>",
  "expires_at": "2026-12-29T21:30:00Z"
}
```

Prices are already in minor units (cents) in this store, as UCP expects.

### Design choices

- **One item ID per product and size.** This store's cart needs a size;
  UCP's line item has only an item ID. The feed would list each size as its
  own item, such as `generated:3185c59c1cab8b83:6`, and the gateway would
  split it back into product and size.
- **The cart service still holds the rules.** The transfer goes through the
  same checks as `add_to_cart`. An unknown product, a size not sold or an
  item out of stock comes back as a UCP message on that line. The exact error
  shapes should follow Google's
  [Cart API reference](https://developers.google.com/merchant/ucp/implementation/2026-04-08/cart-api).
- **A new anonymous cart per transfer.** Google sends no shopper identity, so
  each transfer starts a new cart. As on the MCP door, where a first add's
  `idempotency_key` names its cart, the cart should come from the request's
  idempotency key, so a retried transfer reaches the same cart. The
  `continue_url` is the only way back to it.
- **The link is the checkout link.** `continue_url` and `expires_at` come
  from `checkout.expiring_link`, so the page and its expiry are the same as
  on the other two paths.
- **Google must prove who it is.** Google supports API keys, OAuth 2.0 and
  mutual TLS for these calls; see its
  [authentication guide](https://developers.google.com/merchant/ucp/guides/overview/authentication).
  An API key in the gateway settings is the simplest fit.
- **The same safety rails.** Rate limits, the request size limit and the
  protocol trace (`door=ucp`) apply as on the other doors.
- **The checkout page must let the shopper finish.** Google hands the
  shopper to the store "to complete payment and place the order". Today the
  page is read-only, which is enough to test the transfer, but not for real
  shoppers.

### Muse could use it too

Poppy has a UCP extension: `poppy.json` lists UCP under `extensions`, and a
personal agent sends its Poppy Session header on UCP calls. With that, a Muse
shopper's UCP cart could be the same cart as on the Poppy and MCP doors. Muse
would need the full cart operations (get, update, cancel), not only the
create call that Google's cart transfer uses. See the
[Poppy UCP extension](https://personalagentprotocol.org/docs/1.0/extensions/ucp).

## What it would take to go live

1. Build and test the profile and `POST /carts`, using the
   [UCP conformance tests](https://github.com/Universal-Commerce-Protocol).
2. Publish a Merchant Center product feed whose IDs match the cart transfer
   item IDs.
3. In Merchant Center's
   [UCP integration hub](https://developers.google.com/merchant/ucp/guides/merchant-center/integration),
   choose "Transfer to merchant cart", run the Create Cart simulation, and
   validate.
4. Google decides when the store goes live; until then, no Gemini shopper can
   reach it through UCP.

## Later: native checkout

Native checkout would add checkout sessions (`POST /checkout-sessions`,
update, complete, cancel), a Google Pay payment handler and a payment
gateway, orders, and Google's latency targets for each call. That is a
different scope: a store that takes payments.
