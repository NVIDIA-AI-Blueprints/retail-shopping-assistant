# Agent gateway (optional)

An optional add-on that lets a shopper's personal agent find this store and
talk to its shopping assistant. It speaks the
[Personal Agent Protocol (Poppy) 1.0](https://personalagentprotocol.org/docs/1.0/spec),
the protocol Meta's Muse looks for first. It implements the protocol, not any
one agent.

The blueprint does not need it. A standard deployment
(`docker compose up` or `python scripts/model_config.py deploy`) does not
build, start, or depend on it, and no other service knows it exists.
Deleting this folder removes it completely.

> **Status: in development.** This version serves the discovery document
> (`/.well-known/poppy.json`), a health check, checkout links, MCP tools for
> the catalog and cart (`/mcp`), and lets a verified personal agent hold a
> full Poppy conversation.

## Where it sits

The gateway is a second front door to the store, beside the web UI. Poppy
conversations go to the orchestrator, as the UI's do; the MCP catalog and
cart tools call the catalog and cart services the orchestrator uses. It is not
part of the shopping pipeline.

```text
Browser -> nginx :3000 -> /api/* --------------------> orchestrator :8009 -> catalog, memory, rails
Personal agent -> TLS proxy -> agent_gateway :8020 --^ (Poppy)
                  (only /.well-known/poppy.json,      \-> catalog, memory (MCP tools)
                   /poppy/, /mcp and /cart/)
```

- It uses the store's shared commerce code in `../shared`, mounted at
  `/app/shared` as for the other services.
- The gateway listens on host loopback only. A TLS reverse proxy in front of
  it forwards exactly `/.well-known/poppy.json`, `/poppy/`, `/mcp` and `/cart/`.
- Its cart tools are a thin layer over the store's cart service (the memory
  service's cart endpoints). The cart service checks every add and size
  change against the catalog, so an agent gets the same answers the website
  and the shopping assistant do.
- Guardrails run inside the orchestrator. The gateway does not override the
  deployment's guardrail setting, so a public Poppy deployment should run with
  `GUARDRAILS_AVAILABLE=true` (see [docs/GUARDRAILS.md](../docs/GUARDRAILS.md)).

## Turning it on

Set the required settings (below), then start the gateway beside the stack:

```bash
export PUBLIC_BASE_URL=https://shop.example.com
export POPPY_ID_SECRET="$(openssl rand -hex 32)"   # keep it: changing it empties every cart
export PRODUCT_IMAGE_BASE_URL="$PUBLIC_BASE_URL"
docker compose -f docker-compose.yaml -f docker-compose-agents.yaml up -d --build --no-deps agent-gateway
```

`--no-deps` starts only the gateway beside a stack that is already running.
To start everything at once instead, source the stack's env profile first, as
for any Compose command.

Then publish it on `PUBLIC_BASE_URL` with TLS, sending the gateway's paths to
it and everything else to the storefront. With a Cloudflare Tunnel, the
ingress rules are:

```yaml
ingress:
  - hostname: shop.example.com
    path: ^/(\.well-known/poppy\.json$|poppy/|mcp$|cart/)
    service: http://localhost:8020
  - hostname: shop.example.com
    service: http://localhost:3000
  - service: http_status:404
```

## What it offers

The discovery document advertises signed-out Sessions only (no `auth` block,
so no sign-in or OAuth server), two channels, and `web.disabled: true`, which
asks personal agents to use them instead of browsing the storefront:

- `agent`: the Poppy conversation with the shopping assistant (below).
- `apis`: the [MCP tools](#mcp-tools) at `/mcp`, for agents that do their own
  reasoning. The same tools work for agents without Poppy, such as a custom
  app added by URL in Gemini.

[Personal Agents and the Store](../docs/PERSONAL_AGENTS.md) explains both
paths and which part of the store handles each step.

The conversation endpoint is `/poppy/conversations`:

| Request | What happens |
| --- | --- |
| `POST /poppy/conversations` | Starts a conversation with its first message. `201` with `conversation_id`. |
| `POST /poppy/conversations/{id}/messages` | Sends another message. `202` with `conversation_id`. |
| `GET /poppy/conversations/{id}/events` | Reads events after `cursor`, holding up to `wait` seconds. |
| `POST /poppy/conversations/{id}/handoff` | Asks for a person. `202`. No staff answer Poppy conversations, so `handoff` goes to `pending` and back to `none`, and a message says no one is available. |
| `POST /poppy/conversations/{id}/handoff/cancel` | `202`. Changes nothing, since no handoff stays pending. |
| `POST /poppy/conversations/{id}/close` | Closes at once. `202`. A message not yet answered is dropped; later messages, handoffs and cancels get `409 conversation_closed`. Events stay readable. The cart is kept. |

Every `POST` takes a request `id` in its body, and also takes `wait` (and
`cursor`) to return a read of the events instead, as spec 8.3 describes.

Each reply is a `message` event with the shopping assistant's text, and, when
it showed products, `data.products`: each with `product_id`, `name`,
`category`, `brand`, `group`, `price` (`amount` in cents, `currency`), `image_url`
and, for a product sold in sizes, `sizes`.
A message's `text`, and its `data` as JSON, go to the orchestrator as one
query; a message with only `context` (such as `user_available`) is recorded
and not sent.

A Direct Conversation (`parent_conversation_id`, spec 8.10), where the shopper
talks with the store themselves, is answered by the same assistant and
continues the parent's history, so the shopper needn't repeat what their agent
already said. While it is open the parent takes no messages
(`409 direct_conversation_open`). The store never asks for the shopper, so it
sends no `user_requested` events, and a `user_requested_event_id` is
`400 invalid_request`.

Not supported in this version: streaming (`Accept: text/event-stream` gets
JSON, as spec 8.6 allows), sign-in, and extensions.

## Settings

| Variable | Required | Meaning |
| --- | --- | --- |
| `PUBLIC_BASE_URL` | For agents outside | The public `https://host[:port]` the TLS proxy serves, with no path. It becomes `organization.domain` (with the port unless 443) and the audience every Session must name. Unset, the gateway serves only `/health` and the catalog tools at `/mcp`: no Poppy routes, `poppy.json`, checkout links or cart tokens. An invalid one stops startup. |
| `STORE_NAME` | No | `organization.name` in the discovery document. |
| `AGENT_DESCRIPTION` | No | What the shopping assistant can help with, shown to personal agents. |
| `ALLOWED_AGENTS` | No | Comma-separated `client_id` URLs of the personal agents this store accepts. Empty means every request is refused. A refused agent is logged as `agent not accepted: '<client_id>'`, which is how you learn the URL to add. |
| `IAT_WINDOW_S` | No | How far, in seconds, a Session JWT's `iat` may be from the gateway's clock. Default 60. |
| `AGENT_CACHE_TTL_S` | No | How long, in seconds, an agent's metadata and public keys are cached. Default 300. |
| `POPPY_ID_SECRET` | With `PUBLIC_BASE_URL` | At least 32 random bytes (`openssl rand -hex 32`). Keys the orchestrator handles below. Changing it gives every shopper a new, empty cart. |
| `ORCHESTRATOR_URL` | No | Default `http://orchestrator:8009`, the Compose network address. |
| `TURN_TIMEOUT_S` | No | How long one shopper turn may take, in seconds. Default 180. |
| `PRODUCT_IMAGE_BASE_URL` | No | A public `https://` address that serves the storefront's `/images/`, such as its public link. Product image paths are made absolute with it; without it, products are sent without images. |
| `CATALOG_RETRIEVER_URL` | No | Default `http://catalog-retriever:8010`, where the MCP tools read the catalog. |
| `MEMORY_RETRIEVER_URL` | No | Default `http://memory-retriever:8011`, the cart service the MCP cart tools and checkout links use. |
| `CHECKOUT_LINK_TTL_S` | No | How long, in seconds, a checkout link opens its cart. Default 86400 (one day). |
| `RATE_LIMIT_PER_MINUTE` | No | Requests one caller may make in any minute, to any route but `/health`. Default 120. |
| `CHAT_RATE_LIMIT_PER_MINUTE` | No | Messages to the assistant (starting a conversation or sending a message) one caller may send in any minute. Each runs the model. Default 20. |
| `CHAT_RATE_LIMIT_TOTAL_PER_MINUTE` | No | Messages to the assistant from all callers together in any minute, which bounds the model's cost. Default 200. |
| `CLIENT_IP_HEADER` | Behind a proxy | The header the proxy in front sets to the client's address, such as `CF-Connecting-IP` behind Cloudflare. Without it every request seems to come from the proxy. Set it only when every request comes through that proxy, since a caller can send any header. |

## Rate limits

Every request but `/health` counts against its caller's per-minute budget.
Starting a conversation or sending a message also counts against a smaller
per-caller budget for messages and a store-wide one, since each runs the
model. Past a budget the reply is `429` with `Retry-After` (seconds) and
`{"error": "rate_limited", "error_description": "..."}`.

A personal agent serves many shoppers from a few addresses, so a request with
a `Poppy-Session` counts against that shopper's budget (the agent's `iss` and
the shopper's `sub`); any other request counts against its client's address.
The Session is only read to pick the budget, not verified: a forged one gets a
fresh per-caller budget but no more of the store-wide one, which is what
bounds the model's cost.

The budgets are kept in memory, so they hold for one gateway process. Running
more than one replica would need them in a shared store.

## Protocol trace

The gateway logs one `poppy.trace` line for each discovery, MCP, conversation
and checkout-page request: the agent, the door, the MCP method and tool or the
conversation action, the result and the time taken.

```text
poppy.trace door=mcp action=tools/call agent=https://muse.ai/poppy/agent.json shopper=1f0c9a2e tool=get_cart status=200 outcome=ok ms=8
```

A shopper appears only as a short hash of their Poppy User ID. Session JWTs,
cart tokens, idempotency keys and message text are never written.
[Muse over Poppy](../docs/POPPY_MUSE.md) walks through a real
session with this trace.

## How a turn reaches the orchestrator

Each Poppy message becomes one `POST /query/stream` call carrying only the
shopper's text and handles the gateway derives with HMAC-SHA256 under
`POPPY_ID_SECRET`:

- `cart_id`: one per shopper (the agent's `client_id` and the Poppy User ID),
  shared across that shopper's conversations. The orchestrator's `/cart` route
  trusts whoever holds a `cart_id`, so it must not be guessable.
- `conversation_id`: one per Poppy conversation.
- `request_id`: one per Poppy request, so an exact retry replays the stored
  answer instead of running the turn again.

The request has no `guardrails` field, so the deployment's guardrail setting
applies, and never `cart`, `context` or `retrieved`. The reply's text and its
products (ID, name, category, group, price, image) are kept; an orchestrator
error is logged and never forwarded.

## MCP tools

`POST /mcp` is an MCP server (Streamable HTTP, protocol 2025-06-18 or
2025-11-25) that lets any agent use the store directly, with its own model
doing the talking. It runs store actions only; the shopping assistant is not
involved.

| Tool | What it does |
| --- | --- |
| `search_products` | Finds products matching a description (`query`, optional `limit` up to 20). |
| `get_product` | One product by `product_id`, with its description and sizes. |
| `get_cart` | The cart's lines (`cart_line_id`, product, size, quantity, `unit_price`) and `subtotal`. |
| `add_to_cart` | Adds up to 10 `items`, each a `product_id` with `quantity`, and `size` for a sized product. Name, price and image come from the catalog. Every item is checked before any is added; if one is refused, nothing is, and `details.refused` lists each refusal. |
| `update_cart_item` | Sets a line's `quantity`; `0` removes it. With a new `size`, moves the line to that size in one step, checked like an add; a line already of that size takes the quantity, and `replaced_cart_line_id` names the line that went. |
| `create_checkout_link` | A [checkout link](#checkout-links) to the cart, for the shopper to open, and `expires_at` (ISO 8601, UTC). |

Each call shops for one cart:

- With a `Poppy-Session` header, it is verified as for `/poppy/`, and the cart
  is that shopper's: the same cart their Poppy conversations use. A header
  that fails verification is `400 invalid_session`, never ignored.
- Without one, the cart is the one a `cart_token` names. The first
  `add_to_cart` without a token returns a new one; the agent sends it with
  later cart calls. The token is the only credential, like a checkout link,
  and is kept only as a keyed hash.

The cart service refuses an item if the catalog has no such product or no price for it,
does not sell the size asked for, or marks the product, or that size's
variant, `out_of_stock`. Stock the catalog leaves `unknown` (the bundled
catalog has no stock data) is allowed.

Adding a product and size the cart already holds adds to that line's
quantity. `add_to_cart` and `update_cart_item` require an `idempotency_key`,
a new unique string for each change: the same key replays the first result
instead of changing the cart twice, so a caller can retry safely. Without a
key a retry can't be told from a second change, so a change without one is
refused (`invalid_arguments`). An add writes every item in one
transaction, so a failure leaves the cart as it was.

Cart changes are marked as writes (`readOnlyHint: false`, and
`destructiveHint` for `update_cart_item`), so agents ask the shopper first.

Products have the same shape as in Poppy replies. A failure is a tool result
with `isError: true` and a body of `error` (a code), `message` and, for a size
problem, `details.sizes`; internal details are not passed on.

The server is stateless: no `Mcp-Session-Id`, no server stream (`GET` is
`405`), and replies are JSON. A request with an `Origin` header other than
`PUBLIC_BASE_URL` is refused, so a web page elsewhere can't call it from a
shopper's browser.

## Checkout links

`GET /cart/{token}` shows the cart a checkout link names, read-only: this demo
store takes no orders. The token names the cart and an expiry, signed with
`POPPY_ID_SECRET`, so it can't be edited to reach another cart or to last
longer. A bad or expired link gets `404` and reads no cart. Pages are sent
with `Cache-Control: no-store` and `Referrer-Policy: no-referrer`, since the
link is the only credential.

## Conversations

The gateway keeps each Poppy conversation's events and state (`working`,
`handoff`, `responder`, `closed`) and the request IDs it accepted, so it can
answer reads, cursors and retries as spec 8 requires. What the shopping agent
remembers, and the cart, stay in the memory service.

- Messages in one conversation are sent to the orchestrator one at a time, in
  the order accepted. Different conversations run side by side.
- An exact retry returns the original response; the same request ID with a
  different path or body is `409 request_id_conflict`. Request IDs are unique
  per shopper.
- Reads hold for at most 30 seconds (a larger `wait` is capped) and return at
  most 100 events at a time.
- This state lives in the gateway process only. Run a single gateway process
  (one container, one worker). A restart forgets open Poppy conversations;
  a personal agent that sends to one afterwards gets `404
  conversation_not_found` and starts a new conversation, with the shopper's
  cart intact.
- A conversation idle for 24 hours is dropped, and at most 10,000 are kept
  (the least recently used goes first).

## Security

Every `/poppy/` request is checked before anything else happens:

- `Poppy-Version` must be a 1.x version, otherwise `400 version_unsupported`
  (spec 3.4).
- The `Poppy-Session` header is verified as spec 5.2 and 5.3 describe: the
  agent's delegation is checked against a key from its `jwks_uri`, the Session
  JWT against the delegated key, then `aud`, `htm`, `htu` and `iat`. Any failure
  is `400 invalid_session`.
- A request with an `Authorization` header is refused: this store offers
  signed-out Sessions only.
- The gateway fetches metadata and keys only for agents in `ALLOWED_AGENTS`,
  only over HTTPS, without following redirects, only from hosts that resolve
  to public addresses, and at most 64 KiB per document. The `jwks_uri` must be
  on the `client_id`'s host.

Known limits: the public-address check resolves the host before connecting, so
it does not stop a DNS answer that changes in between; and a reused `jti` is
not rejected (the spec allows either).

## Development

```bash
cd agent_gateway
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```
