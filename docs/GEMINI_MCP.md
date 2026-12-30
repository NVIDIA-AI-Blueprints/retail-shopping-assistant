# Gemini Shops the Store over MCP

Google's Gemini doesn't speak Poppy. A shopper connects a store to Gemini by
adding the store's MCP server as a custom app, and Gemini then calls the
store's tools directly. This guide explains that path: how the shopper sets it
up, what Gemini sends, which part of the store answers, and how the cart is
kept without any shopper identity.

For both paths side by side, and who handles what on each, start with
[Personal Agents and the Store](PERSONAL_AGENTS.md). For the Muse path, see
[Muse over Poppy](POPPY_MUSE.md).

The store's address appears as `shop.example.com`; put your own store's
address in its place.

## Watch it first

[![Gemini shops over MCP: an 83-second walkthrough](images/gemini-shopping-explainer.jpg)](videos/gemini-shopping-explainer.mp4)

[Gemini shops over MCP](videos/gemini-shopping-explainer.mp4) (83 seconds):
an edited recording of a real session against the test store, with on-screen
notes for each step: finding a dress, adding it, changing the size and
quantity, a size the store doesn't sell, removing an item, and a new chat
without the cart token. The store in the recording is a test deployment.

## Contents

- [Watch it first](#watch-it-first)
- [Who serves what](#who-serves-what)
- [Connecting the store to Gemini](#connecting-the-store-to-gemini)
- [How Gemini talks to the store](#how-gemini-talks-to-the-store)
- [The cart without an identity](#the-cart-without-an-identity)
- [Following one tool call through the store](#following-one-tool-call-through-the-store)
- [The session, step by step](#the-session-step-by-step)
- [A minimal exchange](#a-minimal-exchange)
- [MCP compliance](#mcp-compliance)
- [Limits of this path](#limits-of-this-path)

## Who serves what

```text
Shopper <-> Gemini (Google's servers)
              |
              |  HTTPS, MCP JSON-RPC, no identity
              v
        TLS proxy (Cloudflare Tunnel): only the gateway's paths reach the store
              |
              v
        agent_gateway :8020  /mcp ---------> catalog-retriever (search, product details)
                                   \-------> memory-retriever (cart, every cart rule)
                             /cart/{link} -> read-only checkout page
        nginx :3000 /images/  product images Gemini shows
```

| Part | Runs where | Serves |
| --- | --- | --- |
| Shopper | Gemini web or mobile app | Adds the store once, asks in plain words, and approves every cart change. |
| Gemini | Google's servers | All the reasoning: understanding the shopper, choosing tools, comparing products, styling. Keeps the cart token between calls. |
| TLS proxy | Cloudflare | HTTPS for the store's address; forwards only the gateway's paths and `/images/`. |
| Agent gateway | This store | The MCP server: validates each call, issues cart tokens, turns a token into a cart key, makes checkout links, applies rate limits, writes the trace. |
| Catalog retriever | This store | Search and product details. |
| Memory service | This store | The cart, with every rule: product, price, size, quantity, idempotency. |

The retailer's agent (the store's own shopping assistant, the orchestrator)
takes no part in this path. Gemini does the thinking; the store supplies facts
and keeps the cart.

## Connecting the store to Gemini

The shopper does this once, on a computer.

**Requirements, as Google lists them:** 18 or over, in the US, signed in with a
personal Google account (not work or school), Gemini History on, and Gemini
in English. Availability varies by account.

1. Open `gemini.google.com/devmode`, or go to **Settings** → **Connected Apps**
   → **Custom apps** → **Add a custom app**.
2. In **Developer Mode**, choose **Choose an app** → **+ Create new**.
3. Enter the MCP server URL, `https://shop.example.com/mcp`.
4. Leave the OAuth fields (**Additional settings** or **Advanced features**)
   empty. This store has no sign-in.
5. Accept the security notice, name the app, check that the six actions are
   listed, and connect.

From then on, the shopper types `@` and picks the app to make sure Gemini uses
the store. Developer Mode also shows each tool's schema and safety badges,
and an event log of every call.

### Why there is no sign-in

An MCP server that wants sign-in publishes OAuth metadata. This store
publishes none: `/.well-known/oauth-protected-resource` returns `404`, so a
client connects without credentials. The store has no shopper accounts.
Instead, a cart belongs to whoever holds its cart token (below).

## How Gemini talks to the store

Every call is one HTTPS `POST /mcp` carrying a JSON-RPC 2.0 message.

```json
{"jsonrpc": "2.0", "id": 1, "method": "initialize",
 "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "...", "version": "..."}}}
```

| Method | Store's answer |
| --- | --- |
| `initialize` | The protocol version (`2025-11-25` or `2025-06-18`), the `tools` capability, the store's name, and instructions for agents. |
| `notifications/initialized` | `202`, no body. |
| `tools/list` | The six tools, each with a JSON Schema for its arguments and safety hints. |
| `tools/call` | The tool's result as text and as `structuredContent`, with `isError` set when the store refused. |
| `GET /mcp` | `405`. The store doesn't open server-to-client streams, which MCP allows. |

The instructions returned by `initialize` tell the agent how to use the
store:

> Tools for this store's catalog and cart. Search with the shopper's own
> words, then use a product_id from the results. Prices are in minor units
> (cents). The first add_to_cart returns a cart_token: send it with every
> later cart call, or the shopper gets a new, empty cart. Agents that send a
> Poppy-Session header don't need one. To finish, give the shopper the
> create_checkout_link URL.

### The tools and their safety hints

| Tool | What it does | `readOnlyHint` | `destructiveHint` |
| --- | --- | --- | --- |
| `search_products` | Products matching a description | true | false |
| `get_product` | One product's details and sizes | true | false |
| `get_cart` | The cart's lines and subtotal | true | false |
| `add_to_cart` | Adds items, all or none | false | false |
| `update_cart_item` | Changes a line's size or quantity; quantity 0 removes it | false | true |
| `create_checkout_link` | A signed, expiring link to the cart | true | false |

Every tool has `openWorldHint: false`, because it acts only on this store.
Gemini uses these hints when it asks the shopper to approve an action. Google
says Gemini requires confirmation for every write action from a custom app.

## The cart without an identity

Gemini sends no Poppy Session, so the store can't tell one shopper from
another. The cart lives in a **cart token** instead:

1. The first `add_to_cart` without a `cart_token` creates a new cart and
   returns its token with the result. The token is 32 bytes derived from the
   add's `idempotency_key` with `POPPY_ID_SECRET`, so if the answer is lost, a
   retry with the same key reaches the same cart and gets the same answer.
   This add is refused, before anything is written, if its key is shorter
   than 16 characters: two shoppers could pick the same short key. Later
   changes carry the token, so any key works for them.

   ```json
   {"cart_lines": [{"cart_line_id": "...", "product_id": "generated:3185c59c1cab8b83", "name": "Black Satin Lace-Up Dress",
                    "quantity": 1, "size": "4", "unit_price": {"amount": 6999, "currency": "USD"}}],
    "cart_token": "Xk2...43 characters"}
   ```

2. Gemini sends that `cart_token` with every later cart call: `get_cart`,
   `add_to_cart`, `update_cart_item` and `create_checkout_link`.
3. The gateway turns the token into the cart's key with a keyed hash
   (HMAC-SHA256 under `POPPY_ID_SECRET`). The store never stores the token,
   and a made-up token is refused as `invalid_cart_token`.
4. A cart call without a token gets an empty cart from `get_cart`, and
   `cart_token_required` from the tools that change the cart.

The token is the only key to the cart, so the cart lasts as long as Gemini
keeps the token. Within one chat, it does. A new chat usually means a new
cart, unless the shopper pastes the old token or checkout link back in.

Cart changes also need an `idempotency_key`, a new unique string for each
change. If Gemini retries after a timeout with the same key, the change is
made once.

## Following one tool call through the store

Here Gemini adds a dress to an existing cart.

```mermaid
sequenceDiagram
    participant S as Shopper
    participant Gm as Gemini
    participant G as Agent gateway
    participant Mem as Memory service (cart)
    participant C as Catalog
    S->>Gm: Add the Black Satin Lace-Up Dress in size 4
    Gm->>S: Approve add_to_cart?
    S->>Gm: Approve
    Gm->>G: POST /mcp tools/call add_to_cart (product_id, size, cart_token, idempotency_key)
    G->>G: rate limit, Origin, arguments, cart_token -> cart key
    G->>Mem: add items (cart key, idempotency key)
    Mem->>C: product exists? price? size 4 sold?
    Mem-->>G: cart line, or a refusal listing the sizes
    G-->>Gm: result (cart_lines, cart_token)
    Gm->>S: Added: 1 x Black Satin Lace-Up Dress, size 4, $69.99
```

| Step | Part | What happens |
| --- | --- | --- |
| 1 | Gemini | Picks `add_to_cart` and fills in the `product_id` from an earlier search, the size, the `cart_token` and a new `idempotency_key`. It asks the shopper to approve. |
| 2 | TLS proxy | Forwards `POST /mcp` to the gateway and sets `CF-Connecting-IP`. |
| 3 | Agent gateway | Counts the call against the caller's per-minute budget. It refuses a browser `Origin` from another site, and checks the arguments against the schema. A missing `idempotency_key` is `invalid_arguments`. |
| 4 | Agent gateway | Turns the `cart_token` into the cart key. |
| 5 | Memory service | Checks the product against the catalog, takes the name and price from the catalog, and checks that size 4 is sold. It adds the line and records the `idempotency_key`. |
| 6 | Agent gateway | Returns the line with the price in cents, and the token again. Writes one trace line. |
| 7 | Gemini | Tells the shopper in its own words. |

When the store refuses, for example for a size the product isn't sold in, the
result has `isError: true` and a code and message the agent can act on:

```json
{"error": "size_not_sold", "message": "Nothing was added. ...",
 "details": {"refused": [{"index": 0, "error": "size_not_sold", "message": "...", "sizes": ["2", "4", "6", "8", "10", "12"]}]}}
```

Other refusals in `details.refused` include `out_of_stock` and
`product_not_found`. If any item is refused, nothing in the call is added.

## The session, step by step

A shopper connected the store, `https://shop.example.com/mcp`, as a custom
app named **Example Shop** in Gemini Developer Mode, then sent
eleven prompts on Dec 28, 2026. Times are from the store's protocol trace, in
UTC (3:24 PM US Central). Every call shows as `agent=anonymous`.

**How Gemini uses MCP.** At the start of most prompts, Gemini lists the tools
again (`tools/list`), then calls the ones it needs. It sends `initialize` only
some of the time and often calls tools without a fresh handshake. The store
keeps no MCP session state, so that works. Gemini also probes `GET` and `HEAD`
on `/mcp`, looking for a server stream. The store answers `405`, which MCP
allows, and Gemini carries on.

| # | Shopper to Gemini | Gemini to the store | What the store did | Store time |
| --- | --- | --- | --- | --- |
| 1 | "@Example Shop Find me a black dress for an evening event under $150." | `search_products` "black evening dress under $150", then `get_product` for five results | Catalog search; details and sizes for five dresses | 2.7 s search, 15-20 ms each detail |
| 2 | "Show me the details and sizes for the Black Satin Lace-Up Dress." | `get_product` `generated:3185c59c1cab8b83` | Details: $69.99, sizes 2 to 12 | 15 ms |
| 3 | "Add the Black Satin Lace-Up Dress in size 4 to my cart." (approved) | `add_to_cart` size 4, an `idempotency_key`, **no `cart_token`** | Checked against the catalog, made a **new cart**, and returned its `cart_token` | 29 ms |
| 4 | "Change it to size 6." (approved) | `update_cart_item` size 6, **with the `cart_token`** | Moved the line to size 6; the line got a new ID | 41 ms |
| 5 | "Make it 2 and show me my cart total." (approved) | `get_cart`, `update_cart_item` quantity 2 on the **new** line ID, `get_cart` | Quantity 2; subtotal $139.98 | 7-13 ms each |
| 6 | "Add it in size 13 too." | `add_to_cart` size 13 | **Refused**: `size_not_sold`, with the sizes the dress is sold in. Nothing added. | 29 ms |
| 7 | "What would go well with this dress? Only suggest things this store sells." | None | No call reached the store | |
| 8 | "Add the Polished Pearl Pumps in size 8 to my cart." (approved) | `search_products` "Polished Pearl Pumps", `get_cart`, `add_to_cart` size 8, `get_cart` | Found the pumps; added size 8 to the same cart | 384 ms search, 28 ms add |
| 9 | "Remove the pumps." (approved) | `update_cart_item` quantity 0, `get_cart` | Removed the line | 15 ms |
| 10 | "Give me the checkout link for my cart, and tell me when it expires." | None | No call reached the store | |
| 11 | In a **new chat**: "@Example Shop What's in my cart?" | `initialize`, then `get_cart` **without a `cart_token`** | An empty cart | 2 ms |

Gemini's answer to step 11 was "Your Example Shop cart is currently empty."

Things to notice:

- **Gemini kept the cart token within the chat.** After the first add
  returned a `cart_token`, Gemini sent it with every later cart call (steps 4
  to 9). In a new chat it had no token, so it got an empty cart. This is the
  main difference from Muse, whose cart follows the shopper.
- **Gemini followed the line ID through a size change.** A size change
  replaces the cart line. Gemini read the cart and used the new line ID for
  the quantity change.
- **The store, not Gemini, enforced the rules.** The size 13 request reached
  the store and was refused by the cart service, with the real sizes in the
  answer.
- **Gemini answers some questions without the store.** For the styling
  question and the checkout link, no tool call reached the store. A store
  can't make an agent call a tool; it can only describe the tools well.
- **Gemini searches in its own words.** It reworded "Find me a black dress
  for an evening event under $150" into the query "black evening dress under
  $150", then read the details of each result before answering.

The trace for steps 3 to 6:

```text
21:25:13 poppy.trace door=mcp action=tools/call agent=anonymous tool=add_to_cart args="{\"idempotency_key\":\"***\",\"items\":[{\"product_id\":\"generated:3185c59c1cab8b83\",\"quantity\":1,\"size\":\"4\"}]}" status=200 outcome=ok ms=29
21:25:30 poppy.trace door=mcp action=tools/call agent=anonymous tool=update_cart_item args="{\"cart_line_id\":\"31b1c333b50b400ab2cc2496bcbae69a\",\"cart_token\":\"***\",\"idempotency_key\":\"***\",\"quantity\":1,\"size\":\"6\"}" status=200 outcome=ok ms=41
21:26:05 poppy.trace door=mcp action=tools/call agent=anonymous tool=update_cart_item args="{\"cart_line_id\":\"a513368a591c4b8fa75e0e08b3eb900e\",\"cart_token\":\"***\",\"idempotency_key\":\"***\",\"quantity\":2}" status=200 outcome=ok ms=13
21:26:20 poppy.trace door=mcp action=tools/call agent=anonymous tool=add_to_cart args="{\"cart_token\":\"***\",\"idempotency_key\":\"***\",\"items\":[{\"product_id\":\"generated:3185c59c1cab8b83\",\"quantity\":1,\"size\":\"13\"}]}" status=200 outcome=size_not_sold ms=29
```

## A minimal exchange

This is the anonymous flow run against the public store with a plain MCP client, without Gemini, including a checkout link.
The protocol trace shows each call as `agent=anonymous`:

```text
poppy.trace door=mcp action=initialize agent=anonymous status=200 outcome=ok ms=2
poppy.trace door=mcp action=tools/list agent=anonymous status=200 outcome=ok ms=12
poppy.trace door=mcp action=tools/call agent=anonymous tool=search_products args="{\"query\":\"black dress\",\"limit\":1}" status=200 outcome=ok ms=373
poppy.trace door=mcp action=tools/call agent=anonymous tool=get_product args="{\"product_id\":\"generated:3185c59c1cab8b83\"}" status=200 outcome=ok ms=17
poppy.trace door=mcp action=tools/call agent=anonymous tool=add_to_cart args="{\"idempotency_key\":\"***\",\"items\":[{\"product_id\":\"generated:3185c59c1cab8b83\",\"quantity\":1,\"size\":\"2\"}]}" status=200 outcome=ok ms=28
poppy.trace door=mcp action=tools/call agent=anonymous tool=create_checkout_link args="{\"cart_token\":\"***\"}" status=200 outcome=ok ms=2
poppy.trace door=mcp action=GET status=405 outcome=http_405 ms=1
```

To follow a Gemini session on your own store:

```bash
docker logs -f agent-gateway 2>&1 | grep "agent=anonymous"
```

The cart token and idempotency key appear as `***`. There's no `shopper=`
field, because an anonymous caller has no shopper ID.

## MCP compliance

| Requirement | Implementation | Notes |
| --- | --- | --- |
| Streamable HTTP: one JSON-RPC message per `POST`, JSON response | `mcp.py` `McpServer.handle` | No batches; `GET` answers `405`, as MCP allows. |
| Version negotiation in `initialize` | `mcp.py` | Answers the client's version if it is `2025-11-25` or `2025-06-18`, otherwise the newest. |
| Notifications get `202` with no body | `mcp.py` | |
| `tools/list` with JSON Schema arguments, titles and annotations | `mcp.py` `Tool.listing`, `tools.py` | `readOnlyHint`, `destructiveHint`, `openWorldHint`. |
| `tools/call` results as text and `structuredContent`; tool failures as `isError: true` | `mcp.py` `_result` | Unknown tools and bad params are JSON-RPC errors. |
| Reject cross-site browser requests (DNS rebinding) | `mcp.py` | An `Origin` other than the store's own gets `403`; server-to-server calls send none. |
| No auth required | `main.py` | No OAuth metadata is published; `/.well-known/oauth-protected-resource` is `404`. |

## Limits of this path

- **No retailer's agent.** Gemini can't talk to the retailer's agent, so
  styling and open questions are answered by Gemini from search results, not
  by the store.
- **No lasting cart.** The cart is tied to a token, not to the shopper, so it
  doesn't follow the shopper to a new chat.
- **Anyone can call the tools.** There's no allow-list for anonymous MCP.
  Rate limits by client address are the only control, and they see Google's
  addresses, not the shopper's.
- **One shopper at a time.** Each shopper adds the store to Gemini
  themselves. Appearing in Gemini's app list for everyone needs Google's
  Connected Apps review.
- **No checkout.** As on every path, the checkout link opens a read-only cart.
  Checkout inside Gemini uses Google's Universal Commerce Protocol (UCP) for
  merchants approved in Merchant Center, which this demo store isn't part of.
  [Gemini and UCP](UCP_GEMINI.md) sketches how this store could add it.
- **Stock and product pages.** As for Muse: availability isn't live, and
  products have images but no page URLs.
