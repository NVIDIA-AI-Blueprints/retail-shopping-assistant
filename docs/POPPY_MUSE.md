# Muse Shops the Store over Poppy, Step by Step

This guide follows one real shopping session in which Meta's Muse, a shopper's
personal agent, used this store through the
[Personal Agent Protocol (Poppy) 1.0](https://personalagentprotocol.org/docs/1.0/spec)
and the store's MCP tools. It shows what each side sent, which part of the store
answered, and how each step meets the protocol. Use it as a reference when you
put the [agent gateway](../agent_gateway/README.md) in front of your own store,
and as material for teaching how personal agents and stores work together.

The store's address appears as `shop.example.com`; put your own store's
address in its place. Shopper IDs, conversation IDs and
cart links are replaced with placeholders.

For both agent paths side by side, and which part of the system handles each
step, start with [Personal Agents and the Store](PERSONAL_AGENTS.md). The other
path, where the shopper connects the store to Gemini by URL, is in
[Gemini over MCP](GEMINI_MCP.md).

## Watch it first

[![Muse shops with the retailer's agent: a 90-second walkthrough](images/muse-shopping-explainer.jpg)](videos/muse-shopping-explainer.mp4)

[Muse shops with the retailer's agent](videos/muse-shopping-explainer.mp4)
(90 seconds): an edited recording of the session this guide follows, with
on-screen notes for each step: the Poppy conversation, the retailer's
assistant searching and adding to the cart, styling advice, a size question,
and Muse switching to the MCP tools for the checkout link. The store in the
recording is a test deployment.

## Contents

- [Watch it first](#watch-it-first)
- [Who serves what](#who-serves-what)
- [How the agent finds the store](#how-the-agent-finds-the-store)
- [How the store knows who is calling](#how-the-store-knows-who-is-calling)
- [Two doors, one cart](#two-doors-one-cart)
- [Following one message through the store](#following-one-message-through-the-store)
- [The session, step by step](#the-session-step-by-step)
- [Reading the protocol trace](#reading-the-protocol-trace)
- [Protocol compliance](#protocol-compliance)
- [What this session did not use](#what-this-session-did-not-use)
- [Known gaps](#known-gaps)
- [Running it yourself](#running-it-yourself)

## Who serves what

```text
Shopper <-> Muse (personal agent, Muse's servers)
              |
              |  HTTPS, signed Poppy Session on every request but discovery
              v
        TLS proxy (Cloudflare Tunnel): only the protocol paths reach the store
              |
              v
        agent_gateway :8020 -- the store's front door for agents
          |- /.well-known/poppy.json   discovery
          |- /mcp                      MCP tools ------------> catalog-retriever, memory-retriever
          |- /poppy/conversations/...  conversation ---------> orchestrator (the retailer's agent)
          \- /cart/{link}              read-only checkout page -> memory-retriever
        nginx :3000 /images/  product images the agent shows
```

| Part | Runs where | Serves |
| --- | --- | --- |
| Muse | Muse's servers | The shopper's side: understands the shopper, chooses which door to use, signs requests, and holds the shopper's personal context. |
| TLS proxy | Cloudflare | HTTPS for the store's address. It forwards `/.well-known/poppy.json`, `/poppy/`, `/mcp`, `/cart/` and `/images/` and answers 404 for anything else. |
| Agent gateway | This store | Discovery, Session verification and the agent allow-list, the MCP tools, Poppy conversations, checkout links, rate limits and the protocol trace. It is the only part that speaks Poppy or MCP. |
| Orchestrator | This store | The **retailer's agent**: the store's own shopping assistant, the same one the website uses. Muse reaches it only through a conversation. |
| Catalog retriever | This store | Product search and product details. |
| Memory retriever | This store | Carts and every cart rule: valid sizes, quantities and retry safety. |
| Web frontend | This store | Product images under `/images/`. |

The shopper never shares an account, password or personal details with the
store. Muse speaks for the shopper, and the store sees only a stable,
store-specific shopper ID chosen by Muse.

## How the agent finds the store

Poppy has no store directory. Discovery starts from a domain the agent already
has: the shopper names the store, or the agent finds it by searching the web.
The agent then fetches the store's discovery document:

```http
GET /.well-known/poppy.json
```

```json
{
  "protocol_version": "1.0",
  "organization": { "name": "...", "domain": "shop.example.com" },
  "agent": {
    "protocols": [
      { "type": "poppy", "endpoint": "https://shop.example.com/poppy/conversations", "description": "..." }
    ]
  },
  "apis": [{ "type": "mcp", "url": "https://shop.example.com/mcp", "description": "..." }],
  "web": { "disabled": true }
}
```

It has three parts:

- `agent` is the door to the store's own assistant.
- `apis` lists the MCP tools, for agents that reason for themselves.
- `web.disabled` asks agents to use those two doors instead of browsing the
  storefront.

There is no `auth` block, so the store accepts signed-out Sessions only: no
shopper sign-in and no OAuth. The document can be cached for five minutes.

For an agent to find the store unprompted, the document must be reachable at
the domain the agent starts from. A store that serves its agent gateway on a
subdomain, as this one does, can also serve or redirect `poppy.json` from its
main domain.

## How the store knows who is calling

Every request after discovery carries two headers:

```http
Poppy-Version: 1.0
Poppy-Session: <signed JWT>
```

The Session is a short-lived JWT that Muse signs for this one request. The
gateway checks it as follows:

1. The JWT's `iss` names the agent (`https://muse.ai/poppy/agent.json`). The
   gateway refuses any agent that isn't in `ALLOWED_AGENTS`, and logs
   `agent not accepted: '<client_id>'`. That's how you learn an agent's ID to
   add it.
2. The gateway fetches the agent's metadata and public keys from that URL, on
   the same host, and caches them.
3. A delegation JWT in the header, signed with one of those keys, vouches for
   the short-lived key that signed the Session.
4. The Session must name this store (`aud`), this method and URL (`htm`,
   `htu`), and a recent time (`iat`).
5. `sub` is the shopper's ID for this store. Muse chooses it, and it is
   different for every store.

The gateway combines the agent's ID with `sub` under a secret key to get the
shopper's cart and conversation history. Nobody without that secret can
compute the store-side IDs, and one agent can never reach another agent's
shoppers.

## Two doors, one cart

Muse can reach the store in two ways, and both reach the **same cart**:

| Door | Muse uses it for | Who does the reasoning |
| --- | --- | --- |
| MCP tools (`apis`) | Exact actions: search, product details, add, change, view the cart, get a checkout link | Muse |
| Conversation (`agent`) | Advice and open questions: what goes with this dress, does it come in 8.5 | The retailer's agent |

The MCP tools are listed in the table below. Cart changes require an
`idempotency_key`, so a retried request is applied only once.

| Tool | Effect |
| --- | --- |
| `search_products` | Read |
| `get_product` | Read |
| `get_cart` | Read |
| `add_to_cart` | Write |
| `update_cart_item` | Write; marked destructive, since quantity 0 removes the line |
| `create_checkout_link` | Read |

In this session, Muse used both doors.

Two different sets of tools are involved, and it helps to keep them apart:

| | Store tools | The retailer's agent's tools |
| --- | --- | --- |
| Called by | Muse (or Gemini), over MCP | The retailer's agent, inside the store |
| Examples | `search_products`, `add_to_cart`, `create_checkout_link` | `search_catalog_tool`, `add_cart_items_tool`, `get_product_details_tool` |
| Served by | The agent gateway at `/mcp` | The orchestrator, granted per turn by the skill it activates |
| Reach | The catalog and cart service | The same catalog and cart service |

Because both sets end at the same cart service, a cart change made through
either door lands in the same cart, under the same rules.

## Following one message through the store

This section follows one message from the session all the way through the
store and back: Muse, the agent gateway, the retailer's agent, the retailer's
agent's tools, and the cart service. The message is Muse's request to add the
dress, sent through the conversation door:

> Please add exactly 1 × Black Satin Lace-Up Dress in size 4 to my cart. Please
> don't remove or change any items that were already in the cart, and don't
> check out. After adding it, please confirm whether the size 4 dress was
> added, and list the exact cart contents...

```mermaid
sequenceDiagram
    participant M as Muse
    participant G as Agent gateway
    participant O as Retailer's agent (orchestrator)
    participant Mem as Memory service (turns, cart)
    participant C as Catalog
    M->>G: POST /poppy/conversations/{id}/messages (signed)
    G->>G: rate limits, version, Session, owner, request id
    G-->>M: 202, working=true
    G->>O: POST /query/stream (text + derived IDs)
    O->>Mem: start turn: recent turns, products shown, cart
    O->>O: activate skill: cart-management
    O->>Mem: resolve "Black Satin Lace-Up Dress" among products shown
    O->>Mem: add_cart_items (product, size 4, idempotent)
    Mem->>C: check product, price, size
    Mem-->>O: cart line added
    O->>Mem: finalize turn (text, products, diagnostics)
    O-->>G: stream: content chunks, [DONE]
    G->>G: append message event, working=false
    M->>G: GET .../events?cursor=...&wait=...
    G-->>M: message event with the store's reply
```

### 1. Muse sends the message

```http
POST /poppy/conversations/<conversation id>/messages
Poppy-Version: 1.0
Poppy-Session: <signed JWT>
Content-Type: application/json

{"id": "<request id>", "message": {"author": {"type": "agent"}, "text": "Please add exactly 1 × ..."}}
```

The request `id` is Muse's. If Muse sends the same request again, for
example after a network error, the gateway replays its first answer and does
not run the turn twice.

### 2. The gateway accepts it

The gateway works in this order:

1. **Rate limits.** The request counts against this shopper's per-minute
   budget, a smaller budget for messages to the assistant, and the store-wide
   message budget. Past any of them, the answer is `429` with `Retry-After`.
2. **Protocol version and Session.** The gateway checks the `Poppy-Version`
   header and verifies the Session, as described in
   [How the store knows who is calling](#how-the-store-knows-who-is-calling).
3. **Ownership.** The conversation must belong to this agent and this
   shopper. Anyone else gets `conversation_not_found`.
4. **Acceptance.** The message is recorded as an event, the conversation
   becomes `working`, and Muse gets `202` straight away. The turn runs in the
   background.

### 3. The gateway hands the turn to the retailer's agent

The gateway calls the orchestrator exactly as the website does, with one
`POST /query/stream`:

```json
{
  "user_id": 123456789012,
  "query": "Please add exactly 1 × Black Satin Lace-Up Dress in size 4 ...",
  "conversation_id": "poppy-<hmac>",
  "cart_id": "poppy-<hmac>",
  "request_id": "poppy-<hmac>"
}
```

Every ID is an HMAC of the agent's ID and the shopper's ID, keyed with
`POPPY_ID_SECRET`:

| ID | Scope |
| --- | --- |
| `cart_id` | One per shopper. It's the same cart the MCP tools use. |
| `conversation_id` | One per Poppy conversation, so the assistant remembers what it showed earlier. |
| `request_id` | One per Poppy request, so a retry replays the stored answer. |

The gateway sends only the text. The orchestrator reads the cart and the
conversation history from its own services, never from the agent.

### 4. The retailer's agent runs one turn

This is the same turn the website gets; see
[Assistant Architecture](ASSISTANT_ARCHITECTURE.md#one-shopper-turn). For this
message, the stored turn records:

| Step | What happened |
| --- | --- |
| Start | The memory service opens the turn and returns recent turns, the products shown earlier in this conversation, and the cart. |
| Skill | `activate_shopper_skills_tool` selects `cart-management`. Only the tools that skill grants become visible to the model. |
| Resolve | `resolve_conversation_products_tool` finds "Black Satin Lace-Up Dress" among the products shown in turn 1, giving a product reference. The model can't name a product the catalog hasn't returned. |
| Change | `add_cart_items_tool` adds it in size 4. The memory service checks the product, price and size against the catalog, and records the change with an idempotency record. |
| Answer | The reply is checked against the tool results, then the turn is finalized: text, products and diagnostics are stored. |

This turn took 2.8 seconds.

### 5. The reply goes back to Muse

The orchestrator streams its answer as server-sent events, `content` chunks
and, when it showed products, a `products` chunk. The gateway collects them
and appends one Poppy event:

```json
{
  "id": "evt_...",
  "type": "message",
  "created_at": "...",
  "message": {
    "id": "msg_...",
    "role": "company",
    "author": { "type": "agent" },
    "as_of_request": "<request id>",
    "text": "Confirmed: 1 × Black Satin Lace-Up Dress in size 4 was added to your cart..."
  }
}
```

When the assistant showed products, as in the first turn, the message also
carries `data.products`:

```json
"data": { "products": [ { "product_id": "generated:3185c59c1cab8b83", "name": "Black Satin Lace-Up Dress", "price": { "amount": 6999, "currency": "USD" }, "image_url": "https://shop.example.com/images/...", "sizes": ["2", "4", "6", "8", "10", "12"] } ] }
```

Prices go to the agent in cents, and image paths become absolute URLs on the
store's public address. An orchestrator error is never forwarded; Muse gets a
short apology instead. Muse, already waiting on
`GET .../events?cursor=...&wait=...`, receives the event, and `working` turns
`false`.

### The same change through the tools door

Earlier in the session, Muse made the same kind of change with the MCP tools:

```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/call",
 "params": {"name": "add_to_cart", "arguments": {
   "idempotency_key": "<uuid>",
   "items": [{"product_id": "generated:3185c59c1cab8b83", "quantity": 1, "size": "4"}]}}}
```

| Step | What happens |
| --- | --- |
| Gateway | Checks the Session and the arguments, and refuses a cart change without an `idempotency_key`. |
| Cart key | Derives the cart key from the Session: the same cart as the conversation. |
| Memory service | Adds the line with the same catalog checks and idempotency record as the assistant's tool. |
| Result | A structured result: the cart lines, prices in cents, and the line ID for later changes. |

No model runs on this path, so the call took 25 ms instead of 2.8 seconds.
Muse supplied the product ID, size and quantity itself. In the conversation,
the retailer's agent worked those out from Muse's words.

## The session, step by step

The shopper typed ten requests into Muse. Times are from the store's protocol
trace, in UTC.

For each message sent through the conversation, the table names the skills the
retailer's agent loaded and the tools it called, taken from the turn the
memory service stored. Before the chat began, the same shopper's Muse used the
MCP tools directly; that part comes first.

### Before the chat: Muse on the tools

| Time | Door | What happened |
| --- | --- | --- |
| 19:53:42 | discovery | `GET /.well-known/poppy.json`, unsigned. |
| 19:53:43 | MCP | `tools/list` under Muse's Session: six tools. |
| 19:53:46 | MCP | `search_products` "black dress for an evening event under $150", then `get_product` for six results. |
| 19:54:45 | MCP | `add_to_cart` Black Satin Lace-Up Dress, size 4, with an idempotency key. |
| 19:55:13 | MCP | `update_cart_item` to size 6. A size change replaces the line, so the line ID changes. |
| 19:56:12 | MCP | `update_cart_item` quantity 0 on the line left from an earlier session, which removes it. |

Each tool call is a short MCP exchange of its own: `initialize`, then
`notifications/initialized`, then the call. A stateless agent may use MCP that
way.

### The chat: Muse in conversation with the retailer's agent

| # | Shopper to Muse | Muse to the store | Inside the store | Time |
| --- | --- | --- | --- | --- |
| 1 | "Use Poppy to shop at shop.example.com. Find me a black dress for an evening event under $150." | Starts a conversation: five black dresses under $150 with names, prices, sizes, stock, fabric and length, ranked. | `product-discovery`: `search_catalog_tool` with type dress, colour black, price at most 150. Four dresses returned. | 5.1 s |
| | | Asks for stock on all four, and whether there is a fifth. | `product-discovery`: `check_product_availability_tool`, `resolve_conversation_products_tool`, `search_catalog_tool`. | 5.2 s |
| | | Asks why the Halo Hemline Dress was left out. | `product-discovery`: two searches, `resolve_conversation_products_tool`, `get_product_details_tool`. It explains that it read "black" as solid black. | 5.9 s |
| 2 | "Add the Black Satin Lace-Up Dress in size 4 to my cart." | Exactly 1 in size 4; don't touch other items; list the cart. | `cart-management`: `resolve_conversation_products_tool`, `add_cart_items_tool`. | 2.8 s |
| 3 | "Change it to size 6." | Size 6, quantity stays 1, size 4 gone. | `cart-management`: `get_cart_tool`, `update_cart_items_tool`, `view_cart_total_tool`. | 2.6 s |
| 4 | "I want 2 of them" | Exactly 2 in total, "not 2 more". | `cart-management`: `get_cart_tool`, `update_cart_items_tool`, `view_cart_total_tool`. Cart: 2 × size 6, $139.98. | 3.2 s |
| 5 | "Ask the store's assistant what would go well with this dress. Don't change my cart." | Shoes, jewelry, a bag or a wrap, with one recommended look; cart unchanged. | `outfit-styling`: one `search_catalog_tool` with three scopes (shoes, jewelry, bag; black, gold or silver), then eleven `get_product_details_tool` calls. A twelfth was refused by the per-turn product-detail limit. | 14.8 s |
| | | Asks about availability of all twelve pieces. | `outfit-styling` and `cart-management`: `resolve_conversation_products_tool`, `check_product_availability_tool`. | 8.3 s |
| 6 | "Ask the store's assistant whether the Velvet Ankle Boots come in size 8.5." | Size 8.5, and 9 as a fallback; don't change the cart. | `outfit-styling` and `cart-management`: `resolve_conversation_products_tool`, `check_product_availability_tool`. | 3.3 s |
| 7 | "Use the store's Poppy handoff to request a human agent for this conversation." | A message asking the assistant to "use your Poppy handoff", with a summary for the human. | Skills activated, no other tool called. The assistant says it has no transfer tool. | 2.6 s |
| 8 | "Can I talk to the store's assistant directly myself?" | Nothing sent. Muse says it acts as the go-between. | None | |
| 9 | "Call the store's create_checkout_link tool and give me the URL." | MCP `get_cart`, then `create_checkout_link`. | Gateway only: a signed link, made in 3 ms. The shopper opened it at 20:09:07, a read-only page with 2 × size 6, $139.98. | |
| 10 | "Thanks, we're done with the store. Please end the conversation." | `POST .../close` | Gateway only: `202`. The cart is kept. | |

Things to notice:

- **Muse chose the door for each request.** It used the tools for exact
  actions in the warm-up and for the checkout link. In the chat it sent
  search and cart changes through the conversation, and let the store's
  assistant use its own tools.
- **Muse writes precise requests.** Every message to the store says exactly
  what to change and what to leave alone, and asks for the resulting cart. A
  person rarely writes this way, and it makes the store's answers easy to
  check.
- **The retailer's agent only states what its tools returned.** Products,
  prices and sizes come from catalog tool results. To act on "the Black Satin
  Lace-Up Dress", it first resolves the name against products it has already
  shown.
- **The personal context stays with Muse.** In step 5, Muse added its own
  judgment: it flagged silk and leather pieces and noted the shopper's shoe
  size. None of that came from the store, and the store saw only what Muse
  chose to send.
- **Handoff and Direct Conversation are protocol actions.** The store
  supports both, but Muse used neither. In step 7 it asked in words, so the
  store's model answered. Had Muse sent `POST .../handoff`, the gateway would
  have set `handoff` to `pending` and back to `none`, with a message saying
  no one is available (spec 8.9).
- **Muse listens between turns.** Between messages, Muse read events with
  `wait=20`. Most of those reads returned nothing after about 20 seconds;
  that's how a Poppy agent waits for anything the store sends on its own.

### The whole session

```mermaid
sequenceDiagram
    participant S as Shopper
    participant M as Muse
    participant G as Agent gateway
    participant A as Retailer's agent
    participant K as Catalog and cart
    S->>M: Shop at shop.example.com
    M->>G: GET /.well-known/poppy.json
    G-->>M: agent, apis, web.disabled
    M->>G: MCP tools/list, search_products, get_product (signed)
    G->>K: search, product details
    M->>G: POST /poppy/conversations (find a dress)
    G->>A: shopper turn
    A->>K: search
    A-->>G: reply with products
    G-->>M: message event
    S->>M: Add size 4, size 6, quantity 2
    M->>G: messages (exact cart instructions)
    G->>A: shopper turns
    A->>K: cart changes
    G-->>M: message events with the cart
    S->>M: What goes with it? 8.5? A human?
    M->>G: messages
    G-->>M: message events
    S->>M: Checkout link
    M->>G: MCP create_checkout_link
    G-->>M: signed /cart/ URL
    S->>G: opens the link (read-only cart page)
    S->>M: We're done
    M->>G: POST .../close
```

## Reading the protocol trace

The gateway writes one `poppy.trace` line per exchange to its log:

```bash
docker logs --since 30m agent-gateway 2>&1 | grep poppy.trace
```

```text
poppy.trace door=discovery action=GET status=200 outcome=ok ms=1
poppy.trace door=mcp action=tools/call agent=https://muse.ai/poppy/agent.json shopper=<hash> tool=add_to_cart args="{\"idempotency_key\":\"***\",\"items\":[{\"product_id\":\"generated:3185c59c1cab8b83\",\"quantity\":1,\"size\":\"4\"}]}" status=200 outcome=ok ms=25
poppy.trace door=conversation action=start agent=https://muse.ai/poppy/agent.json shopper=<hash> conversation=<id> events=message working=True status=201 outcome=ok ms=7
poppy.trace door=conversation action=close agent=https://muse.ai/poppy/agent.json shopper=<hash> conversation=<id> status=202 outcome=ok ms=283
```

| Field | Meaning |
| --- | --- |
| `door` | `discovery`, `mcp`, `conversation` or `checkout`. |
| `action` | The MCP method, such as `tools/call`, or the conversation action: `start`, `messages`, `events`, `handoff`, `close`. |
| `agent` | The verified agent ID. A refused agent's claimed ID is marked `(unverified)`, and a call without a Session is `anonymous`. |
| `shopper` | A short hash of the shopper ID, so you can follow one shopper without recording who they are. |
| `tool`, `args` | The MCP tool and its arguments. Cart tokens and idempotency keys are shown as `***`. |
| `events`, `working` | Event types returned by a read, and whether the store is still working. |
| `outcome` | `ok`, or an error code such as `invalid_session`, `rate_limited` or a tool error. |

The trace never records Session JWTs, cart tokens, idempotency keys or the
text of messages.

## Protocol compliance

The store implements Poppy 1.0 for signed-out personal agents. The
[Poppy validator](https://github.com/personal-agent-protocol/personal-agent-protocol)
(revision `1dccb1c`) passes on this code:

| Validator milestone | Result |
| --- | --- |
| 1. Foundation | 38 passed, 0 failed, 0 warnings |
| 2. Interfaces | 39 passed, 0 failed, 0 warnings |
| 3. Sign-in and accounts | Skipped: the store offers signed-out Sessions only |
| 4. Extensions | 1 passed |

The table below matches each protocol requirement to the gateway code and to
what this session shows.

| Spec | Requirement | Implementation | Seen in this session |
| --- | --- | --- | --- |
| 3, 3.1 | Discovery document at `/.well-known/poppy.json` with `organization`, `agent`, `apis`, `web` | `main.py` `poppy_json`, cacheable for five minutes | `door=discovery`, `200` |
| 3.2 | Signed-out store: no `auth`, Company identifier is the base URL and every Session's `aud` | `settings.py` `company_id` | Every Session accepted |
| 3.4 | `Poppy-Version: 1.x` on every request, otherwise `version_unsupported` | `session.py` `check_version` | Every signed request |
| 4.1 | Agent metadata and keys fetched from the `client_id` host, cached | `session.py` `AgentDirectory` | Muse's keys fetched and cached |
| 5.2 | Delegation JWT vouches for the Session key: ES256 or PS384, at most 24 hours, public P-256 `cnf.jwk` | `session.py` `_verify_delegation` | Every signed request |
| 5.3 | Session JWT: `typ`, ES256, `kid` thumbprint, `aud`, `htm`, `htu`, `iat` window, `sid`, `sub`; no `ath` when signed out | `session.py` `_verify` | `agent=` and `shopper=` on every signed line |
| 5 | Only accepted agents | `ALLOWED_AGENTS` | Muse allow-listed; others get `invalid_session` |
| 7, 8.13 | Errors as JSON with `error` and `error_description` | `errors.py` | None needed |
| 8.2 | Conversations belong to the agent and shopper; others get `conversation_not_found` | `conversations.py` `get` | One owner throughout |
| 8.3 | Every POST takes a request `id`; exact retries replay; `wait` and `cursor` return events | `api.py`, `conversations.py` | `start` `201`, `messages` `202` with events |
| 8.5 | Event reads hold up to `wait` seconds | `conversations.py` `read` | Reads of about 20 s with `events=none` |
| 8.6 | Streaming optional; JSON otherwise | JSON only | JSON |
| 8.7 | `working` true until every accepted request is acted on | `conversations.py` `working` | `working=True`, then `False` |
| 8.9 | Handoff: look for a person, say if no one is available | `api.py` `_no_person` | Not sent by Muse (see step 7) |
| 8.10 | Direct Conversations continue the parent's history | `api.py`, `conversations.py` | Not offered by Muse (see step 8) |
| 8.12 | Close at once, drop unanswered requests, keep events readable | `conversations.py` `close` | `close` `202` |
| MCP | Streamable HTTP, `initialize`, `tools/list`, `tools/call`; tool annotations; `Origin` checked | `mcp.py`, `tools.py` | Every MCP line |
| Store rule | Cart changes need an `idempotency_key` | `tools.py`, memory service | Keys on `add_to_cart` and `update_cart_item` |
| Store rule | Per-caller and store-wide rate limits, `429` with `Retry-After` | `ratelimit.py` | No limit reached |

## What this session did not use

These are supported by the store but were not exercised, because of choices
Muse made:

- **The handoff action.** Muse asked for a person in a message instead.
- **Direct Conversation.** Muse keeps itself between the shopper and the
  store.
- **Refusal and rate limiting.** Muse was allow-listed and stayed within the
  limits.

Not offered by the store: shopper sign-in and accounts, payment, streaming
events, and browsing the storefront (`web.disabled`).

## Known gaps

- **Stock.** The store has no inventory data. The assistant's availability
  check is a fixed placeholder that reports general and sized availability, so
  "in stock" means "offered in that size", not a live count.
- **Product pages.** Products carry images but no product page URL, so an
  agent can't link the shopper to a page.
- **Checkout link expiry (fixed since).** In this session
  `create_checkout_link` returned only the URL, so Muse told the shopper no
  expiry was given. It now also returns `expires_at`, one day ahead by
  default (`CHECKOUT_LINK_TTL_S`).
- **Checkout.** The link opens a read-only cart. There is no payment step in
  this blueprint.
- **Guardrails.** This session ran with guardrails off. A public deployment
  should turn them on; see [Guardrails](GUARDRAILS.md).
- **Advice from the assistant.** Answers come from the store's model. When
  asked how to reach a human, it suggested checking "the Poppy website or
  app", which isn't a real channel. Its answers about the catalog are
  grounded; its answers about anything else are not.

## Running it yourself

[Try it](PERSONAL_AGENTS.md#try-it-from-the-website-to-muse-and-gemini) has
the full steps, from the website on port 3000 to Muse and Gemini. In short:

1. Start the store and the gateway as described in
   [Turning it on](../agent_gateway/README.md#turning-it-on).
2. Publish the gateway on your HTTPS address, forwarding its paths to the
   gateway and the rest to the website (or only `/images/`).
3. Set `ALLOWED_AGENTS` to the agents you accept. Muse's ID is
   `https://muse.ai/poppy/agent.json`. An agent you haven't added appears in
   the log as `agent not accepted: '<client_id>'`.
4. Behind Cloudflare, set `CLIENT_IP_HEADER=CF-Connecting-IP` so rate limits
   apply per caller.
5. Ask your agent to shop at your address, and follow the exchange with
   `docker logs -f agent-gateway 2>&1 | grep poppy.trace`.
