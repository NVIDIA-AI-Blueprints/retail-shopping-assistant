# Personal Agents and the Store: Who Handles What

A personal agent is an AI assistant that shops for one person, such as Meta's
Muse or Google's Gemini. This guide explains how a personal agent shops this
store, which part of the system is responsible for each step, and how the two
agents tested so far reach the store by different routes.

It is the starting point. To try it on your own store, go to
[Try it](#try-it-from-the-website-to-muse-and-gemini). Two walkthroughs follow
one real session each:

- [Muse over Poppy](POPPY_MUSE.md): Muse finds the store by itself, proves who
  it is, and can talk to the retailer's agent, the store's own shopping
  assistant.
- [Gemini over MCP](GEMINI_MCP.md): the shopper connects the store to Gemini
  by URL, and Gemini uses the store's tools anonymously.

Each walkthrough opens with a short video of its session:
[Muse](videos/muse-shopping-explainer.mp4) (90 seconds) and
[Gemini](videos/gemini-shopping-explainer.mp4) (83 seconds).

## Contents

- [The two paths at a glance](#the-two-paths-at-a-glance)
- [The roles](#the-roles)
- [How the conversation goes](#how-the-conversation-goes)
- [Who handles what](#who-handles-what)
- [What each part of the store does](#what-each-part-of-the-store-does)
- [The two paths compared](#the-two-paths-compared)
- [Where Poppy, MCP and UCP fit](#where-poppy-mcp-and-ucp-fit)
- [Security and privacy on each path](#security-and-privacy-on-each-path)
- [Try it: from the website to Muse and Gemini](#try-it-from-the-website-to-muse-and-gemini)
- [What a store operator sets up](#what-a-store-operator-sets-up)

## The two paths at a glance

![Architecture with personal agents](images/personal-agents-architecture.svg)

[Open the diagram at full size](images/personal-agents-architecture.svg).

```text
                                                       THE STORE
                                       +------------------------------------------------+
Shopper -> Muse --Poppy + MCP---+      |  agent_gateway                                  |
           (Meta)  signed       |      |   /.well-known/poppy.json  discovery            |
                                +--TLS-+   /poppy/conversations     conversation ---> orchestrator (retailer's agent)
Shopper -> Gemini --MCP---------+ proxy|   /mcp                     tools ---------> catalog-retriever, memory-retriever
           (Google) anonymous          |   /cart/{link}             checkout page --> memory-retriever
                                       +------------------------------------------------+
Shopper -> browser ------------------------------------------> website (nginx :3000) -> orchestrator
```

Both agents enter through the same front door, the
[agent gateway](../agent_gateway/README.md), and both reach the same catalog
and the same cart rules as the website. They differ in three ways:

- **How they find the store.** Muse reads `poppy.json` from the domain the
  shopper names. With Gemini, the shopper pastes the store's MCP address into
  Gemini's settings.
- **Whether the store knows who is calling.** Muse signs every request with a
  Poppy Session. Gemini calls anonymously.
- **What they can use.** Both can use the store's MCP tools. Only Muse can
  also hold a conversation with the retailer's agent.

## The roles

These names are used the same way in all three guides.

| Role | What it is | In the demo |
| --- | --- | --- |
| Shopper | The person shopping | Types into Muse or Gemini |
| Personal agent | An AI assistant working for the shopper, run by its own company | Muse (Meta), Gemini (Google) |
| Retailer's agent | The store's own AI shopping assistant | The orchestrator, the same assistant the website uses |
| Store tools | Actions an agent can call directly, with no AI on the store's side | The MCP server at `/mcp`: search, product details, cart, checkout link |
| Retailer's agent's tools | The tools the retailer's agent calls inside the store; personal agents never see them | `search_catalog_tool`, `add_cart_items_tool` and others, granted per turn by a skill |
| Front door for agents | The one service that speaks the agent protocols and decides who may call | The agent gateway |
| Cart service | Holds every cart and every cart rule | The memory service |
| Catalog | Product facts: names, prices, sizes, images | The catalog retriever |

In the examples, the store is at `https://shop.example.com`. Its discovery
file is `https://shop.example.com/.well-known/poppy.json`, and its store tools
are at `https://shop.example.com/mcp`.

## How the conversation goes

### Muse: three parties talk

The shopper talks only to Muse. Muse talks to the store in two ways: it calls
the store tools for exact actions, and it holds a conversation with the
retailer's agent for advice. Inside the store, the retailer's agent uses its
own tools on the same catalog and cart.

```mermaid
sequenceDiagram
    participant S as Shopper
    participant M as Muse (personal agent)
    participant G as Front door (agent gateway)
    participant R as Retailer's agent (orchestrator)
    participant K as Catalog and cart service
    S->>M: "Use Poppy to shop at shop.example.com. Find me a black dress under $150."
    M->>G: GET /.well-known/poppy.json
    G-->>M: retailer's agent at /poppy/conversations, store tools at /mcp
    M->>G: Poppy conversation: "five black evening dresses under $150, ranked" (signed)
    G->>R: one shopper turn
    R->>K: search the catalog
    R-->>G: four dresses, with prices and sizes
    G-->>M: message event
    M-->>S: shortlist, in Muse's words
    S->>M: "Add it in size 4, then size 6, make it 2"
    M->>G: conversation messages with exact cart instructions
    G->>R: shopper turns
    R->>K: add, resize, set quantity
    S->>M: "Give me the checkout link"
    M->>G: store tool create_checkout_link (signed)
    G-->>M: https://shop.example.com/cart/...
```

[Muse over Poppy](POPPY_MUSE.md#the-session-step-by-step) has the full session,
including which skills and tools the retailer's agent used for each message.

### Gemini: two parties talk

The shopper talks only to Gemini, and Gemini talks only to the store tools.
There's no retailer's agent in this conversation: Gemini does all the
reasoning, and the store answers with facts and keeps the cart.

```mermaid
sequenceDiagram
    participant S as Shopper
    participant Gm as Gemini (personal agent)
    participant G as Store tools (agent gateway /mcp)
    participant K as Catalog and cart service
    S->>Gm: "@Example Shop Find me a black dress for an evening event under $150."
    Gm->>G: tools/list, search_products, get_product x5 (anonymous)
    G->>K: search, details
    Gm-->>S: five dresses with prices and sizes
    S->>Gm: "Add the Black Satin Lace-Up Dress in size 4"
    Gm->>S: approve add_to_cart?
    S->>Gm: approve
    Gm->>G: add_to_cart (no cart_token)
    G->>K: check and add
    G-->>Gm: cart line + new cart_token
    S->>Gm: "Change it to size 6", "Make it 2"
    Gm->>G: update_cart_item (with cart_token)
    S->>Gm: "Add it in size 13 too"
    Gm->>G: add_to_cart size 13
    G-->>Gm: refused: size_not_sold, sizes 2-12
```

[Gemini over MCP](GEMINI_MCP.md#the-session-step-by-step) has the full session.

### The same shopping list on both paths

| Shopper asks | Muse path | Gemini path |
| --- | --- | --- |
| Find a black evening dress under $150 | Muse asks the retailer's agent, which searches the catalog and ranks four dresses | Gemini calls `search_products` and reads five products with `get_product` |
| Add it in size 4 | Muse tells the retailer's agent; its cart skill adds the dress | Gemini asks the shopper to approve, then calls `add_to_cart`; the store starts a cart and returns a `cart_token` |
| Change to size 6, make it 2 | The retailer's agent updates the cart | Gemini calls `update_cart_item` twice, with the token |
| Add it in size 13 | (not asked) | The cart service refuses: `size_not_sold` |
| What goes with this dress? | The retailer's agent's styling skill searches shoes, jewelry and bags | Gemini answered without calling the store |
| Checkout link | Muse calls `create_checkout_link` directly | No call reached the store |
| Come back later | Same shopper, same cart | New chat, new empty cart |

## Who handles what

Each row is one job in a shopping session. Each cell names the part that does
it on that path.

| Job | Muse path | Gemini path |
| --- | --- | --- |
| Connect the agent to the store | **Muse**, from the domain the shopper names: it fetches `/.well-known/poppy.json` | **The shopper**, once, by adding `https://<store>/mcp` as a custom app in Gemini |
| Decide whether this agent may use the store | **Agent gateway**: allow-list (`ALLOWED_AGENTS`) and signature check | Nobody: the MCP tools are open to any caller. The **agent gateway** applies rate limits. |
| Identify the shopper to the store | **Muse** sends a store-specific shopper ID in the signed Session. The **gateway** turns it into a cart key. | Nobody. The **gateway** issues a cart token on the first add, and **Gemini** must keep it. |
| Understand what the shopper wants | **Muse** | **Gemini** |
| Search and compare products | **Muse** with the `search_products` and `get_product` tools, or the **retailer's agent** in a conversation | **Gemini** with the `search_products` and `get_product` tools |
| Styling advice and open questions | The **retailer's agent** (orchestrator) in a conversation, plus **Muse**'s own judgment | **Gemini** alone. In the live session it answered the styling question without calling the store. |
| Ask the shopper before changing the cart | **Muse**, when it chooses to | **Gemini**: it requires confirmation for every write action |
| Check a cart change: product, price, size | **Memory service** (the cart service), against the catalog | **Memory service**, against the catalog |
| Make a retried change only once | **Memory service**, using the `idempotency_key` the agent sends | Same |
| Remember the cart between chats | **Agent gateway**: the same shopper ID always maps to the same cart | **Gemini**, only as long as it keeps the cart token. A new chat usually starts a new cart. |
| Product facts: names, prices, sizes, images | **Catalog retriever** | **Catalog retriever** |
| Product images the agent shows | **Website** (nginx) at `/images/`, reached through the TLS proxy | Same |
| Checkout link | **Agent gateway**: a signed, expiring link to a read-only cart page | Same |
| Payment and orders | Not offered: this blueprint takes no orders | Not offered |
| Ask for a person | **Agent gateway** answers Poppy's handoff action: no one is available | Not available over MCP |
| HTTPS and which paths are public | **TLS proxy** (here, a Cloudflare Tunnel) | Same |
| Record what happened | **Agent gateway** protocol trace, `agent=<Muse's ID>` | **Agent gateway** protocol trace, `agent=anonymous` |

## What each part of the store does

The same five parts serve both paths. None of them knows which agent product
is calling, except through the gateway's trace.

| Part | Responsible for | Not responsible for |
| --- | --- | --- |
| TLS proxy (Cloudflare Tunnel) | HTTPS for the store's address; forwards only `/.well-known/poppy.json`, `/poppy/`, `/mcp`, `/cart/` and `/images/` | Anything about agents or shoppers |
| Agent gateway (`agent_gateway/`) | Discovery, Poppy Session verification and the allow-list, MCP tools, Poppy conversations, cart keys and cart tokens, checkout links, rate limits, the protocol trace | Product facts, cart rules, the retailer's agent's reasoning |
| Orchestrator (the retailer's agent) | Conversation turns, the same as on the website: skills, tools, answers grounded in catalog results. Muse path only. | Identity, protocol details, cart rules |
| Catalog retriever | Search and product details | Carts |
| Memory service (the cart service) | Every cart rule: product exists, price from the catalog, valid size, quantity limits, idempotent changes, all-or-nothing batches. Also the assistant's conversation memory. | Who the caller is |

This split is deliberate. The gateway translates protocols and decides who may
call. The cart service decides what a cart may contain. As a result, the
website, the retailer's agent, Muse and Gemini all get the same answer to the
same cart change.

## The two paths compared

| | Muse (Poppy) | Gemini (MCP custom app) |
| --- | --- | --- |
| Protocol | [Poppy 1.0](https://personalagentprotocol.org/docs/1.0/spec), with MCP listed in `poppy.json` under `apis` | [MCP](https://modelcontextprotocol.io/) over Streamable HTTP |
| Who sets it up | The store operator allow-lists Muse | Each shopper adds the store in Gemini |
| Discovery | Automatic, from the store's domain | None: the shopper pastes the URL |
| Agent identity | Verified: signed Session, delegation, agent keys | None |
| Shopper identity | A stable, store-specific ID from Muse; the store never sees a name or email | None |
| Cart | One per shopper, kept across chats | One per cart token, held by the agent |
| Retailer's agent | Yes, through Poppy conversations | No |
| Handoff to a person, Direct Conversations | Supported by the store | Not part of MCP |
| Retry safety | `idempotency_key` on cart changes; the request `id` on conversation messages | `idempotency_key` on cart changes |
| Rate limits counted per | Shopper: the agent's ID plus the shopper ID | Client address: the caller's IP, from `CF-Connecting-IP` |
| Tested | [Live session, Dec 2026](POPPY_MUSE.md#the-session-step-by-step) | [Live session, Dec 2026](GEMINI_MCP.md#the-session-step-by-step) |

## Where Poppy, MCP and UCP fit

Three open standards meet at the store. Each answers a different question.

| Standard | Who's behind it | The question it answers | Used here |
| --- | --- | --- | --- |
| [Personal Agent Protocol (Poppy)](https://personalagentprotocol.org/docs/1.0/spec) | Sierra, with Meta and design partners including Shopify, Stripe and Walmart. Version 1.0 was released Nov 13, 2026. | An agent has arrived: how does it find what the store offers, prove who it is and who it acts for, and talk to the retailer's agent? | Yes, by Muse: `poppy.json`, signed Sessions, conversations with the retailer's agent |
| [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) | An open standard for AI tools | How does an AI call a service's actions, with typed arguments and safety hints? | Yes, by both: the store tools at `/mcp` |
| [Universal Commerce Protocol (UCP)](https://ucp.dev/) | An open commerce standard; Google uses it for checkout in Gemini and AI Mode, and every Shopify store supports it | How do an agent and a store do the shopping itself: catalog, cart, checkout sessions and payment? | Not implemented; see below |

Sierra describes the split this way: "UCP handles the shopping itself, like
finding products, filling a cart, and checking out. Poppy handles what happens
before that, when an agent shows up at a store, says who it is, and finds out
what it's allowed to do."

```text
          Poppy (Sierra)                                     UCP
   "who are you, what may you do,              "the shopping: cart, checkout,
    where do I go, can I talk                   payment, order"
    to your agent?"
                 \                                         /
                  \______ both can carry their calls _____/
                                over MCP
```

How the layers stack on each path:

| Layer | Muse path | Gemini path |
| --- | --- | --- |
| Discovery | Poppy: `/.well-known/poppy.json` | None; the shopper adds the URL. (UCP uses a `/.well-known/ucp` profile for merchants that support it.) |
| Identity and permission | Poppy: signed Session, allow-list; OAuth sign-in is optional in Poppy and not offered here | None; anonymous |
| Talking to the retailer's agent | Poppy conversations | Not available |
| Store actions | MCP store tools, listed in `poppy.json` under `apis` | MCP store tools, added as a custom app |
| Checkout | The store's checkout link | The store's checkout link |
| Payment and order | Not offered | Not offered. With UCP, Gemini can pay with Google Pay at merchants Google has onboarded. |

### What this store implements, and what it leaves out

- **Poppy core, signed-out.** Discovery, signed Sessions, the allow-list,
  conversations, handoff, close and Direct Conversations. The Poppy validator
  passes; see the [compliance table](POPPY_MUSE.md#protocol-compliance).
- **MCP store tools** with the store's own tool names: `search_products`,
  `get_product`, `get_cart`, `add_to_cart`, `update_cart_item` and
  `create_checkout_link`.
- **Not UCP.** The tools follow the store's own contract, not UCP's
  capabilities such as `dev.ucp.shopping.checkout`, and the store publishes
  no `/.well-known/ucp` profile.
  - The checkout link plays the role of UCP's `continue_url`: an HTTPS link
    that hands the shopper from the agent to the store's own page.
  - [Gemini and UCP](UCP_GEMINI.md) sketches the smallest UCP layer that
    fits: Google's cart transfer, a `/.well-known/ucp` profile and one
    `POST /carts` that returns the checkout link. The cart rules wouldn't
    change.
- **Not the Poppy commerce extension.** Shopify co-authored it to link Poppy
  and UCP: guest or signed-in shopping, asking the shopper before certain
  actions, and "UCP Ask" for an agent to talk to the store's agent. This store
  covers the last of those with plain Poppy conversations.

## Security and privacy on each path

**Muse path:**

- Only allow-listed agents get in. Each request is signed for one method and
  URL within a short time window, so a captured request can't be replayed
  elsewhere.
- The shopper ID is chosen by Muse and different for every store. The store
  derives the cart key from it with a secret, so nobody can compute another
  shopper's cart key.
- Personal context, such as sizes and preferences, stays with Muse unless
  Muse chooses to send it.

**Gemini path:**

- The tools are open to anyone who knows the address. They can search, and
  they can build carts of their own; they can't reach anyone else's cart.
- A cart token is 32 bytes that can't be computed without the store's secret.
  Whoever holds it can read and change that cart, so it should be treated
  like a password. The store keeps only a keyed hash of it.
- The token comes from the `idempotency_key` of the add that started the
  cart, so a retry of that add gets the same cart. That key is therefore as
  sensitive as the token, and the trace masks it. A first add with a key
  shorter than 16 characters is refused before anything is written.
- Rate limits count per client address. Many Gemini users may share Google's
  addresses, so the store-wide limit on messages to the assistant doesn't
  apply here; the per-address request budget does.
- Gemini warns the shopper that a custom app is outside Google's control, and
  asks before each write action.

**Both paths:**

- A checkout link names one cart and an expiry, signed with the store's
  secret. It shows the cart read-only and changes nothing.
- The protocol trace never records signed tokens, cart tokens, idempotency
  keys or message text, and shows a shopper only as a short hash.
- Guardrails run inside the orchestrator, so only the Muse conversation path
  passes through them. A public store should turn them on; see
  [Guardrails](GUARDRAILS.md).

## Try it: from the website to Muse and Gemini

Start with the store working on `http://localhost:3000`, as in the
[README's Get Started](../README.md#get-started). The website keeps working
unchanged; these steps add the agent gateway beside it and publish it so
personal agents on the internet can reach it.

**You need** a domain you control, here `shop.example.com`, and a way to put
it on HTTPS in front of this machine. The steps use a
[Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/),
which needs no open ports; any TLS reverse proxy works the same way.

1. **Create the tunnel and its address.**

   ```bash
   cloudflared tunnel login
   cloudflared tunnel create retail-shop
   cloudflared tunnel route dns retail-shop shop.example.com
   ```

2. **Route the agent paths to the gateway and the rest to the website.**
   In the tunnel's config file:

   ```yaml
   tunnel: retail-shop
   credentials-file: <the file "tunnel create" wrote>
   ingress:
     - hostname: shop.example.com
       path: ^/(\.well-known/poppy\.json$|poppy/|mcp$|cart/)
       service: http://localhost:8020
     - hostname: shop.example.com
       service: http://localhost:3000
     - service: http_status:404
   ```

   To keep the website private, change the second rule to `path: ^/images/`,
   so agents can still show product images.

3. **Start the gateway beside the running stack.**

   ```bash
   export PUBLIC_BASE_URL=https://shop.example.com
   export PRODUCT_IMAGE_BASE_URL="$PUBLIC_BASE_URL"
   export POPPY_ID_SECRET="$(openssl rand -hex 32)"   # keep it: changing it empties every cart
   export ALLOWED_AGENTS=https://muse.ai/poppy/agent.json
   export CLIENT_IP_HEADER=CF-Connecting-IP
   docker compose -f docker-compose.yaml -f docker-compose-agents.yaml up -d --build --no-deps agent-gateway
   cloudflared tunnel run retail-shop
   ```

   `--no-deps` starts only the gateway and leaves the running stack alone.
   A public store should also run with guardrails on
   (`GUARDRAILS_AVAILABLE=true`, see [Guardrails](GUARDRAILS.md)).

4. **Check it from outside.**

   ```bash
   curl -s https://shop.example.com/.well-known/poppy.json
   curl -s https://shop.example.com/mcp -H 'Content-Type: application/json' \
     -H 'Accept: application/json, text/event-stream' \
     -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
   ```

   The first returns the discovery file; the second lists six tools.

5. **Shop with Muse.** Ask Muse: "Use Poppy to shop at shop.example.com. Find
   me a black dress for an evening event under $150." Then follow
   [the Muse session](POPPY_MUSE.md#the-session-step-by-step).

6. **Shop with Gemini.** In Gemini, add a custom app with the URL
   `https://shop.example.com/mcp`, as in
   [Connecting the store to Gemini](GEMINI_MCP.md#connecting-the-store-to-gemini).
   Then ask: "@Example Shop Find me a black dress for an evening event under
   $150." and follow [the Gemini session](GEMINI_MCP.md#the-session-step-by-step).

7. **Watch the store's side.** Every exchange is one trace line:

   ```bash
   docker logs -f agent-gateway 2>&1 | grep poppy.trace
   ```

   [Reading the protocol trace](POPPY_MUSE.md#reading-the-protocol-trace)
   explains each field. A Muse request refused with
   `agent not accepted` means `ALLOWED_AGENTS` is missing Muse's ID.

## What a store operator sets up

| Step | For Muse | For Gemini |
| --- | --- | --- |
| Run the gateway with `PUBLIC_BASE_URL` and `POPPY_ID_SECRET` | Required | Required for cart tokens and checkout links |
| Publish it over HTTPS: the gateway's paths to the gateway, everything else to the website (or only `/images/`, if the website stays private) | Required | Required |
| `ALLOWED_AGENTS=https://muse.ai/poppy/agent.json` | Required | Not used |
| `CLIENT_IP_HEADER=CF-Connecting-IP` behind Cloudflare | Recommended | Recommended: it's how anonymous callers are told apart |
| Serve `poppy.json` at the domain shoppers name | Recommended, so Muse finds the store unprompted | Not used |
| Tell shoppers the MCP address | Not needed | Required: `https://<store>/mcp` |
| Listing in Gemini's app directory | Not applicable | Optional; needs Google's Connected Apps review |

The [agent gateway README](../agent_gateway/README.md#turning-it-on) has the
commands and every setting.
