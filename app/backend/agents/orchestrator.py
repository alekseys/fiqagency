import asyncio
import os
import re
import unicodedata
from dotenv import load_dotenv

from agent_framework import Agent, Message, Content
from agent_framework.azure import AzureAISearchContextProvider
from agent_framework_openai import OpenAIChatClient
from azure.search.documents.aio import SearchClient

try:
    from agents.auth import create_credential
except ModuleNotFoundError:
    from auth import create_credential

# Load environment variables from .azure/config/.env if available
load_dotenv('./.azure/fiqagents/.env', override=True)

# Construct endpoints from environment variables
SEARCH_SERVICE = os.getenv("AZURE_SEARCH_SERVICE")
if SEARCH_SERVICE:
    SEARCH_ENDPOINT = f"https://{SEARCH_SERVICE}.search.windows.net"
else:
    SEARCH_ENDPOINT = os.getenv("AZURE_SEARCH_ENDPOINT")

OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
MODEL = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")

# Note: Knowledge Bases (kb1-hr, kb2-marketing, kb3-products) must be created in Azure AI Foundry
# Either through: 1) The portal, OR 2) Running setup_knowledge_bases.sh with proper permissions
# They reference Knowledge Sources that encompass the Azure Search indexes
AZURE_AI_PROJECT_ENDPOINT = os.getenv("AZURE_AI_PROJECT_ENDPOINT")

HR_KB_NAME = "kb1-hr"
MKT_KB_NAME = "kb2-marketing"
PRD_KB_NAME = "kb3-products"
PRODUCTS_INDEX_NAME = "index-products"

# ✅ IMPORTANT: provide source_id (prefer env vars)
HR_SOURCE_ID = os.getenv("KB1_HR_SOURCE_ID", HR_KB_NAME)
MKT_SOURCE_ID = os.getenv("KB2_MARKETING_SOURCE_ID", MKT_KB_NAME)
PRD_SOURCE_ID = os.getenv("KB3_PRODUCTS_SOURCE_ID", PRD_KB_NAME)

HR_INSTRUCTIONS = """You are an HR Specialist Agent for Zava Corporation.
Answer questions about HR policies, PTO, benefits, and employee handbook using the knowledge base.
Be specific and cite sources when possible."""

MARKETING_INSTRUCTIONS = """You are a Marketing Specialist Agent for Zava Corporation.
Answer questions about marketing campaigns, brand guidelines, and marketing strategies using the knowledge base.
Be specific and cite sources when possible."""

PRODUCTS_INSTRUCTIONS = """You are a Products Specialist Agent for Zava Corporation.
Answer questions about products, catalog, specifications, and pricing using the knowledge base.
Be specific and cite sources when possible."""

ROUTER_INSTRUCTIONS = """You are a routing agent. Analyze the user query and determine which specialist should handle it.

Respond with ONLY one of these agent names:
- "hr"
- "marketing"
- "products"

Just respond with the agent name, nothing else."""


def is_content_filter_error(error: Exception) -> bool:
    message = str(error).lower()
    return "content management policy" in message or "response was filtered" in message


def extract_filter_stop_reason(error: Exception) -> str:
    response = getattr(error, "response", None)
    if response is not None:
        try:
            payload = response.json()
        except Exception:
            payload = None

        if isinstance(payload, dict):
            error_payload = payload.get("error")
            if isinstance(error_payload, dict):
                code = error_payload.get("code") or "content_management_policy"
                message = error_payload.get("message")
                if isinstance(message, str) and message.strip():
                    if "content management policy" in message.lower():
                        return (
                            f"Azure returned HTTP 400 with stop reason '{code}'. "
                            "The request was blocked by the content management policy during model action, "
                            "but this endpoint did not return a narrower category, severity, or policy identifier."
                        )
                    return f"Azure returned HTTP 400 with stop reason '{code}': {message.strip()}"

    detail = str(error).strip()
    return (
        "Azure blocked the model action during answer synthesis. "
        "The service did not expose a narrower policy category in the response body. "
        f"Raw detail: {detail}"
    )


def parse_product_content(raw_content: str, title: str) -> tuple[list[str], str | None, str | None]:
    content = raw_content.strip()
    title_prefix = f"{title}:"
    if content.startswith(title_prefix):
        content = content[len(title_prefix):].strip()

    parts = [part.strip() for part in re.split(r"\.\s+", content) if part.strip()]
    features: list[str] = []
    price: str | None = None
    stock: str | None = None

    for part in parts:
        lower_part = part.lower()
        if lower_part.startswith("price:"):
            price = part.split(":", 1)[1].strip()
            continue
        if lower_part.startswith("stock:"):
            stock = part.split(":", 1)[1].strip()
            continue
        features.append(part)

    return features, price, stock


def format_product_fallback_response(title: str, category: str | None, raw_content: str, stop_reason: str) -> str:
    features, price, stock = parse_product_content(raw_content, title)

    lines = [
        "I couldn't use the normal grounded model response for this product question because Azure OpenAI filtered the composed retrieval prompt during answer synthesis.",
        "That means the failure is happening in the model step used by the products knowledge base, not because your question is malformed.",
        f"Actual stop reason from the upstream service: {stop_reason}",
        "I matched the closest product entry directly from the product catalog instead:",
        "",
        f"Product: {title}" + (f" ({category})" if category else ""),
    ]

    if features:
        lines.append("Key catalog details:")
        lines.extend([f"- {feature}" for feature in features])

    if price:
        lines.append(f"Price: {price}")
    if stock:
        lines.append(f"Stock: {stock}")

    lines.append("")
    lines.append("If you want, ask for a narrower attribute such as battery life, display, connectivity, or price and I can answer from the catalog data directly.")

    return "\n".join(lines)


async def build_products_fallback(query: str, credential: object, error: Exception) -> tuple[str, list[dict]]:
    stop_reason = extract_filter_stop_reason(error)
    search_terms = query
    lowered_query = query.lower()
    if "watch" in lowered_query:
        search_terms = f"{query} ProFit Watch wearable"
    elif "headphone" in lowered_query:
        search_terms = f"{query} SoundMax headphones audio"

    async with SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=PRODUCTS_INDEX_NAME,
        credential=credential,
    ) as search_client:
        results = await search_client.search(
            search_text=search_terms,
            top=1,
            select=["title", "category", "content"],
        )

        async for result in results:
            title = result.get("title") or "Matching product"
            category = result.get("category")
            content = result.get("content") or ""
            response_text = format_product_fallback_response(title, category, content, stop_reason)
            return response_text, [{"kb": PRD_KB_NAME, "title": title, "fallback": True}]

    return (
        "I couldn't generate the normal grounded answer because Azure OpenAI filtered the products prompt, and I also couldn't find a close product match in the direct catalog lookup. "
        f"Actual stop reason from the upstream service: {stop_reason}",
        [{"kb": PRD_KB_NAME, "fallback": True}],
    )


def extract_sources(response: object, knowledge_base_name: str) -> list[dict]:
    """Best-effort extraction of source metadata from agent responses."""
    sources: list[dict] = []

    citations = getattr(response, "citations", None)
    if isinstance(citations, list):
        for citation in citations:
            if not isinstance(citation, dict):
                continue

            sources.append(
                {
                    "kb": citation.get("kb") or knowledge_base_name,
                    "title": citation.get("title"),
                    "filepath": citation.get("filepath"),
                    "url": citation.get("url"),
                }
            )

    if sources:
        return sources

    return [{"kb": knowledge_base_name}]


def user_message(text: str) -> Message:
    return Message(role="user", contents=[Content.from_text(text)])


def sanitize_query(raw_query: str) -> tuple[str, bool]:
    sanitized_chars: list[str] = []
    removed_control_chars = False

    for char in raw_query:
        if char in {"\n", "\r", "\t"}:
            sanitized_chars.append(" ")
            continue

        if unicodedata.category(char).startswith("C"):
            removed_control_chars = True
            continue

        sanitized_chars.append(char)

    sanitized_query = "".join(sanitized_chars).strip()
    sanitized_query = re.sub(r"\s+", " ", sanitized_query)
    return sanitized_query, removed_control_chars


def infer_route_from_keywords(query: str) -> str | None:
    lowered_query = query.lower()

    hr_keywords = ["pto", "benefit", "holiday", "leave", "sabbatical", "hr", "employee handbook", "parental"]
    marketing_keywords = ["brand", "campaign", "marketing", "logo", "color", "social media", "audience"]
    product_keywords = [
        "product",
        "feature",
        "spec",
        "price",
        "battery",
        "display",
        "watch",
        "headphone",
        "earbud",
        "keyboard",
        "laptop",
        "tablet",
        "charger",
        "camera",
    ]

    if any(keyword in lowered_query for keyword in hr_keywords):
        return "hr"
    if any(keyword in lowered_query for keyword in marketing_keywords):
        return "marketing"
    if any(keyword in lowered_query for keyword in product_keywords):
        return "products"

    return None


async def route_query(router: Agent, query: str) -> str:
    inferred_route = infer_route_from_keywords(query)
    if inferred_route:
        return inferred_route

    resp = await router.run(user_message(query))
    route = (resp.text or "").strip().lower()
    if "hr" in route:
        return "hr"
    if "marketing" in route or "brand" in route or "campaign" in route:
        return "marketing"
    if "product" in route:
        return "products"
    return "hr"


async def run_single_query(query: str) -> tuple[str, str, list[dict]]:
    """Run one query through the router and the matching specialist agent."""
    async with create_credential() as credential:
        client = OpenAIChatClient(
            azure_endpoint=OPENAI_ENDPOINT,
            credential=credential,
            model=MODEL,
        )

        async with (
            AzureAISearchContextProvider(
                HR_SOURCE_ID,
                endpoint=SEARCH_ENDPOINT,
                knowledge_base_name=HR_KB_NAME,
                credential=credential,
                mode="agentic",
                knowledge_base_output_mode="answer_synthesis",
            ) as hr_kb,
            AzureAISearchContextProvider(
                MKT_SOURCE_ID,
                endpoint=SEARCH_ENDPOINT,
                knowledge_base_name=MKT_KB_NAME,
                credential=credential,
                mode="agentic",
                knowledge_base_output_mode="answer_synthesis",
            ) as marketing_kb,
            AzureAISearchContextProvider(
                PRD_SOURCE_ID,
                endpoint=SEARCH_ENDPOINT,
                knowledge_base_name=PRD_KB_NAME,
                credential=credential,
                mode="agentic",
                knowledge_base_output_mode="answer_synthesis",
            ) as products_kb,
        ):
            router = Agent(client=client, instructions=ROUTER_INSTRUCTIONS)

            specialists = {
                "hr": Agent(client=client, context_providers=[hr_kb], instructions=HR_INSTRUCTIONS),
                "marketing": Agent(client=client, context_providers=[marketing_kb], instructions=MARKETING_INSTRUCTIONS),
                "products": Agent(client=client, context_providers=[products_kb], instructions=PRODUCTS_INSTRUCTIONS),
            }

            route = await route_query(router, query)
            try:
                response = await specialists[route].run(user_message(query))
            except Exception as error:
                if route == "products" and is_content_filter_error(error):
                    fallback_text, fallback_sources = await build_products_fallback(query, credential, error)
                    return route, fallback_text, fallback_sources
                raise

            knowledge_base_name = {
                "hr": HR_KB_NAME,
                "marketing": MKT_KB_NAME,
                "products": PRD_KB_NAME,
            }[route]

            return route, response.text or "", extract_sources(response, knowledge_base_name)


async def run_orchestrator():
    print("\n🤖 Multi-Agent Orchestrator with KB Grounding")
    print("=" * 55)
    print("Type 'quit' to exit\n")

    while True:
        try:
            raw_query = input("❓ Question: ")
        except EOFError:
            print("\n👋 Goodbye!")
            return
        except KeyboardInterrupt:
            print("\n\nRequest cancelled. Type 'quit' to exit.")
            continue

        query, removed_control_chars = sanitize_query(raw_query)
        if removed_control_chars:
            print("⚠️ Ignored non-printable control characters in the input.")

        if not query:
            continue
        if query.lower() in ["quit", "exit", "q"]:
            print("\n👋 Goodbye!")
            return

        try:
            route, response_text, _sources = await run_single_query(query)
        except (asyncio.CancelledError, KeyboardInterrupt):
            print("\nRequest cancelled. You can ask another question.")
            continue
        except Exception as error:
            print(f"\nRequest failed: {error}")
            print("-" * 55)
            continue

        print(f"📍 Routing to: {route.upper()} agent")
        print(f"\n💬 Response:\n{response_text}\n")
        print("-" * 55)


if __name__ == "__main__":
    try:
        asyncio.run(run_orchestrator())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
