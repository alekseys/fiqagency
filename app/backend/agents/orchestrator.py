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

KB_METADATA = {
    HR_KB_NAME: {
        "kbLabel": "HR Knowledge Base",
        "defaultTitle": "HR policy and handbook documents",
        "sourceSummary": "Grounded from HR policy content across SharePoint, HR search indexes, and curated HR web sources.",
        "knowledgeSources": [
            {"name": "ks-hr-sharepoint", "label": "HR SharePoint", "type": "searchIndex", "indexName": "index-hr-sharepoint"},
            {"name": "ks-hr-aisearch", "label": "HR Search Index", "type": "searchIndex", "indexName": "index-hr"},
            {"name": "ks-hr-web", "label": "HR Web Content", "type": "web"},
        ],
    },
    MKT_KB_NAME: {
        "kbLabel": "Marketing Knowledge Base",
        "defaultTitle": "Marketing campaign and brand reference documents",
        "sourceSummary": "Grounded from marketing campaign content, web references, and brand guidance documents.",
        "knowledgeSources": [
            {"name": "ks-marketing", "label": "Marketing Search Index", "type": "searchIndex", "indexName": "index-marketing"},
            {"name": "ks-marketing-web", "label": "Marketing Web Content", "type": "web"},
            {"name": "ks-blob-marketing", "label": "Marketing Blob Content", "type": "azureBlob"},
        ],
    },
    PRD_KB_NAME: {
        "kbLabel": "Products Knowledge Base",
        "defaultTitle": "Product catalog and specification records",
        "sourceSummary": "Grounded from the product catalog search index and optional OneLake product sources.",
        "knowledgeSources": [
            {"name": "ks-products", "label": "Product Catalog", "type": "searchIndex", "indexName": "index-products"},
            {"name": "ks-products-onelake", "label": "Products OneLake", "type": "indexedOneLake"},
        ],
    },
}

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


def tokenize_for_search_ranking(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in {"what", "does", "have", "with", "from", "that", "this", "your", "about"}
    }


def score_search_result(query: str, result: dict) -> float:
    query_tokens = tokenize_for_search_ranking(query)
    if not query_tokens:
        return float(result.get("@search.score") or 0.0)

    title_tokens = tokenize_for_search_ranking(str(result.get("title") or ""))
    category_tokens = tokenize_for_search_ranking(str(result.get("category") or ""))
    content_tokens = tokenize_for_search_ranking(str(result.get("content") or ""))

    score = float(result.get("@search.score") or 0.0)
    score += len(query_tokens & title_tokens) * 5.0
    score += len(query_tokens & category_tokens) * 2.0
    score += len(query_tokens & content_tokens) * 1.0
    return score


async def find_best_search_result(search_client: SearchClient, query: str) -> dict | None:
    best_result: dict | None = None
    best_score = float("-inf")

    results = await search_client.search(search_text=query, top=3)
    async for result in results:
        result_dict = dict(result)
        candidate_score = score_search_result(query, result_dict)
        if candidate_score > best_score:
            best_result = result_dict
            best_score = candidate_score

    return best_result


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


def build_default_source(knowledge_base_name: str) -> dict:
    metadata = KB_METADATA.get(knowledge_base_name, {})
    knowledge_sources = metadata.get("knowledgeSources", [])
    return {
        "kb": knowledge_base_name,
        "kbLabel": metadata.get("kbLabel", knowledge_base_name),
        "title": metadata.get("defaultTitle", f"Grounding documents from {knowledge_base_name}"),
        "sourceSummary": metadata.get("sourceSummary", "Grounded from knowledge-base retrieval."),
        "knowledgeSources": [source.get("name") for source in knowledge_sources],
        "sourceLabels": [source.get("label") for source in knowledge_sources if source.get("label")],
        "indexNames": [source.get("indexName") for source in knowledge_sources if source.get("indexName")],
        "sourceTypes": sorted({source.get("type") for source in knowledge_sources if source.get("type")}),
    }


def is_generic_source_value(value: str | None, knowledge_base_name: str) -> bool:
    if not value:
        return True

    normalized = value.strip().lower()
    metadata = KB_METADATA.get(knowledge_base_name, {})
    generic_values = {
        knowledge_base_name.lower(),
        str(metadata.get("kbLabel", "")).strip().lower(),
        str(metadata.get("defaultTitle", "")).strip().lower(),
    }
    generic_values.update(
        str(source.get("name", "")).strip().lower()
        for source in metadata.get("knowledgeSources", [])
        if source.get("name")
    )
    return normalized in generic_values


def build_source_from_citation(citation: dict, knowledge_base_name: str) -> dict:
    metadata = KB_METADATA.get(knowledge_base_name, {})
    knowledge_sources = metadata.get("knowledgeSources", [])

    raw_title = (
        citation.get("title")
        or citation.get("name")
        or citation.get("documentTitle")
        or citation.get("document_id")
        or citation.get("chunk_id")
    )
    title = None if is_generic_source_value(raw_title, knowledge_base_name) else raw_title

    filepath = (
        citation.get("filepath")
        or citation.get("path")
        or citation.get("filePath")
        or citation.get("storagePath")
    )
    url = citation.get("url") or citation.get("sourceUrl")
    source_name = (
        citation.get("knowledgeSource")
        or citation.get("knowledgeSourceName")
        or citation.get("source_name")
        or citation.get("sourceName")
    )
    source_type = citation.get("sourceType") or citation.get("type")
    index_name = citation.get("indexName") or citation.get("index") or citation.get("searchIndex")
    snippet = citation.get("content") or citation.get("snippet") or citation.get("quote")
    document_id = citation.get("document_id") or citation.get("documentId")
    chunk_id = citation.get("chunk_id") or citation.get("chunkId")

    if source_name:
        matching_source = next((source for source in knowledge_sources if source.get("name") == source_name), None)
        if matching_source:
            source_type = source_type or matching_source.get("type")
            index_name = index_name or matching_source.get("indexName")
    else:
        matching_source = next((source for source in knowledge_sources if source.get("indexName") == index_name), None)

    source_label = matching_source.get("label") if matching_source else None

    return {
        "kb": knowledge_base_name,
        "kbLabel": metadata.get("kbLabel", knowledge_base_name),
        "title": title or filepath or url or document_id or chunk_id or metadata.get("defaultTitle"),
        "filepath": filepath,
        "url": url,
        "knowledgeSource": source_name,
        "sourceLabel": source_label,
        "sourceType": source_type,
        "indexName": index_name,
        "snippet": snippet,
        "documentId": document_id,
        "chunkId": chunk_id,
    }


def build_source_from_search_result(result: dict, knowledge_base_name: str, source_config: dict) -> dict:
    metadata = KB_METADATA.get(knowledge_base_name, {})
    snippet = (result.get("content") or "").strip()
    if len(snippet) > 280:
        snippet = f"{snippet[:277].rstrip()}..."

    return {
        "kb": knowledge_base_name,
        "kbLabel": metadata.get("kbLabel", knowledge_base_name),
        "title": result.get("title") or result.get("name") or result.get("id") or metadata.get("defaultTitle"),
        "documentId": result.get("id"),
        "url": result.get("url"),
        "category": result.get("category"),
        "sourceSummary": f"Retrieved from {source_config.get('label') or source_config.get('name')} in Azure AI Search.",
        "knowledgeSource": source_config.get("name"),
        "sourceLabel": source_config.get("label") or source_config.get("name"),
        "sourceType": source_config.get("type"),
        "indexName": source_config.get("indexName"),
        "snippet": snippet or None,
    }


async def lookup_grounding_sources(query: str, knowledge_base_name: str, credential: object) -> list[dict]:
    metadata = KB_METADATA.get(knowledge_base_name, {})
    grounding_sources: list[dict] = []

    for source_config in metadata.get("knowledgeSources", []):
        index_name = source_config.get("indexName")
        if not index_name:
            continue

        async with SearchClient(
            endpoint=SEARCH_ENDPOINT,
            index_name=index_name,
            credential=credential,
        ) as search_client:
            result = await find_best_search_result(search_client, query)
            if result:
                grounding_sources.append(build_source_from_search_result(result, knowledge_base_name, source_config))

    return dedupe_sources(grounding_sources)


def dedupe_sources(sources: list[dict]) -> list[dict]:
    deduped_sources: list[dict] = []
    seen_keys: set[tuple] = set()

    for source in sources:
        key = (
            source.get("kb"),
            source.get("title"),
            source.get("filepath"),
            source.get("url"),
            source.get("knowledgeSource"),
            source.get("indexName"),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped_sources.append(source)

    return deduped_sources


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
            return response_text, [{
                "kb": PRD_KB_NAME,
                "kbLabel": KB_METADATA[PRD_KB_NAME]["kbLabel"],
                "title": title,
                "sourceSummary": "Matched directly from the product catalog fallback path because KB answer synthesis was blocked.",
                "knowledgeSource": "ks-products",
                "sourceType": "searchIndex",
                "indexName": PRODUCTS_INDEX_NAME,
                "fallback": True,
                "category": category,
            }]

    return (
        "I couldn't generate the normal grounded answer because Azure OpenAI filtered the products prompt, and I also couldn't find a close product match in the direct catalog lookup. "
        f"Actual stop reason from the upstream service: {stop_reason}",
        [{
            **build_default_source(PRD_KB_NAME),
            "fallback": True,
        }],
    )


def extract_sources(response: object, knowledge_base_name: str) -> list[dict]:
    """Best-effort extraction of source metadata from agent responses."""
    sources: list[dict] = []

    citations = getattr(response, "citations", None)
    if isinstance(citations, list):
        for citation in citations:
            if not isinstance(citation, dict):
                continue

            sources.append(build_source_from_citation(citation, knowledge_base_name))

    if sources:
        return dedupe_sources(sources)

    return []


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

            sources = extract_sources(response, knowledge_base_name)
            if not sources:
                sources = await lookup_grounding_sources(query, knowledge_base_name, credential)
            if not sources:
                sources = [build_default_source(knowledge_base_name)]

            return route, response.text or "", sources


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
