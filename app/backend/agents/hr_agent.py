"""HR Agent - Connected to kb1-hr Knowledge Base."""

import asyncio
import os
from dotenv import load_dotenv

from agent_framework import Agent, Message, Content
from agent_framework.azure import AzureAISearchContextProvider
from agent_framework_openai import OpenAIChatClient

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

HR_INSTRUCTIONS = """You are an HR Specialist Agent for Zava Corporation.
Answer questions about HR policies, PTO, benefits, and employee handbook using the knowledge base.
Be specific and cite sources when possible."""


async def run_hr_agent(query: str) -> str:
    """Run the HR agent with a query."""
    async with create_credential() as credential:
        # Use Azure OpenAI directly
        client = OpenAIChatClient(
            azure_endpoint=OPENAI_ENDPOINT,
            credential=credential,
            model=MODEL
        )

        async with AzureAISearchContextProvider(
            endpoint=SEARCH_ENDPOINT,
            knowledge_base_name="kb1-hr",
            credential=credential,
            mode="agentic",
            knowledge_base_output_mode="answer_synthesis",
        ) as kb_context:
            agent = Agent(
                client=client,
                context_providers=[kb_context],
                instructions=HR_INSTRUCTIONS,
            )

            # ✅ Compatible with your installed agent-framework:
            # Role is a string, and messages are Message/Content (not ChatMessage/Role.USER)
            message = Message(role="user", contents=[Content.from_text(query)])

            response = await agent.run(message)
            # AgentRunResponse typically contains one main message; commonly .text is available
            return response.text


async def main():
    print("\n🧑‍💼 HR Agent (kb1-hr)")
    print("=" * 50)

    query = "What is the PTO policy?"
    print(f"\n❓ Query: {query}")

    response = await run_hr_agent(query)
    print(f"\n💬 Response:\n{response}")


if __name__ == "__main__":
    asyncio.run(main())
