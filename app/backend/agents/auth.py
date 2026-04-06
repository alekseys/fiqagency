import os

from azure.identity.aio import DefaultAzureCredential, ManagedIdentityCredential


def create_credential() -> ManagedIdentityCredential | DefaultAzureCredential:
    client_id = os.getenv("AZURE_CLIENT_ID")
    if client_id:
        return ManagedIdentityCredential(client_id=client_id)

    return DefaultAzureCredential()