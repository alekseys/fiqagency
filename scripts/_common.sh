#!/bin/bash
#
# Common functions for deployment scripts
#

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Logging functions
log_info() { echo -e "${BLUE}[INFO]${NC} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }

log_step() {
    echo ""
    echo -e "${GREEN}════════════════════════════════════════════════════════════${NC}"
    echo -e "${GREEN}  $1${NC}"
    echo -e "${GREEN}════════════════════════════════════════════════════════════${NC}"
}

# Check required environment variables
check_env() {
    local var_name=$1
    if [ -z "${!var_name}" ]; then
        log_error "Required environment variable not set: $var_name"
        exit 1
    fi
}

# API call with retry
api_call() {
    local method=$1
    local url=$2
    local data=$3
    local max_retries=3
    local retry=0
    
    while [ $retry -lt $max_retries ]; do
        if [ -n "$data" ]; then
            HTTP_CODE=$(curl -s -o /tmp/api_response.json -w "%{http_code}" \
                -X "$method" "$url" \
                -H "api-key: ${SEARCH_KEY}" \
                -H "Content-Type: application/json" \
                -d "$data")
        else
            HTTP_CODE=$(curl -s -o /tmp/api_response.json -w "%{http_code}" \
                -X "$method" "$url" \
                -H "api-key: ${SEARCH_KEY}")
        fi
        
        if [ "$HTTP_CODE" -ge 200 ] && [ "$HTTP_CODE" -lt 300 ]; then
            return 0
        elif [ "$HTTP_CODE" -eq 429 ]; then
            retry=$((retry + 1))
            log_warn "Rate limited, waiting 10s... (attempt $retry/$max_retries)"
            sleep 10
        else
            return 1
        fi
    done
    return 1
}

# Initialize search-related environment variables from azd/azure state when missing.
init_search_context() {
    local resource_group="${RESOURCE_GROUP:-${AZURE_RESOURCE_GROUP:-${RG_NAME:-}}}"
    local subscription_id="${SUBSCRIPTION_ID:-${AZURE_SUBSCRIPTION_ID:-}}"

    if [ -z "$resource_group" ]; then
        resource_group=$(az group list --query "[?contains(name,'fiq')].name | [0]" -o tsv 2>/dev/null || true)
    fi
    if [ -z "$resource_group" ]; then
        log_error "Unable to determine resource group for search setup."
        return 1
    fi

    if [ -n "$subscription_id" ]; then
        az account set --subscription "$subscription_id" >/dev/null 2>&1 || true
    fi

    if [ -z "$SEARCH_SERVICE" ]; then
        SEARCH_SERVICE="${AZURE_SEARCH_SERVICE:-$(az search service list -g "$resource_group" --query "[0].name" -o tsv 2>/dev/null || true)}"
    fi
    if [ -z "$SEARCH_ENDPOINT" ] && [ -n "$SEARCH_SERVICE" ]; then
        SEARCH_ENDPOINT="https://${SEARCH_SERVICE}.search.windows.net"
    fi
    if [ -z "$SEARCH_KEY" ] && [ -n "$SEARCH_SERVICE" ]; then
        SEARCH_KEY=$(az search admin-key show -g "$resource_group" --service-name "$SEARCH_SERVICE" --query primaryKey -o tsv 2>/dev/null || true)
    fi

    if [ -z "$STORAGE_ACCOUNT" ]; then
        STORAGE_ACCOUNT="${AZURE_STORAGE_ACCOUNT:-$(az storage account list -g "$resource_group" --query "[0].name" -o tsv 2>/dev/null || true)}"
    fi

    if [ -z "$OPENAI_ENDPOINT" ]; then
        OPENAI_ENDPOINT="${AZURE_OPENAI_ENDPOINT:-}"
    fi
    if [ -z "$OPENAI_ENDPOINT" ]; then
        OPENAI_ENDPOINT=$(az cognitiveservices account list -g "$resource_group" --query "[?kind=='OpenAI'].properties.endpoint | [0]" -o tsv 2>/dev/null || true)
    fi
    if [ -z "$OPENAI_CHAT_DEPLOYMENT" ]; then
        OPENAI_CHAT_DEPLOYMENT="${AZURE_OPENAI_CHAT_DEPLOYMENT:-}"
    fi

    export RESOURCE_GROUP="$resource_group"
    export SUBSCRIPTION_ID="$subscription_id"
    export SEARCH_SERVICE
    export SEARCH_ENDPOINT
    export SEARCH_KEY
    export STORAGE_ACCOUNT
    export OPENAI_ENDPOINT
    export OPENAI_CHAT_DEPLOYMENT

    if [ -z "$SEARCH_ENDPOINT" ] || [ -z "$SEARCH_KEY" ]; then
        log_error "Unable to initialize SEARCH_ENDPOINT/SEARCH_KEY for search setup."
        return 1
    fi

    return 0
}
