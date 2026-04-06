import { useState } from "react";

const formatMarkdown = (text: string): string => {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/\n/g, "<br />");
};

interface SourceInfo {
  kb: string;
  kbLabel?: string;
  title?: string;
  filepath?: string;
  url?: string;
  documentId?: string;
  chunkId?: string;
  sourceSummary?: string;
  knowledgeSource?: string;
  sourceLabel?: string;
  sourceLabels?: string[];
  knowledgeSources?: string[];
  sourceType?: string;
  sourceTypes?: string[];
  indexName?: string;
  indexNames?: string[];
  snippet?: string;
  category?: string;
  fallback?: boolean;
}

interface Message {
  role: "user" | "assistant";
  content: string;
  agent?: string;
  sources?: SourceInfo[];
}

interface ChatSuccessResponse {
  message: string;
  agent: string;
  sources?: SourceInfo[];
}

interface ChatErrorResponse {
  detail?: string;
}

type WorkflowStep = "idle" | "routing" | "hr" | "marketing" | "products" | "complete";

// Strongly type the node IDs used in the canvas/status logic.
type NodeId =
  | "input"
  | "orchestrator"
  | "hr"
  | "marketing"
  | "products"
  | "complete"
  | "idle";

interface TraceLog {
  timestamp: string;
  type: "info" | "route" | "query" | "response";
  message: string;
}

interface AgentInfo {
  id: string;
  name: string;
  icon: string;
  description: string;
  model: string;
  connectedKB: string | null;
  knowledgeSources: string[];
}

interface KBInfo {
  id: string;
  name: string;
  icon: string;
  description: string;
  retrievalMode: string;
  model: string;
  knowledgeSources: string[];
}

const agents: AgentInfo[] = [
  {
    id: "orchestrator",
    name: "Orchestrator",
    icon: "",
    description:
      "Routes user queries to the appropriate specialist agent based on intent analysis. Uses GPT-4.1 for intelligent routing decisions.",
    model: "gpt-4.1",
    connectedKB: null,
    knowledgeSources: [],
  },
  {
    id: "hr",
    name: "HR Agent",
    icon: "",
    description:
      "Handles all HR-related queries including PTO policies, benefits, employee handbook, and company policies.",
    model: "gpt-4.1",
    connectedKB: "kb1-hr",
    knowledgeSources: ["ks-hr-sharepoint", "ks-hr-aisearch", "ks-hr-web"],
  },
  {
    id: "marketing",
    name: "Marketing Agent",
    icon: "",
    description:
      "Specializes in marketing inquiries including brand guidelines, campaign information, and competitor analysis.",
    model: "gpt-4.1",
    connectedKB: "kb2-marketing",
    knowledgeSources: ["ks-marketing", "ks-blob-marketing", "ks-marketing-web"],
  },
  {
    id: "products",
    name: "Products Agent",
    icon: "",
    description:
      "Expert on product catalog, specifications, pricing, and feature information.",
    model: "gpt-4.1",
    connectedKB: "kb3-products",
    knowledgeSources: ["ks-products", "ks-products-onelake"],
  },
];

const knowledgeBases: KBInfo[] = [
  {
    id: "kb1-hr",
    name: "HR Knowledge Base",
    icon: "",
    description:
      "Contains HR policies, employee handbook, PTO guidelines, benefits information, and company procedures.",
    retrievalMode: "Agentic Retrieval",
    model: "text-embedding-3-large",
    knowledgeSources: ["ks-hr-sharepoint", "ks-hr-aisearch", "ks-hr-web"],
  },
  {
    id: "kb2-marketing",
    name: "Marketing Knowledge Base",
    icon: "",
    description:
      "Brand guidelines, marketing campaigns, customer segments, competitor analysis, and promotional materials.",
    retrievalMode: "Agentic Retrieval",
    model: "text-embedding-3-large",
    knowledgeSources: ["ks-marketing", "ks-blob-marketing", "ks-marketing-web"],
  },
  {
    id: "kb3-products",
    name: "Products Knowledge Base",
    icon: "",
    description:
      "Complete product catalog with specifications, pricing, features, and inventory information.",
    retrievalMode: "Agentic Retrieval",
    model: "text-embedding-3-large",
    knowledgeSources: ["ks-products", "ks-products-onelake"],
  },
];

const sourceLogos: Record<string, string> = {
  "hr-agent": "👥",
  "marketing-agent": "📣",
  "products-agent": "📦",
  "kb1-hr": "📋",
  "kb2-marketing": "🎨",
  "kb3-products": "🏷️",
};

const predefinedQuestions = [
  { text: "What is the PTO policy at Zava?", agent: "HR" },
  { text: "What are Zava's brand colors?", agent: "Marketing" },
  { text: "What features does the Smart Fitness Watch have?", agent: "Products" },
];

const getErrorMessage = (payload: unknown): string => {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as ChatErrorResponse).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
  }

  return "Sorry, there was an error processing your request.";
};

const isViteDev = (): boolean => {
  return window.location.port === "5173";
};

const getUnavailableBackendMessage = (): string => {
  if (isViteDev()) {
    return "The Vite dev server is running, but the local backend is not reachable on http://127.0.0.1:8000. Start the backend app and try again.";
  }

  return "The backend service is currently unavailable. Please try again.";
};

const parseJsonPayload = (responseText: string): unknown => {
  if (!responseText.trim()) {
    return null;
  }

  try {
    return JSON.parse(responseText) as unknown;
  } catch {
    return responseText;
  }
};

const isChatSuccessResponse = (payload: unknown): payload is ChatSuccessResponse => {
  return Boolean(
    payload &&
      typeof payload === "object" &&
      typeof (payload as ChatSuccessResponse).message === "string" &&
      typeof (payload as ChatSuccessResponse).agent === "string"
  );
};

const formatSourceType = (source: SourceInfo): string => {
  if (source.sourceType) {
    return source.sourceType;
  }
  if (source.sourceTypes && source.sourceTypes.length > 0) {
    return source.sourceTypes.join(", ");
  }
  return "";
};

const getKbDisplayName = (source: SourceInfo): string => {
  if (source.kbLabel) {
    return source.kbLabel;
  }

  const kbInfo = knowledgeBases.find((kb) => kb.id === source.kb);
  return kbInfo?.name || source.kb;
};

const normalizeSourceText = (value?: string): string => (value || "").trim();

const isGenericSourceTitle = (source: SourceInfo, title?: string): boolean => {
  const normalized = normalizeSourceText(title).toLowerCase();
  if (!normalized) {
    return true;
  }

  const kbDisplayName = getKbDisplayName(source).toLowerCase();
  const genericTitles = new Set([
    source.kb.toLowerCase(),
    kbDisplayName,
    "grounding documents",
    "knowledge-base retrieval",
  ]);

  return genericTitles.has(normalized);
};

const formatSourceTitle = (source: SourceInfo): string => {
  if (!isGenericSourceTitle(source, source.title)) {
    return normalizeSourceText(source.title);
  }

  return (
    normalizeSourceText(source.filepath) ||
    normalizeSourceText(source.url) ||
    normalizeSourceText(source.documentId) ||
    normalizeSourceText(source.chunkId) ||
    getKbDisplayName(source)
  );
};

const shouldShowSourceKb = (source: SourceInfo): boolean => {
  return formatSourceTitle(source).toLowerCase() !== getKbDisplayName(source).toLowerCase();
};

const formatSourceDetails = (source: SourceInfo): string[] => {
  const details: string[] = [];

  if (source.sourceLabel) {
    details.push(`Source: ${source.sourceLabel}`);
  } else if (source.sourceLabels && source.sourceLabels.length > 0) {
    details.push(`Sources: ${source.sourceLabels.join(", ")}`);
  } else if (source.knowledgeSource) {
    details.push(`Source ID: ${source.knowledgeSource}`);
  }

  if (source.indexName) {
    details.push(`Index: ${source.indexName}`);
  } else if (source.indexNames && source.indexNames.length > 0) {
    details.push(`Indexes: ${source.indexNames.join(", ")}`);
  }

  if (source.filepath) {
    details.push(`Path: ${source.filepath}`);
  }

  if (source.url) {
    details.push(`URL: ${source.url}`);
  }

  if (source.documentId && normalizeSourceText(source.documentId) !== formatSourceTitle(source)) {
    details.push(`Document ID: ${source.documentId}`);
  }

  if (source.chunkId) {
    details.push(`Chunk ID: ${source.chunkId}`);
  }

  if (source.category) {
    details.push(`Category: ${source.category}`);
  }

  const sourceType = formatSourceType(source);
  if (sourceType) {
    details.push(`Type: ${sourceType}`);
  }

  if (source.fallback) {
    details.push("Fallback source");
  }

  return details;
};

function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [workflowStep, setWorkflowStep] = useState<WorkflowStep>("idle");
  const [activeAgent, setActiveAgent] = useState<string | null>(null);
  const [selectedAgent, setSelectedAgent] = useState<AgentInfo | null>(null);
  const [selectedKB, setSelectedKB] = useState<KBInfo | null>(null);
  const [traceLogs, setTraceLogs] = useState<TraceLog[]>([]);
  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});

  const getSourceTileKey = (messageIndex: number, sourceIndex: number): string =>
    `${messageIndex}:${sourceIndex}`;

  const toggleSourceTile = (messageIndex: number, sourceIndex: number) => {
    const tileKey = getSourceTileKey(messageIndex, sourceIndex);
    setExpandedSources((prev) => ({
      ...prev,
      [tileKey]: !prev[tileKey],
    }));
  };

  const addLog = (type: TraceLog["type"], message: string) => {
    // Removed fractionalSecondDigits for broader TS lib compatibility
    const timestamp = new Date().toLocaleTimeString("en-US", {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    setTraceLogs((prev) => [...prev, { timestamp, type, message }]);
  };

  const handleAgentClick = (agent: AgentInfo) => {
    if (selectedAgent?.id === agent.id) {
      setSelectedAgent(null);
    } else {
      setSelectedAgent(agent);
      setSelectedKB(null);
    }
  };

  const handleKBClick = (kb: KBInfo) => {
    if (selectedKB?.id === kb.id) {
      setSelectedKB(null);
    } else {
      setSelectedKB(kb);
      setSelectedAgent(null);
    }
  };

  const sendMessage = async (messageText?: string) => {
    const text = messageText || input;
    if (!text.trim()) return;

    // Clear previous conversation and logs
    setMessages([]);
    setTraceLogs([]);
    setExpandedSources({});

    const userMessage: Message = { role: "user", content: text };
    setMessages([userMessage]);
    setInput("");
    setIsLoading(true);
    setWorkflowStep("routing");

    addLog("info", `User query received: "${text}"`);
    addLog("route", "Orchestrator analyzing intent...");

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text }),
      });

      const responseText = await response.text();
      const data: unknown = parseJsonPayload(responseText);

      if (!response.ok) {
        const errorMessage =
          typeof data === "string"
            ? data.trim() || getUnavailableBackendMessage()
            : getErrorMessage(data) || getUnavailableBackendMessage();
        throw new Error(errorMessage);
      }

      if (!isChatSuccessResponse(data)) {
        throw new Error(
          data === null ? getUnavailableBackendMessage() : "Backend returned an unexpected response shape."
        );
      }

      // Set workflow step based on agent
      const agentType = data.agent?.replace("-agent", "") || "hr";
      setWorkflowStep(agentType as WorkflowStep);
      setActiveAgent(data.agent || null);

      const kbMap: Record<string, string> = {
        hr: "kb1-hr",
        marketing: "kb2-marketing",
        products: "kb3-products",
      };
      addLog("route", `Routed to ${data.agent || "specialist"}`);
      addLog(
        "query",
        `${data.agent} querying ${kbMap[agentType]} via agentic retrieval...`
      );

      // Log retrieved documents
      const sources = Array.isArray(data.sources) ? data.sources : [];
      if (sources && sources.length > 0) {
        const docNames = sources
          .map((s: SourceInfo) => formatSourceTitle(s))
          .join(", ");
        addLog("response", `Retrieved from ${kbMap[agentType]}: ${docNames}`);
      } else {
        addLog("response", `Retrieved documents from ${kbMap[agentType]}`);
      }

      const assistantMessage: Message = {
        role: "assistant",
        content: data.message,
        agent: data.agent,
        sources,
      };
      setMessages((prev) => [...prev, assistantMessage]);

      addLog("info", `Response generated (${data.message.length} chars)`);
      setTimeout(() => setWorkflowStep("complete"), 500);
    } catch (error) {
      console.error("Error:", error);
      const fallbackMessage =
        error instanceof TypeError ? getUnavailableBackendMessage() : "Sorry, there was an error processing your request.";
      addLog(
        "response",
        error instanceof Error ? `Request failed: ${error.message}` : "Request failed."
      );
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: error instanceof Error ? error.message || fallbackMessage : fallbackMessage },
      ]);
    } finally {
      setIsLoading(false);
      setTimeout(() => {
        setWorkflowStep("idle");
        setActiveAgent(null);
      }, 2000);
    }
  };

  // Strongly type the node parameter to avoid TS2367 with 'idle'
  const getNodeStatus = (node: NodeId): "idle" | "active" | "complete" => {
    if (workflowStep === "idle") return "idle";
    if (workflowStep === "complete") return "complete";

    // If we're not idle (handled above), the input node is complete
    if (node === "input" ) return "complete";

    // Orchestrator is active only during 'routing'
    if (node === "orchestrator" && workflowStep === "routing") return "active";

    // If we've moved past routing (and not idle/complete), orchestrator is complete
    if (node === "orchestrator" && workflowStep !== "routing") return "complete";
   
    // The agent node matching the current step is active
    if (node === workflowStep) return "active";

    // All other nodes are idle
    return "idle";

  };

  return (
    <div className="app">
      <header className="header">
        <div className="header-content">
          <div className="logo">
            <span className="logo-text">Zava</span>
          </div>
        </div>
      </header>

      <div className="main-layout">
        {/* Left Sidebar */}
        <aside className="sidebar">
          <div className="sidebar-section">
            <h3>Agents</h3>
            <div className="sidebar-items">
              {agents.map((agent) => (
                <div
                  key={agent.id}
                  className={`sidebar-item ${selectedAgent?.id === agent.id ? "selected" : ""}`}
                  onClick={() => handleAgentClick(agent)}
                >
                  <span>{agent.name}</span>
                </div>
              ))}
            </div>
          </div>
          <div className="sidebar-section">
            <h3>Knowledge Bases</h3>
            <div className="sidebar-items">
              {knowledgeBases.map((kb) => (
                <div
                  key={kb.id}
                  className={`sidebar-item ${selectedKB?.id === kb.id ? "selected" : ""}`}
                  onClick={() => handleKBClick(kb)}
                >
                  <span>{kb.id}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Details Panel */}
          {(selectedAgent || selectedKB) && (
            <div className="details-panel">
              <div className="details-header">
                <span className="details-title">{selectedAgent?.name || selectedKB?.name}</span>
                <button
                  className="details-close"
                  onClick={() => {
                    setSelectedAgent(null);
                    setSelectedKB(null);
                  }}
                >
                  ×
                </button>
              </div>
              <div className="details-content">
                <p className="details-description">
                  {selectedAgent?.description || selectedKB?.description}
                </p>

                <div className="details-section">
                  <span className="details-label">Model</span>
                  <span className="details-value">{selectedAgent?.model || selectedKB?.model}</span>
                </div>

                {selectedAgent && selectedAgent.connectedKB && (
                  <div className="details-section">
                    <span className="details-label">Connected KB</span>
                    <span className="details-badge">{selectedAgent.connectedKB}</span>
                  </div>
                )}

                {selectedKB && (
                  <div className="details-section">
                    <span className="details-label">Retrieval Mode</span>
                    <span className="details-value">{selectedKB.retrievalMode}</span>
                  </div>
                )}

                <div className="details-section">
                  <span className="details-label">Knowledge Sources</span>
                  <div className="details-sources">
                    {(selectedAgent?.knowledgeSources || selectedKB?.knowledgeSources || []).map(
                      (ks) => (
                        <span key={ks} className="details-source-tag">
                          {ks}
                        </span>
                      )
                    )}
                    {selectedAgent?.knowledgeSources?.length === 0 && !selectedKB && (
                      <span className="details-value">None (routing only)</span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </aside>

        {/* Workflow Canvas */}
        <main className="canvas">
          <div className="workflow-canvas">
            {/* Input Node */}
            <div className={`workflow-node input-node ${getNodeStatus("input")}`}>
              <div className="node-status"></div>
              <div className="node-content">
                <span className="node-title">User Input</span>
              </div>
              <div className="node-meta">Text query</div>
            </div>

            <div className="connector vertical"></div>

            {/* Orchestrator Node */}
            <div className={`workflow-node orchestrator-node ${getNodeStatus("orchestrator")}`}>
              <div className="node-status"></div>
              <div className="node-content">
                <span className="node-title">Orchestrator</span>
              </div>
              <div className="node-description">Routes to specialist agent</div>
              <div className="node-badge">gpt-4.1</div>
            </div>

            <div className="connector-branch">
              <div className="branch-line left"></div>
              <div className="branch-line center"></div>
              <div className="branch-line right"></div>
            </div>

            {/* Agent Nodes */}
            <div className="agent-row">
              <div className={`workflow-node agent-node hr ${getNodeStatus("hr")}`}>
                <div className="node-status"></div>
                <div className="node-content">
                  <span className="node-title">HR Agent</span>
                </div>
                <div className="node-kb">
                  <span className="kb-badge">kb1-hr</span>
                </div>
              </div>

              <div className={`workflow-node agent-node marketing ${getNodeStatus("marketing")}`}>
                <div className="node-status"></div>
                <div className="node-content">
                  <span className="node-title">Marketing Agent</span>
                </div>
                <div className="node-kb">
                  <span className="kb-badge">kb2-marketing</span>
                </div>
              </div>

              <div className={`workflow-node agent-node products ${getNodeStatus("products")}`}>
                <div className="node-status"></div>
                <div className="node-content">
                  <span className="node-title">Products Agent</span>
                </div>
                <div className="node-kb">
                  <span className="kb-badge">kb3-products</span>
                </div>
              </div>
            </div>

            <div className="connector-merge">
              <div className="merge-line left"></div>
              <div className="merge-line center"></div>
              <div className="merge-line right"></div>
            </div>

            {/* Output Node */}
            <div className={`workflow-node output-node ${workflowStep === "complete" ? "complete" : "idle"}`}>
              <div className="node-status"></div>
              <div className="node-content">
                <span className="node-title">Response</span>
              </div>
              <div className="node-meta">Grounded answer</div>
            </div>
          </div>

          {/* Trace Logs Panel */}
          <div className="trace-panel">
            <div className="trace-header">
              <span className="trace-title">Execution Trace</span>
              {traceLogs.length > 0 && (
                <button className="trace-clear" onClick={() => setTraceLogs([])}>
                  Clear
                </button>
              )}
            </div>
            <div className="trace-logs">
              {traceLogs.length === 0 ? (
                <div className="trace-empty">Waiting for query execution...</div>
              ) : (
                traceLogs.map((log, i) => (
                  <div key={i} className={`trace-log ${log.type}`}>
                    <span className="trace-time">{log.timestamp}</span>
                    <span className={`trace-type ${log.type}`}>
                      {log.type === "info"
                        ? "INFO"
                        : log.type === "route"
                        ? "ROUTE"
                        : log.type === "query"
                        ? "QUERY"
                        : "RESP"}
                    </span>
                    <span className="trace-msg">{log.message}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </main>

        {/* Chat Panel */}
        <aside className="chat-panel">
          <div className="chat-header">
            <h2>Chat</h2>
            <div className="chat-status">
              {isLoading && <span className="status-dot pulse"></span>}
              <span>{isLoading ? "Processing..." : "Ready"}</span>
            </div>
          </div>

          <div className="quick-actions">
            {predefinedQuestions.map((q, i) => (
              <button
                key={i}
                className="quick-action-btn"
                onClick={() => sendMessage(q.text)}
                disabled={isLoading}
              >
                {q.text}
              </button>
            ))}
          </div>

          <div className="messages">
            {messages.length === 0 && (
              <div className="empty-state">
                <div className="empty-text">Start a conversation</div>
                <div className="empty-subtext">Ask a question or click a quick action above</div>
              </div>
            )}
            {messages.map((msg, i) => (
              <div key={i} className={`message ${msg.role}`}>
                {msg.agent && (
                  <div className="message-header">
                    <span className="agent-icon">{sourceLogos[msg.agent] || "🤖"}</span>
                    <span className="agent-name">{msg.agent}</span>
                  </div>
                )}
                <div
                  className="message-content"
                  dangerouslySetInnerHTML={{ __html: formatMarkdown(msg.content) }}
                />
                {msg.agent && (
                  <div className="message-sources">
                    <span className="source-label">Sources:</span>
                    <div className="source-list">
                      {msg.sources && msg.sources.length > 0 ? (
                        msg.sources.map((src, idx) => {
                          const isExpanded = expandedSources[getSourceTileKey(i, idx)] ?? false;

                          return (
                          <div key={idx} className={`source-doc ${isExpanded ? "expanded" : "collapsed"}`}>
                            <div className="source-doc-title-row">
                              <div className="source-doc-title-block">
                                <span className="source-doc-title">{formatSourceTitle(src)}</span>
                                {shouldShowSourceKb(src) && <span className="source-doc-kb">{getKbDisplayName(src)}</span>}
                              </div>
                              <button
                                type="button"
                                className="source-doc-toggle"
                                onClick={() => toggleSourceTile(i, idx)}
                              >
                                {isExpanded ? "Hide details" : "Show details"}
                              </button>
                            </div>
                            {!isExpanded && (
                              <div className="source-doc-preview">
                                {[src.sourceLabel && `Source: ${src.sourceLabel}`, src.indexName && `Index: ${src.indexName}`]
                                  .filter(Boolean)
                                  .join(" • ")}
                              </div>
                            )}
                            {isExpanded && (
                              <>
                                {src.sourceSummary && <div className="source-doc-summary">{src.sourceSummary}</div>}
                                {src.snippet && <div className="source-doc-snippet">{src.snippet}</div>}
                                <div className="source-doc-meta">
                                  {formatSourceDetails(src).map((detail) => (
                                    <span key={detail} className="source-doc-detail">{detail}</span>
                                  ))}
                                </div>
                              </>
                            )}
                          </div>
                        );
                        })
                      ) : (
                        <span className="source-name">
                          {msg.agent.replace("-agent", "") === "hr"
                            ? "kb1-hr"
                            : msg.agent.replace("-agent", "") === "marketing"
                            ? "kb2-marketing"
                            : "kb3-products"}
                        </span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ))}
            {isLoading && (
              <div className="message assistant loading">
                <div className="loading-indicator">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
                <span className="loading-text">
                  {workflowStep === "routing" ? "Routing query..." : `${activeAgent} processing...`}
                </span>
              </div>
            )}
          </div>

          <div className="input-area">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={(e) => e.key === "Enter" && sendMessage()}
              placeholder="Ask a question..."
              disabled={isLoading}
            />
            <button onClick={() => sendMessage()} disabled={isLoading || !input.trim()}>
              Send
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}

export default App;
