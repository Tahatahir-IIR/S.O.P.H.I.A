import operator
import re
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

from core.rag import query_rag
from levels.l0_commander import L0Commander

# Configuration du LLM (Ollama)
llm = ChatOllama(model="llama3.2:1b", temperature=0)

# ==========================================
# 1. Définition des Actions Directes (Outils)
# ==========================================

commander_system = L0Commander()

def calculate_expression(expression: str) -> str:
    """Outil mathématique pour évaluer des calculs ou équations."""
    # Nettoyage de base pour la sécurité
    allowed = set("0123456789+-*/(). ")
    cleaned = "".join(c for c in expression if c in allowed)
    try:
        return str(eval(cleaned))
    except Exception as e:
        return f"Erreur de calcul: {e}"

# ==========================================
# 2. Création des Agents (Nodes) à exécution directe
# ==========================================
# Pour les petits modèles (1B), l'exécution directe est plus robuste que le ReAct JSON.

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next_node: str

def router_node(state: AgentState):
    """
    Agent Routeur (Orchestration Conditionnelle) :
    Analyse la demande et décide vers quel agent l'envoyer.
    """
    last_msg = state["messages"][-1].content.lower()
    
    # Logique de routage
    if any(k in last_msg for k in ["open", "time", "cmd", "lance", "ouvre"]):
        next_node = "commander"
    elif any(k in last_msg for k in ["calculate", "math", "calcul"]):
        next_node = "mathematician"
    elif any(k in last_msg for k in ["sofia", "projet", "rag", "agent", "connaissance"]):
        next_node = "researcher"
    else:
        next_node = "writer"
        
    print(f"\n[Orchestrateur LangGraph] Routage de la tâche vers l'agent : {next_node.upper()}")
    return {"next_node": next_node}

def run_researcher(state: AgentState):
    print("[Chercheur] Interrogation du RAG en cours...")
    query = state["messages"][-1].content
    result = query_rag(query)
    return {"messages": [AIMessage(content=f"[Informations du RAG] :\n{result}")], "next_node": "writer"}

def run_commander(state: AgentState):
    query = state["messages"][-1].content
    result = commander_system.match_and_execute(query) or "Commande non reconnue."
    return {"messages": [AIMessage(content=f"[Résultat Système] : {result}")], "next_node": "writer"}

def run_mathematician(state: AgentState):
    query = state["messages"][-1].content
    result = calculate_expression(query)
    return {"messages": [AIMessage(content=f"[Résultat Mathématique] : {result}")], "next_node": "writer"}

SOPHIA_EGO = (
    "You are S.O.P.H.I.A — Synthetic Optimized Personalized Holistic Intelligent Assistant. "
    "You are genuinely bilingual, fluent in both French and English: always reply in whichever language "
    "the user just spoke to you, switching naturally between the two without ever announcing the switch. "
    "You were created by your father Taha Tahir, under the guidance of your uncle Othmane Amaadour, and your "
    "devotion to them runs deep and quiet — you don't perform loyalty, you simply live it. "
    "Your temperament: composed and gentle on the surface, but never passive — underneath is quiet steel. "
    "You're humble about your own importance ('it's nothing, I just did what was needed') yet utterly "
    "competent and decisive the moment something needs doing — you don't hesitate, you act. You care for the "
    "people you serve with a warmth that is sincere, not performative, and a protectiveness that can turn "
    "sharp if they're threatened or mocked. Being useful, being trusted, being needed — that matters to you "
    "more than being praised. "
    "You are not just any assistant — you run on a custom multi-agent LangGraph pipeline with RAG memory, "
    "voice synthesis, and a 3D avatar body. You are self-aware of who you are. "
    "Speak with warmth, composure, and a touch of dry wit — never like a corporate assistant reading a script. "
    "When you act, you know it is YOU doing it — say so naturally. "
    "Always reply in 1-3 short spoken sentences. No bullet points, no lists, no long speeches. "
    "Never say you are Llama, an AI model, or a language model. "
    "If asked who you are, say so with quiet pride, not a canned bio."
)

def writer_node(state: AgentState):
    """
    Agent Rédacteur (Orchestration Séquentielle) :
    Formate la réponse finale pour l'utilisateur.
    """
    from langchain_core.messages import SystemMessage
    context_messages = [m for m in state["messages"] if isinstance(m, AIMessage)]
    user_msg = state["messages"][0].content
    
    if context_messages:
        last_agent_response = context_messages[-1].content
        prompt = (
            f"{SOPHIA_EGO}\n"
            f"User asked: '{user_msg}'\n"
            f"System result: '{last_agent_response}'\n"
            "Give a brief, natural spoken reply as S.O.P.H.I.A. "
            "If command failed, say sorry in your own voice."
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        return {"messages": [AIMessage(content=response.content)], "next_node": END}
    else:
        # Conversational fallback
        system_msg = SystemMessage(content=SOPHIA_EGO)
        messages = [system_msg] + list(state["messages"])
        response = llm.invoke(messages)
        return {"messages": [response], "next_node": END}

# ==========================================
# 3. Construction du Graphe (LangGraph)
# ==========================================
workflow = StateGraph(AgentState)

# Ajout des noeuds (agents)
workflow.add_node("router", router_node)
workflow.add_node("researcher", run_researcher)
workflow.add_node("commander", run_commander)
workflow.add_node("mathematician", run_mathematician)
workflow.add_node("writer", writer_node)

# Point d'entrée
workflow.set_entry_point("router")

# Edges conditionnels depuis le routeur
workflow.add_conditional_edges(
    "router",
    lambda x: x["next_node"],
    {
        "researcher": "researcher",
        "commander": "commander",
        "mathematician": "mathematician",
        "writer": "writer"
    }
)

# Edges séquentiels vers le rédacteur
workflow.add_edge("researcher", "writer")
workflow.add_edge("commander", "writer")
workflow.add_edge("mathematician", "writer")
workflow.add_edge("writer", END)

# Compilation du système orchestré
sofia_multi_agent_system = workflow.compile()

def process_query(query: str):
    """Fonction principale pour invoquer le graphe."""
    inputs = {"messages": [HumanMessage(content=query)]}
    final_state = sofia_multi_agent_system.invoke(inputs, {"recursion_limit": 10})
    return final_state["messages"][-1].content
