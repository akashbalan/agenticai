from flask import Flask, request, jsonify
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_community.tools.tavily_search import TavilySearchResults
import os

load_dotenv()

app = Flask(__name__)

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    api_key=os.getenv("GROQ_API_KEY")
)

# Tavily Search
search_tool = TavilySearchResults(
    max_results=5,
    tavily_api_key=os.getenv("TAVILY_API_KEY")
)


# Shared State
class DealPrepState(TypedDict):
    company: str
    product: str
    purpose: str
    attendee: str
    research: str
    analysis: str
    meeting_brief: str
    mark: int
    suggestions: str


# Agent 1: Company Research
def company_research(state: DealPrepState):

    company = state["company"]

    search_results = search_tool.invoke(
        f"{company} company overview business activities recent news"
    )

    response = llm.invoke(f"""
    You are a Company Research Agent.

    Research the following company using these search results.

    Company: {company}

    Search Results:
    {search_results}

    Provide:
    1. Company overview
    2. Industry and business activities
    3. Recent developments
    4. Relevant business priorities

    Include source URLs where available.
    Do not invent facts.
    """)

    return {"research": response.content}


# Agent 2: Business Analysis
def business_analysis(state: DealPrepState):

    response = llm.invoke(f"""
    You are a Business Analysis Agent.

    Company: {state["company"]}

    Product:
    {state["product"]}

    Company Research:
    {state["research"]}

    suggestions given:
    {state["suggestions"]}

    Identify:
    1. Potential business challenges
    2. How the product can help
    3. Possible business opportunities
    4. Information gaps

    Clearly distinguish verified facts from assumptions.
    """)

    return {"analysis": response.content}


# Agent 3: Meeting Preparation
def meeting_preparation(state: DealPrepState):

    response = llm.invoke(f"""
    You are a Sales Meeting Preparation Agent.

    Company: {state["company"]}
    Product: {state["product"]}
    Meeting Purpose: {state["purpose"]}
    Meeting Attendee: {state["attendee"]}

    Company Research:
    {state["research"]}

    Business Analysis:
    {state["analysis"]}

    Prepare:

    1. Meeting objective
    2. 30-minute meeting agenda
    3. Five discovery questions
    4. Three possible objections and responses
    5. Recommended sales approach
    6. Professional follow-up email

    Keep the output clear and practical.
    Do not present assumptions as confirmed facts.
    """)

    return {"meeting_brief": response.content}

# Agent 4: decision Preparation
def decision_maker(state: DealPrepState):

    response = llm.invoke(f"""
    You are a final decision maker.

    Company: {state["company"]}
    Product: {state["product"]}
    Meeting Purpose: {state["purpose"]}
    Meeting Attendee: {state["attendee"]}

    Company Research:
    {state["research"]}

    Business Analysis:
    {state["analysis"]}

    Meeting brief:
    {state["meeting_brief"]}
    Prepare:

    1. give marks out of 100 for meeting brief generated for this company and our product
    2.ans give suggestions for improvement of meeting brief also 
      

    Keep the output clear and practical.
    Do not present assumptions as confirmed facts.
    """)

    return {"suggestions": response.content , "marks":response.content}

def condition():
    s=DealPrepState
    mark=s["mark"]
    if mark > 70 :
        return True
    else:
        return False

# Build LangGraph
graph = StateGraph(DealPrepState)

graph.add_node("research", company_research)
graph.add_node("analysis", business_analysis)
graph.add_node("meeting", meeting_preparation)
graph.add_node("decision", decision_maker)

graph.set_entry_point("research")

graph.add_edge("research", "analysis")
graph.add_edge("analysis", "meeting")
graph.add_edge("meeting", "Decision")
graph.conditional_edge("decision",END,"analysis",condition)

dealprep = graph.compile()


# Flask API
@app.route("/generate", methods=["POST"])
def generate():

    data = request.json

    initial_state = {
        "company": data.get("company", ""),
        "product": data.get("product", ""),
        "purpose": data.get("purpose", ""),
        "attendee": data.get("attendee", ""),
        "research": "",
        "analysis": "",
        "meeting_brief": "",
        "mark": None,
        "suggestions": ""

    }

    result = dealprep.invoke(initial_state)

    return jsonify({
        "research": result["research"],
        "analysis": result["analysis"],
        "meeting_brief": result["meeting_brief"]
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)