from flask import Flask, request, jsonify
from dotenv import load_dotenv
from typing import TypedDict
from typing_extensions import Literal
from pydantic import BaseModel, Field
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


# Structured output for Decision Agent
class ReviewResult(BaseModel):
    mark: int = Field(description="Score between 0 and 100")
    suggestions: str = Field(description="Suggestions to improve the meeting brief")


review_llm = llm.with_structured_output(ReviewResult)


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
    retry_count: int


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

    Previous improvement suggestions:
    {state["suggestions"]}

    Identify:
    1. Potential business challenges
    2. How the product can help
    3. Possible business opportunities
    4. Information gaps

    If improvement suggestions are provided, use them
    to improve your previous analysis.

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


# Agent 4: Decision Making Agent
def decision_maker(state: DealPrepState):

    response = review_llm.invoke(f"""
    You are a Sales Meeting Quality Evaluator.

    Evaluate the meeting brief based on how relevant,
    useful and personalized it is for the target company.

    Company: {state["company"]}
    Product: {state["product"]}
    Meeting Purpose: {state["purpose"]}
    Attendee: {state["attendee"]}

    Company Research:
    {state["research"]}

    Business Analysis:
    {state["analysis"]}

    Generated Meeting Brief:
    {state["meeting_brief"]}

    Evaluate based on:
    1. Company relevance
    2. Product alignment
    3. Quality of discovery questions
    4. Meeting agenda
    5. Objection handling
    6. Overall usefulness

    Give a score between 0 and 100.

    Also provide specific suggestions to improve
    the business analysis and meeting brief.

    Be strict and objective.
    """)

    return {
        "mark": response.mark,
        "suggestions": response.suggestions,
        "retry_count": state["retry_count"] + 1
    }


# Conditional Routing
def condition(state: DealPrepState) -> Literal["revise", "end"]:

    if state["mark"] > 70:
        return "end"

    if state["retry_count"] >= 3:
        return "end"

    return "revise"


# Build LangGraph
graph = StateGraph(DealPrepState)

graph.add_node("research", company_research)
graph.add_node("analysis", business_analysis)
graph.add_node("meeting", meeting_preparation)
graph.add_node("decision", decision_maker)

graph.set_entry_point("research")

graph.add_edge("research", "analysis")
graph.add_edge("analysis", "meeting")
graph.add_edge("meeting", "decision")

graph.add_conditional_edges(
    "decision",
    condition,
    {
        "revise": "analysis",
        "end": END
    }
)

dealprep = graph.compile()


# Flask API
@app.route("/generate", methods=["POST"])
def generate():

    data = request.json or {}

    initial_state = {
        "company": data.get("company", ""),
        "product": data.get("product", ""),
        "purpose": data.get("purpose", ""),
        "attendee": data.get("attendee", ""),
        "research": "",
        "analysis": "",
        "meeting_brief": "",
        "mark": 0,
        "suggestions": "",
        "retry_count": 0
    }

    result = dealprep.invoke(initial_state)

    return jsonify({
        "research": result["research"],
        "analysis": result["analysis"],
        "meeting_brief": result["meeting_brief"],
        "mark": result["mark"],
        "suggestions": result["suggestions"],
        "total_evaluations": result["retry_count"]
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)