from flask import Flask, request, jsonify
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import TavilySearchTool
import os

load_dotenv()

app = Flask(__name__)

# LLM configuration
llm = LLM(
    model="groq/llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.2
)

# Web search tool
search_tool = TavilySearchTool(
    api_key=os.getenv("TAVILY_API_KEY")
)

# def add(a,b):
#     c=a+b
#     return c

@app.route("/generate", methods=["POST"])
def generate():

    data = request.json

    company = data.get("company")
    product = data.get("product")
    purpose = data.get("purpose")
    attendee = data.get("attendee")

    # Agent 1: Company Research
    research_agent = Agent(
        role="Company Research Analyst",
        goal="Research companies and collect useful business intelligence",
        backstory="You are an expert business research analyst.",
        tools=[search_tool],
        llm=llm,
        verbose=True
    )

    # Agent 2: Business Analysis
    analysis_agent = Agent(
        role="Business Analyst",
        goal="Identify potential business challenges and product opportunities",
        backstory="You analyze company information and connect business needs with product capabilities.",
        llm=llm,
        verbose=True
    )

    # Agent 3: Meeting Preparation
    meeting_agent = Agent(
        role="Sales Meeting Preparation Specialist",
        goal="Prepare a complete and useful sales meeting brief",
        backstory="You help sales teams prepare for professional client meetings.",
        llm=llm,
        verbose=True
    )

    # Task 1: Research the company
    research_task = Task(
        description="""
        Research the company: {company}

        Find:
        1. Company overview
        2. Industry and business activities
        3. Recent developments and news
        4. Relevant business priorities

        Use web search and include source URLs.
        Do not invent information.
        """,
        expected_output="A company research report with findings and source URLs.",
        agent=research_agent
    )

    # Task 2: Analyze business opportunities
    analysis_task = Task(
        description="""
        Analyze the company research.

        The product being offered is: {product}

        Identify:
        1. Potential business challenges
        2. How the product may help
        3. Possible business opportunities
        4. Information that is still unknown

        Clearly distinguish verified facts from assumptions.
        """,
        expected_output="A business analysis report connecting potential needs with product capabilities.",
        agent=analysis_agent,
        context=[research_task]
    )

    # Task 3: Prepare the meeting
    meeting_task = Task(
        description="""
        Prepare a sales meeting brief using the research and analysis.

        Company: {company}
        Product: {product}
        Meeting purpose: {purpose}
        Attendee: {attendee}

        Include:
        1. Meeting objective
        2. A 30-minute meeting agenda
        3. Five discovery questions
        4. Three possible objections and responses
        5. Recommended sales approach
        6. A professional follow-up email

        Keep the output clear and practical.
        Do not present assumptions as confirmed company facts.
        """,
        expected_output="A complete sales meeting preparation report.",
        agent=meeting_agent,
        context=[research_task, analysis_task]
    )

    # Execute agents sequentially
    crew = Crew(
        agents=[research_agent, analysis_agent, meeting_agent],
        tasks=[research_task, analysis_task, meeting_task],
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff(inputs={
        "company": company,
        "product": product,
        "purpose": purpose,
        "attendee": attendee
    })

    return jsonify({"result": str(result)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)