"""Read-only TaskMarket discovery with an Agno agent.

Prerequisite:
    npm install -g @lucid-agents/taskmarket@latest

The toolkit below exposes browse, get, and track operations only. It cannot
create a task or spend funds because ``enable_create_task`` remains disabled.
"""

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno.tools.taskmarket import TaskMarketTools


taskmarket = TaskMarketTools(
    enable_create_task=False,
    enable_browse_tasks=True,
    enable_get_task=True,
    enable_track_task=True,
)

agent = Agent(
    model=OpenAIResponses(id="gpt-5.5"),
    tools=[taskmarket],
    instructions=[
        "Use TaskMarket only to discover work or inspect task and submission status.",
        "Do not claim that a submission is accepted or paid unless the returned task data proves it.",
    ],
    markdown=True,
)

if __name__ == "__main__":
    agent.print_response(
        "Browse up to five open TaskMarket bounties tagged python and summarize reward, deadline, and requirements.",
        stream=True,
    )
