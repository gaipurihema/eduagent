from datetime import datetime
from fastapi import FastAPI
from langgraph.types import Command

from backend.agent import build_agent
from backend.schemas import ChatRequest, ReviewRequest, AgentResponse

app = FastAPI(title="EduAgent API")

def format_response(thread_id: str, result: dict, state) -> AgentResponse:
    last_message = result["messages"][-1].content
    if state.next:
        # Extract pending tool call waiting for student approval
        pending = state.tasks[0].interrupts[0].value if state.tasks else {}
        return AgentResponse(
            thread_id=thread_id,
            status="interrupted",
            response="Action requires your approval before proceeding.",
            pending_action=pending,
        )
    return AgentResponse(
        thread_id=thread_id,
        status="completed",
        response=last_message,
    )

@app.post("/chat", response_model=AgentResponse)
async def chat(request: ChatRequest):
    agent = build_agent(current_datetime=datetime.now().strftime("%Y-%m-%d %H:%M"))
    config = {"configurable": {"thread_id": request.thread_id}}
    
    result = agent.invoke(
        {"messages": [{"role": "user", "content": request.message}]},
        config=config,
    )
    return format_response(request.thread_id, result, agent.get_state(config))

@app.post("/review", response_model=AgentResponse)
async def review(request: ReviewRequest):
    agent = build_agent(current_datetime=datetime.now().strftime("%Y-%m-%d %H:%M"))
    config = {"configurable": {"thread_id": request.thread_id}}
    
    if request.decision == "approve":
        command = Command(resume={"decisions": [{"type": "approve"}]})
    elif request.decision == "edit":
        command = Command(
            resume={"decisions": [{"type": "edit", "edited_action": request.edited_action}]}
        )
    else:
        command = Command(
            resume={"decisions": [{"type": "reject", "message": request.message or "Rejected by student"}]}
        )

    result = agent.invoke(command, config=config)
    return format_response(request.thread_id, result, agent.get_state(config))