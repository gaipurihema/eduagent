from pydantic import BaseModel
from typing import Optional, Dict, Any, Literal

class ChatRequest(BaseModel):
    thread_id: str
    message: str

class ReviewRequest(BaseModel):
    thread_id: str
    decision: Literal["approve", "edit", "reject"]
    edited_action: Optional[Dict[str, Any]] = None
    message: Optional[str] = None

class AgentResponse(BaseModel):
    thread_id: str
    status: Literal["completed", "interrupted"]
    response: str
    pending_action: Optional[Dict[str, Any]] = None