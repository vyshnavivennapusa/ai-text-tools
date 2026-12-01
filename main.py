import os
from typing import Literal
import json


import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

load_dotenv(override=True)

app = FastAPI(title="AI Text Tools API")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-20b"


# ---------- Models ----------

class Message(BaseModel):
    role: str
    content: str


class ChatSettings(BaseModel):
    temperature: float = Field(default=1.0, ge=0, le=2)
    max_tokens: int = Field(default=1500, ge=1, le=4000)


class ChatRequest(BaseModel):
    messages: list[Message]
    settings: ChatSettings = ChatSettings()


class ChatResponse(BaseModel):
    reply: str


class ExtractRequest(BaseModel):
    text: str = Field(min_length=5)


class Classification(BaseModel):
    category: Literal["billing", "delivery", "product", "other"]
    urgency: Literal["low", "medium", "high"]


# ---------- Helper: one place that talks to Groq ----------

def call_groq(messages, max_tokens=1500, temperature=1.0, json_mode=False):
    api_key = os.getenv("GROQ_API_KEY")
    if api_key is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not found")

    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    r = requests.post(GROQ_URL, headers=headers, json=body, timeout=30)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=r.text)

    return r.json()["choices"][0]["message"]["content"]


# ---------- Classifier with one repair attempt ----------

SYSTEM_PROMPT = (
    "You classify customer messages. Reply with JSON only, using exactly these keys: "
    "category (one of: billing, delivery, product, other) and "
    "urgency (one of: low, medium, high)."
)


def classify(text):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    answer = call_groq(messages, json_mode=True)

    try:
        return Classification.model_validate_json(answer)
    except ValidationError as e:
        print("First answer was invalid, repairing once:", e.error_count(), "error(s)")

        messages.append({"role": "assistant", "content": answer})
        messages.append({
            "role": "user",
            "content": f"That answer was invalid: {e}. Reply again with corrected JSON only, using exactly the allowed values.",
        })
        answer = call_groq(messages, json_mode=True)

        try:
            return Classification.model_validate_json(answer)
        except ValidationError:
            raise HTTPException(
                status_code=502,
                detail="Model returned an invalid answer after one repair",
            )

# ---------- Tools ----------

class AskRequest(BaseModel):
    question: str = Field(min_length=3)


class AskResponse(BaseModel):
    answer: str
    tool_used: str | None = None


def multiply(a, b):
    return a * b


def add(a, b):
    return a + b


# The real functions, looked up by name
TOOL_FUNCTIONS = {"multiply": multiply, "add": add}


def number_tool(name, description):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "The first number"},
                    "b": {"type": "number", "description": "The second number"},
                },
                "required": ["a", "b"],
            },
        },
    }


# The menu sent to the model
TOOLS = [
    number_tool("multiply", "Multiplies two numbers"),
    number_tool("add", "Adds two numbers"),
]


def call_groq_message(messages, tools=None):
    api_key = os.getenv("GROQ_API_KEY")
    if api_key is None:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not found")

    body = {"model": MODEL, "messages": messages, "max_tokens": 1500}
    if tools:
        body["tools"] = tools

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    r = requests.post(GROQ_URL, headers=headers, json=body, timeout=30)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=r.text)

    return r.json()["choices"][0]["message"]
# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    reply = call_groq(
        [m.model_dump() for m in request.messages],
        max_tokens=request.settings.max_tokens,
        temperature=request.settings.temperature,
    )
    return ChatResponse(reply=reply)


@app.post("/extract", response_model=Classification)
def extract(request: ExtractRequest):
    return classify(request.text)
@app.post("/ask-with-tools", response_model=AskResponse)
def ask_with_tools(request: AskRequest):
    messages = [
        {"role": "system", "content": "Use the tools for arithmetic. Answer in one short sentence."},
        {"role": "user", "content": request.question},
    ]

    # Trip 1: send the question and the tools menu
    message = call_groq_message(messages, tools=TOOLS)

    # No tool needed: the model answered directly
    if "tool_calls" not in message:
        return AskResponse(answer=message.get("content") or "")

    # The model asked for a tool: read which one and with what inputs
    tool_call = message["tool_calls"][0]
    name = tool_call["function"]["name"]

    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        raise HTTPException(status_code=502, detail=f"Model asked for unknown tool: {name}")

    try:
        args = json.loads(tool_call["function"]["arguments"])
        result = func(**args)
    except (json.JSONDecodeError, TypeError):
        raise HTTPException(status_code=502, detail="Model sent bad tool arguments")

    # Trip 2: send the result back so the model can write the final answer
    messages.append({"role": "assistant", "tool_calls": message["tool_calls"]})
    messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": str(result)})
    final = call_groq_message(messages, tools=TOOLS)

    return AskResponse(answer=final.get("content") or "", tool_used=name)