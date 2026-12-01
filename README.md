# AI Text Tools API
![API docs](docs.png)

A small FastAPI service with three LLM-powered endpoints, built with the Groq API.

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /chat` | Chatbot. Send a list of messages, get a reply |
| `POST /extract` | Classifies a customer message into a category and urgency, returning validated JSON. If the model's first answer is invalid, it asks once more with the error |
| `POST /ask-with-tools` | Tool calling. The model can ask the server to run `multiply` or `add`, then writes the final answer |

## How it works

- Request bodies are validated with Pydantic, and bad input gets a `422`.
- `/extract` limits answers with `Literal` types and checks the model's JSON with `model_validate_json`.
- If the LLM service fails or returns an unusable answer, the API returns a `502`.
- The API key stays on the server in a `.env` file and is never exposed to callers.

## Run it

1. Install the packages:

   ```
   pip install -r requirements.txt
   ```

2. Create a `.env` file (see `.env.example`) with your own key:

   ```
   GROQ_API_KEY=your-key-here
   ```

3. Start the server:

   ```
   uvicorn main:app --reload
   ```

4. Open `http://127.0.0.1:8000/docs` to try the endpoints.

## Example

Request to `POST /extract`:

```json
{"text": "I was charged twice for the same subscription"}
```

Response:

```json
{"category": "billing", "urgency": "medium"}
```

## Limitations

- The tool-calling endpoint handles one tool call per question.
- Calls to the LLM are synchronous (`requests`).
- No automated tests yet.
