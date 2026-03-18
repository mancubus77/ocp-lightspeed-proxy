#!/usr/bin/env python3
"""
LiteLLM Proxy Server with OpenAI-compatible API using Gemini as backend
"""

import os
from typing import Optional, List, Dict
from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import litellm
from litellm import completion
import json
import time

# Load environment variables
load_dotenv()

# Configure LiteLLM
litellm.drop_params = True
litellm.set_verbose = os.getenv("LITELLM_VERBOSE", "false").lower() == "true"
# Ensure OpenAI-compatible response format
litellm.suppress_debug_info = True
# CRITICAL: Force OpenAI-compatible response format
# This tells LiteLLM to return responses in OpenAI format, not provider-specific format
litellm.set_verbose = False  # Disable verbose to reduce noise, but keep essential logging
# Use return_type to ensure we get dict responses that we can modify

# Default model configuration
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gemini-2.5-pro")

# Initialize FastAPI app
app = FastAPI(
    title="LiteLLM Proxy - OpenAI Compatible API with Gemini Backend",
    description="OpenAI-compatible API proxy that routes requests to Google Gemini",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Pydantic models for request/response
class Message(BaseModel):
    model_config = {"extra": "allow"}  # Pydantic v2 syntax
    
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "allow"}  # Allow additional fields from clients
    
    model: Optional[str] = Field(default=None)
    messages: List[Message]
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: Optional[bool] = False
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    n: Optional[int] = Field(default=1, ge=1)
    stop: Optional[List[str]] = None
    presence_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str


class ModelsResponse(BaseModel):
    object: str = "list"
    data: List[ModelInfo]


def convert_messages(messages: List[Message]) -> List[Dict[str, str]]:
    """Convert request messages to LiteLLM format"""
    return [{"role": msg.role, "content": msg.content} for msg in messages]


def normalize_tool_calls(tool_calls: List[Dict]) -> List[Dict]:
    """
    Normalize tool_calls to OpenAI format.
    Ensures all tool calls have the required OpenAI structure:
    {
        "id": "call_...",
        "type": "function",
        "function": {
            "name": "...",
            "arguments": "{...}"
        }
    }
    Handles both OpenAI format and Gemini/other provider formats.
    """
    if not tool_calls:
        return tool_calls
    
    normalized = []
    for idx, call in enumerate(tool_calls):
        # If already in OpenAI format, ensure all fields are present
        if isinstance(call, dict):
            # Generate a unique ID if not present
            call_id = call.get("id")
            if not call_id:
                # Try to extract from various possible fields
                call_id = call.get("call_id") or call.get("id") or f"call_{int(time.time() * 1000)}_{idx}"
            
            normalized_call = {
                "id": call_id,
                "type": call.get("type", "function"),
                "function": {}
            }
            
            # Handle function field - could be nested or flat
            if "function" in call and isinstance(call["function"], dict):
                func = call["function"]
                func_name = func.get("name", "")
                func_args = func.get("arguments", "")
                
                # If arguments is a dict, convert to JSON string (OpenAI format)
                if isinstance(func_args, dict):
                    func_args = json.dumps(func_args)
                elif not isinstance(func_args, str):
                    func_args = str(func_args) if func_args is not None else "{}"
                
                normalized_call["function"] = {
                    "name": func_name,
                    "arguments": func_args
                }
            elif "name" in call:
                # Handle flat structure (some providers use this)
                func_args = call.get("arguments", call.get("args", ""))
                if isinstance(func_args, dict):
                    func_args = json.dumps(func_args)
                elif not isinstance(func_args, str):
                    func_args = str(func_args) if func_args is not None else "{}"
                
                normalized_call["function"] = {
                    "name": call.get("name", ""),
                    "arguments": func_args
                }
            else:
                # Fallback - preserve what we can
                func_name = call.get("function_name", call.get("name", ""))
                func_args = call.get("arguments", call.get("args", ""))
                if isinstance(func_args, dict):
                    func_args = json.dumps(func_args)
                elif not isinstance(func_args, str):
                    func_args = str(func_args) if func_args is not None else "{}"
                
                normalized_call["function"] = {
                    "name": func_name,
                    "arguments": func_args
                }
            
            normalized.append(normalized_call)
        else:
            # If not a dict, skip it
            continue
    
    return normalized


def normalize_openai_response(response_dict: Dict) -> Dict:
    """
    Normalize LiteLLM response to strict OpenAI format.
    LiteLLM should already return OpenAI-compatible format, but we ensure:
    1. function_calls -> tool_calls conversion (for Gemini)
    2. Tool calls have proper structure
    3. finish_reason is correct
    """
    if not isinstance(response_dict, dict):
        return response_dict
    
    # Normalize choices array
    if "choices" in response_dict and isinstance(response_dict["choices"], list):
        for choice in response_dict["choices"]:
            if not isinstance(choice, dict) or "message" not in choice:
                continue
                
            message = choice["message"]
            
            # CRITICAL: Convert Gemini's function_calls to OpenAI's tool_calls
            # This is the main conversion needed for Gemini backend
            if "function_calls" in message:
                function_calls = message["function_calls"]
                if isinstance(function_calls, list) and len(function_calls) > 0:
                    # Convert to OpenAI tool_calls format
                    message["tool_calls"] = normalize_tool_calls(function_calls)
                # Remove function_calls to avoid confusion
                if "function_calls" in message:
                    del message["function_calls"]
            
            # Ensure tool_calls have proper structure (if present)
            if "tool_calls" in message and message["tool_calls"]:
                # Verify and fix structure if needed
                tool_calls = message["tool_calls"]
                if isinstance(tool_calls, list):
                    # Check if any tool call is malformed
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            # Need to normalize
                            message["tool_calls"] = normalize_tool_calls(tool_calls)
                            break
                        # Check required fields
                        if "id" not in tc or "type" not in tc or "function" not in tc:
                            message["tool_calls"] = normalize_tool_calls(tool_calls)
                            break
                        func = tc.get("function", {})
                        if not isinstance(func, dict) or "name" not in func or "arguments" not in func:
                            message["tool_calls"] = normalize_tool_calls(tool_calls)
                            break
                
                # Set finish_reason correctly
                if "finish_reason" not in choice:
                    choice["finish_reason"] = "tool_calls"
                elif choice.get("finish_reason") != "tool_calls":
                    # If we have tool_calls, finish_reason should be tool_calls
                    choice["finish_reason"] = "tool_calls"
    
    return response_dict


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "LiteLLM Proxy Server - OpenAI Compatible API with Gemini Backend",
        "status": "running",
        "endpoints": [
            "/v1/chat/completions",
            "/v1/models",
            "/health"
        ]
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy", "backend": "gemini"}


@app.get("/v1/models")
async def list_models():
    """List available Gemini models"""
    # Return static list of common Gemini models for compatibility
    timestamp = int(time.time())
    
    common_models = [
        "gemini-2.5-pro",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-2.0-flash-exp",
        "gemini-pro-latest",
        "gemini-flash-latest",
        "gemini-3-flash-preview",
        "gemini-3-pro-preview"
    ]
    
    models_data = [
        {
            "id": model_id,
            "object": "model",
            "created": timestamp,
            "owned_by": "google-gemini"
        }
        for model_id in common_models
    ]
    
    return {"object": "list", "data": models_data}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    OpenAI-compatible chat completions endpoint
    Routes requests to Gemini backend via LiteLLM
    """
    try:
        # Parse request body directly without strict validation
        body = await request.json()
        
        # Get Gemini API key from environment
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY not configured"
            )
        
        # Extract fields with defaults
        model_name = body.get("model", DEFAULT_MODEL)
        messages = body.get("messages", [])
        temperature = body.get("temperature", 0.7)
        max_tokens = body.get("max_tokens")
        stream = body.get("stream", False)
        top_p = body.get("top_p", 1.0)
        stop = body.get("stop")
        tools = body.get("tools")  # Extract tools parameter for function calling
        tool_choice = body.get("tool_choice")  # Extract tool_choice parameter (can be "auto", "none", "required", or {"type": "function", "function": {"name": "..."}})
        # Also extract other OpenAI-compatible parameters that might be needed
        presence_penalty = body.get("presence_penalty")
        frequency_penalty = body.get("frequency_penalty")
        n = body.get("n", 1)
        response_format = body.get("response_format")
        
        # Validate required fields
        if not messages:
            return JSONResponse(
                status_code=422,
                content={"error": {"message": "messages field is required", "type": "validation_error"}}
            )
        
        # Use the model name as-is (user should provide gemini/model-name format)
        # If no gemini/ prefix, add it
        if not model_name.startswith("gemini/"):
            gemini_model = f"gemini/{model_name}"
        else:
            gemini_model = model_name
        
        # Convert messages to LiteLLM format
        # Preserve ALL fields exactly as received for full OpenAI compatibility
        # This is critical for tool calling - the agent sends tool results that must be preserved
        converted_messages = []
        for msg in messages:
            # Messages come as dicts from the request body
            # Create a copy to preserve all fields including tool_calls, tool_call_id, etc.
            if isinstance(msg, dict):
                converted_msg = msg.copy()
            else:
                # If it's a Pydantic model or other object, convert to dict
                converted_msg = msg.model_dump() if hasattr(msg, 'model_dump') else dict(msg)
            # Ensure role is present (required field)
            if "role" not in converted_msg:
                continue  # Skip invalid messages without role
            # Preserve all fields as-is:
            # - content (can be None for tool messages)
            # - tool_calls (for assistant messages with function calls)
            # - tool_call_id (for tool result messages)
            # - name (for function/tool messages)
            # - any other OpenAI-compatible fields
            converted_messages.append(converted_msg)
        
        # Prepare LiteLLM parameters
        litellm_params = {
            "model": gemini_model,
            "messages": converted_messages,
            "api_key": api_key,
            "temperature": temperature,
            "stream": stream,
        }
        
        # Add optional parameters
        if max_tokens:
            litellm_params["max_tokens"] = max_tokens
        if top_p is not None:
            litellm_params["top_p"] = top_p
        if stop:
            litellm_params["stop"] = stop
        if presence_penalty is not None:
            litellm_params["presence_penalty"] = presence_penalty
        if frequency_penalty is not None:
            litellm_params["frequency_penalty"] = frequency_penalty
        if n is not None and n != 1:
            litellm_params["n"] = n
        if response_format is not None:
            litellm_params["response_format"] = response_format
        # Tools and tool_choice are critical for OpenAI tool calling compatibility
        # Pass them through exactly as received (can be None, empty list, or specific values)
        # tool_choice can be: "auto", "none", "required", or a dict with specific tool
        if tools is not None:
            litellm_params["tools"] = tools
        if tool_choice is not None:
            litellm_params["tool_choice"] = tool_choice
        
        # Handle streaming response
        if stream:
            def stream_generator():
                try:
                    response = completion(**litellm_params)
                    chunk_count = 0
                    print(f"DEBUG: Starting stream, litellm_params keys: {list(litellm_params.keys())}")
                    for chunk in response:
                        chunk_count += 1
                        try:
                            chunk_dict = chunk.model_dump() if hasattr(chunk, 'model_dump') else chunk
                            
                            if not isinstance(chunk_dict, dict):
                                continue
                            
                            # Don't skip chunks - even if they look empty, they might be important
                            # Just fix model name and remove only the most problematic fields
                            if 'model' in chunk_dict:
                                chunk_dict['model'] = model_name
                            
                            # Remove only fields that definitely break LangChain/agents
                            # Be very conservative - only remove what we know breaks things
                            if 'citations' in chunk_dict and chunk_dict['citations'] is None:
                                del chunk_dict['citations']
                            
                            if 'system_fingerprint' in chunk_dict and chunk_dict['system_fingerprint'] is None:
                                del chunk_dict['system_fingerprint']
                            
                            # Remove top-level Gemini fields
                            for field in ['vertex_ai_grounding_metadata', 'vertex_ai_url_context_metadata', 
                                         'vertex_ai_safety_ratings', 'vertex_ai_citation_metadata', 
                                         'provider_specific_fields']:
                                if field in chunk_dict:
                                    del chunk_dict[field]
                            
                            # Minimal choice cleaning - only remove what definitely breaks things
                            if 'choices' in chunk_dict and isinstance(chunk_dict['choices'], list):
                                for choice in chunk_dict['choices']:
                                    if isinstance(choice, dict):
                                        # Remove null logprobs
                                        if 'logprobs' in choice and choice['logprobs'] is None:
                                            del choice['logprobs']
                                        
                                        delta = choice.get('delta', {})
                                        if isinstance(delta, dict):
                                            # Only remove fields that definitely break agents
                                            if 'reasoning_content' in delta:
                                                del delta['reasoning_content']
                                            if 'provider_specific_fields' in delta:
                                                del delta['provider_specific_fields']
                                            # Remove function_call if tool_calls present (conflicts)
                                            if 'tool_calls' in delta and 'function_call' in delta:
                                                del delta['function_call']
                                            # Remove audio (Gemini-specific)
                                            if 'audio' in delta:
                                                del delta['audio']
                            
                            # ALWAYS log tool_calls chunks to help debug
                            if 'choices' in chunk_dict:
                                for choice in chunk_dict.get('choices', []):
                                    delta = choice.get('delta', {})
                                    if delta.get('tool_calls'):
                                        print(f"DEBUG PROXY: Sending chunk with tool_calls")
                                        print(f"  finish_reason: {choice.get('finish_reason')}")
                                        print(f"  tool_calls count: {len(delta.get('tool_calls', []))}")
                                        print(f"  delta keys: {list(delta.keys())}")
                                        print(f"  Full chunk JSON: {json.dumps(chunk_dict)[:500]}")
                            
                            yield f"data: {json.dumps(chunk_dict)}\n\n"
                        except Exception as chunk_error:
                            import traceback
                            print(f"ERROR processing chunk {chunk_count}: {chunk_error}")
                            print(traceback.format_exc())
                            # Continue processing other chunks
                            continue
                    
                    print(f"DEBUG: Stream complete, processed {chunk_count} chunks")
                    # Always send [DONE] - even if no chunks (some agents expect it)
                    yield "data: [DONE]\n\n"
                except GeneratorExit:
                    # Client closed the connection, this is normal
                    raise
                except Exception as e:
                    import traceback
                    print(f"ERROR in stream_generator: {e}")
                    print(traceback.format_exc())
                    error_data = {
                        "error": {
                            "message": str(e),
                            "type": "proxy_error",
                            "code": "gemini_error"
                        }
                    }
                    try:
                        yield f"data: {json.dumps(error_data)}\n\n"
                    except:
                        pass  # Can't yield if generator is closed
            
            return StreamingResponse(
                stream_generator(),
                media_type="text/event-stream"
            )
        
        # Handle non-streaming response
        else:
            response = completion(**litellm_params)
            
            # Convert response to dict format
            response_dict = response.model_dump() if hasattr(response, 'model_dump') else response
            
            # Debug logging (can be enabled via LITELLM_VERBOSE)
            if litellm.set_verbose:
                print(f"DEBUG: Raw LiteLLM response keys: {list(response_dict.keys()) if isinstance(response_dict, dict) else 'not a dict'}")
                if isinstance(response_dict, dict) and "choices" in response_dict:
                    for i, choice in enumerate(response_dict.get("choices", [])):
                        if isinstance(choice, dict) and "message" in choice:
                            msg = choice["message"]
                            print(f"DEBUG: Choice {i} message keys: {list(msg.keys())}")
                            if "tool_calls" in msg:
                                print(f"DEBUG: Choice {i} has tool_calls: {msg['tool_calls']}")
                            if "function_calls" in msg:
                                print(f"DEBUG: Choice {i} has function_calls: {msg['function_calls']}")
            
            # Ensure the model field reflects the requested model (not the internal gemini/ prefix)
            if 'model' in response_dict:
                response_dict['model'] = model_name
            
            # Normalize response to strict OpenAI format
            # This is critical for tool calling - ensures tool_calls match OpenAI structure exactly
            # Only normalize if we detect non-OpenAI format (e.g., function_calls instead of tool_calls)
            response_dict = normalize_openai_response(response_dict)
            
            if litellm.set_verbose:
                print(f"DEBUG: After normalization, response structure preserved")
            
            return JSONResponse(content=response_dict)
    
    except Exception as e:
        # Handle errors with detailed logging
        import traceback
        error_message = str(e)
        error_traceback = traceback.format_exc()
        status_code = 500
        
        # Log full error for debugging
        print(f"ERROR in chat_completions: {error_message}")
        print(f"Traceback:\n{error_traceback}")
        
        # Check for specific error types
        if "api_key" in error_message.lower():
            status_code = 401
        elif "rate" in error_message.lower() or "quota" in error_message.lower():
            status_code = 429
        
        return JSONResponse(
            status_code=status_code,
            content={
                "error": {
                    "message": error_message,
                    "type": "proxy_error",
                    "code": "gemini_backend_error"
                }
            }
        )


@app.post("/v1/completions")
async def completions(request: Request):
    """
    Legacy completions endpoint (for backward compatibility)
    """
    return JSONResponse(
        status_code=501,
        content={
            "error": {
                "message": "This endpoint is not implemented. Please use /v1/chat/completions instead.",
                "type": "not_implemented",
                "code": "endpoint_not_implemented"
            }
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("PROXY_HOST", "0.0.0.0")
    port = int(os.getenv("PROXY_PORT", "8000"))
    
    print("🚀 Starting LiteLLM Proxy Server")
    print(f"📍 Host: {host}")
    print(f"🔌 Port: {port}")
    print(f"🔗 OpenAI-compatible endpoint: http://{host}:{port}/v1/chat/completions")
    print("🤖 Backend: Google Gemini")
    print(f"📦 Default Model: {DEFAULT_MODEL}")
    print(f"\n⚠️  Make sure GEMINI_API_KEY is set in your .env file\n")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )

