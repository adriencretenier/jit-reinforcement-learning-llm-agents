import time
import queue
import threading
from typing import Mapping
import openai
from openai import OpenAI
import tiktoken
import os
import json
from dotenv import load_dotenv

# Force reload from .env file, overriding system environment variables
load_dotenv(override=True)
encoding = tiktoken.get_encoding("cl100k_base")

def call_with_deadline(request, seconds, label):
    """Run an API request, give up after `seconds`, and print how long it took.

    The request runs in a separate thread, so that a server that never answers
    cannot freeze the whole run. The caller's retry loop then tries again.
    """
    box = queue.Queue()

    def worker():
        try:
            box.put((True, request()))
        except BaseException as e:
            box.put((False, e))

    start = time.time()
    threading.Thread(target=worker, daemon=True).start()
    try:
        ok, value = box.get(timeout=seconds)
    except queue.Empty:
        print(f"[TIMEOUT] {label}: no answer after {seconds}s", flush=True)
        raise openai.OpenAIError(f"{label}: no answer after {seconds}s") from None
    if not ok:
        raise value
    usage = getattr(value, "usage", None)
    print(f"[CALL] {label} | {time.time() - start:.1f}s | "
          f"in {getattr(usage, 'prompt_tokens', '?')} | out {getattr(usage, 'completion_tokens', '?')} | "
          f"{getattr(value, 'provider', '?')}", flush=True)
    return value

def chat_completion_with_retries(model: str, sys_prompt: str, prompt: str, max_retries: int = 5, retry_interval_sec: int = 20, top_logprobs=0, response_format=None, **kwargs) -> Mapping:

    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key,
                    base_url="https://openrouter.ai/api/v1")

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            create_params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                **kwargs
            }

            if top_logprobs > 0:
                create_params["logprobs"] = True
                create_params["top_logprobs"] = top_logprobs

            if response_format:
                create_params["response_format"] = response_format

            # Same reasoning setting for every method (see --llm_reasoning)
            reasoning_mode = os.getenv("LLM_REASONING", "default")
            if reasoning_mode in ("on", "off"):
                create_params["extra_body"] = {"reasoning": {"enabled": reasoning_mode == "on"}}
            
            # The step evaluator writes long answers: give it more time
            deadline = 600 if create_params.get("max_tokens", 0) > 5000 else 90
            res = call_with_deadline(
                lambda: client.with_options(timeout=deadline, max_retries=0).chat.completions.create(**create_params),
                deadline, "LLM")
            
            # An empty answer would crash the agent or silently become "look": retry
            content = res.choices[0].message.content if res.choices else None
            if not content:
                print(f"[EMPTY_RESPONSE] The LLM returned no text ({n_attempts_remaining - 1} attempts remaining)", flush=True)
                continue

            return res

        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
            json.JSONDecodeError,
            ) as e:
            print(e)
            print(f"Hit openai.error exception. Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)
    return {}
def truncate_text(text, max_tokens):
    tokens = encoding.encode(text)
    if len(tokens) > max_tokens:
        print(f"WARNING: Maximum token length exceeded ({len(tokens)} > {max_tokens})")
        tokens = tokens[:max_tokens]
        text = encoding.decode(tokens)
    return text

def claude_completion_with_retries(model: str, sys_prompt: str, prompt: str, max_retries: int = 5, retry_interval_sec: int = 20, **kwargs) -> str:
    """
    Call Claude model through OpenRouter with retries.
    Returns the text content directly (for non-JSON responses).

    Args:
        model: Claude model name (e.g., "anthropic/claude-3.5-sonnet")
        sys_prompt: System prompt
        prompt: User prompt
        max_retries: Maximum retry attempts
        retry_interval_sec: Seconds between retries
        **kwargs: Additional parameters (temperature, max_tokens, etc.)

    Returns:
        str: Response text content, or empty string if failed
    """
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            create_params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                **kwargs
            }

            res = client.chat.completions.create(**create_params)

            if res and hasattr(res, 'choices') and res.choices:
                return res.choices[0].message.content.strip()
            else:
                print("[Warning] No valid response from Claude")
                return ""

        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
            json.JSONDecodeError,
        ) as e:
            print(f"Claude API error: {e}")
            print(f"Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)

    print("Failed to get Claude response after all retries")
    return ""

def get_embedding_with_retries(text: str, model: str = "openai/text-embedding-ada-002", max_retries: int = 5, retry_interval_sec: int = 20, max_tokens: int = 8000):
    """
    Get text embedding using OpenAI API with retries.

    Args:
        text: Text to embed
        model: OpenAI embedding model to use (default: text-embedding-ada-002)
        max_retries: Maximum number of retry attempts
        retry_interval_sec: Seconds to wait between retries
        max_tokens: Maximum number of tokens (text will be truncated if exceeded)

    Returns:
        numpy array of embedding vector, or None if failed
    """
    import numpy as np

    # Truncate text if too long
    text = truncate_text(text, max_tokens)

    # Use OPENAI_API_KEY2 for direct OpenAI embedding API (not OpenRouter)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Warning: OPENAI_API_KEY2 not found in environment variables (required for embeddings)")
        return None

    # Use direct OpenAI API (not through openrouter)
    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    for n_attempts_remaining in range(max_retries, 0, -1):
        try:
            response = call_with_deadline(
                lambda: client.with_options(timeout=30, max_retries=0).embeddings.create(model=model, input=text),
                30, "embedding")

            # Extract embedding vector
            embedding = np.array(response.data[0].embedding, dtype=np.float32)

            # Normalize for cosine similarity
            embedding = embedding / np.linalg.norm(embedding)

            return embedding

        except (
            openai.RateLimitError,
            openai.APIError,
            openai.OpenAIError,
        ) as e:
            print(f"OpenAI embedding error: {e}")
            print(f"Waiting {retry_interval_sec} seconds for retry... ({n_attempts_remaining - 1} attempts remaining)", flush=True)
            time.sleep(retry_interval_sec)

    print("Failed to get embedding after all retries")
    return None

