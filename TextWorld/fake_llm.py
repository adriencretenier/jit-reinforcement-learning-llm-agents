"""Free stand-in for the LLM and the embeddings (Bloc 2, step 2.3).

Call install() before creating the agent. It replaces the 3 functions that reach
the API, in every module that imported them, so a run costs nothing.

- agent's action choice  -> picks 3 random actions from the valid list in the prompt
- evaluator (step scores) -> +2 x game reward per step, -4 on the last step of a lost game
- any other LLM call      -> a short fixed text
- embeddings              -> a deterministic bag-of-words vector, so identical texts
                             get similarity 1 and different texts get a lower score
"""
import ast
import hashlib
import json
import random
import re
from types import SimpleNamespace

import numpy as np

DIM = 1536
_rng = random.Random(0)


def _reply(text):
    """Mimic the object returned by the OpenAI client: res.choices[0].message.content"""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), logprobs=None)])


def _valid_actions(prompt):
    m = re.search(r"REFERENCE ACTIONS \(ONLY VALID ACTIONS\):\n(\[.*?\])", prompt, re.S)
    if m:
        try:
            return ast.literal_eval(m.group(1))
        except (ValueError, SyntaxError):
            pass
    return ["look", "inventory"]


def _fake_action_choice(prompt, schema):
    actions = _valid_actions(prompt)
    picks = _rng.sample(actions, k=min(3, len(actions)))
    out = {}
    for key, spec in schema["properties"].items():
        if key.startswith("option"):
            i = int(key[len("option"):]) - 1
            out[key] = picks[i % len(picks)]
        elif spec.get("type") == "integer":
            out[key] = _rng.randint(spec.get("minimum", 0), spec.get("maximum", 100))
        elif spec.get("type") == "number":
            out[key] = 1
        else:
            out[key] = "fake"
    return json.dumps(out)


def _fake_step_scores(prompt):
    rewards = [float(r) for r in re.findall(r"^Reward: (-?\d+(?:\.\d+)?)", prompt, re.M)]
    actions = re.findall(r"^Action: (.*)$", prompt, re.M)
    lost = "FAILURE" in prompt
    steps = []
    for i, r in enumerate(rewards):
        score = 2 * r
        if lost and i == len(rewards) - 1:
            score = -4
        steps.append({"step": i, "action": actions[i] if i < len(actions) else "",
                      "detailed_reasoning": "fake", "score": score})
    return json.dumps({"step_analysis": steps, "overall_assessment": "fake"})


def fake_chat_completion(model, sys_prompt, prompt, response_format=None, **kwargs):
    name = (response_format or {}).get("json_schema", {}).get("name")
    if name == "game_action_choice":
        schema = response_format["json_schema"]["schema"]
        return _reply(_fake_action_choice(prompt, schema))
    if name == "step_analysis_scores":
        return _reply(_fake_step_scores(prompt))
    return _reply("No progress yet.")


def fake_embedding(text, model=None, **kwargs):
    vec = np.zeros(DIM, dtype=np.float32)
    for word in re.findall(r"[a-z]+", (text or "").lower()):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def install(seed=0):
    """Replace the API functions everywhere they were imported."""
    global _rng
    _rng = random.Random(seed)
    import src.jitrl_agent, src.utils, src.cross_episode_memory, src.openai_helpers
    for module in (src.jitrl_agent, src.utils, src.openai_helpers):
        module.chat_completion_with_retries = fake_chat_completion
    for module in (src.cross_episode_memory, src.openai_helpers):
        module.get_embedding_with_retries = fake_embedding