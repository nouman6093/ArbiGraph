"""API evaluation runner with Vector strict-token mode and OpenAI-compatible fallback."""

import argparse
import asyncio
import dataclasses
import datetime
import json
import os
from pathlib import Path
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)

from util import (
    SAMPLING_FIELDS,
    SUBMISSION_RULE,
    SYSTEM_PROMPT,
    finish_results,
    generation_params,
    harmony_start_date,
    is_harmony_model,
    keeps_special_tokens,
    load_run_data,
    make_sampling_params,
    mcp_server_args,
    new_results,
    prepare_samples,
    process_samples,
    prompt_renderer,
    render_harmony_prompt,
)


@dataclasses.dataclass
class SamplingParams:
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float


class IncompleteStreamError(Exception):
    """A streamed response that cannot be used as a complete model turn."""


class VectorClient:
    def __init__(self, model, api_model, base_url=None, api_key_env=None):
        import httpx
        from dotenv import dotenv_values
        from transformers import AutoTokenizer

        env = dotenv_values(Path(__file__).resolve().parents[1] / ".env")

        def get_key(name):
            return os.environ.get(name) or env.get(name)

        if api_key_env:
            key_name = api_key_env
            api_key = get_key(key_name)
        else:
            for candidate in ("VEC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
                val = get_key(candidate)
                if val:
                    key_name, api_key = candidate, val
                    break
            else:
                raise ValueError("Set VEC_API_KEY, GEMINI_API_KEY, or GROQ_API_KEY in .env")

        if not api_key:
            raise ValueError(f"{key_name} is empty in environment or .env")

        if base_url:
            resolved_base_url = base_url
        elif env.get("VEC_BASE_URL"):
            resolved_base_url = env["VEC_BASE_URL"]
        elif key_name == "GEMINI_API_KEY":
            resolved_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        elif key_name == "GROQ_API_KEY":
            resolved_base_url = "https://api.groq.com/openai/v1/"
        else:
            resolved_base_url = "https://proxy.vectorinstitute.ai/v1/"

        if not resolved_base_url.endswith("/"):
            resolved_base_url += "/"

        self.base_url = resolved_base_url
        self.is_vector = "proxy.vectorinstitute.ai" in resolved_base_url
        self.api_model = api_model
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.client = httpx.AsyncClient(
            base_url=resolved_base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=None,
        )

    @property
    def harmony(self):
        return is_harmony_model(self.api_model)

    def check_prompt(self, returned, expected, *, messages, tools, chat_template_kwargs):
        if returned == expected:
            return
        date = harmony_start_date(self.tokenizer, returned) if self.harmony else None
        if date is not None and returned == render_harmony_prompt(
            messages, tools, chat_template_kwargs["reasoning_effort"], start_date=date,
        ):
            return
        raise ValueError("Vector's rendered prompt differs from the local model prompt")

    def _sanitize_messages(self, messages):
        sanitized = []
        for m in messages:
            role = m.get("role")
            if role == "tool":
                label = m.get("name") or m.get("tool_call_id") or "tool"
                content = m.get("content")
                if content is None:
                    content = ""
                elif not isinstance(content, str):
                    content = json.dumps(content)
                sanitized.append({
                    "role": "user",
                    "content": f"[{label} result]\n{content}",
                })
                continue

            content = m.get("content")
            if content is None:
                content = ""
            elif not isinstance(content, str):
                content = json.dumps(content)

            clean = {"role": role, "content": content}
            if m.get("name"):
                clean["name"] = m["name"]
            sanitized.append(clean)
        return sanitized

    async def generate_text(self, prompt, sampling_params, *, request_id, messages, tools,
                            chat_template_kwargs, prompt_token_ids=None):
        import httpx

        api_messages = messages if self.is_vector else self._sanitize_messages(messages)

        payload = {
            "model": self.api_model,
            "messages": api_messages,
            "stream": True,
            "max_tokens": sampling_params.max_tokens,
            "temperature": sampling_params.temperature,
            "top_p": sampling_params.top_p,
        }
        if tools:
            payload["tools"] = tools
            if self.is_vector:
                payload["tool_choice"] = "none"

        if self.is_vector:
            payload["chat_template_kwargs"] = chat_template_kwargs
            payload["return_token_ids"] = True
            payload.update({name: getattr(sampling_params, name) for name in SAMPLING_FIELDS})
            if self.harmony:
                payload["reasoning_effort"] = chat_template_kwargs["reasoning_effort"]
            expected_prompt = (
                prompt_token_ids if prompt_token_ids is not None
                else self.tokenizer.encode(prompt, add_special_tokens=False)
            )

        while True:
            try:
                async with self.client.stream("POST", "chat/completions", json=payload) as response:
                    if response.status_code in (408, 429, 500, 502, 503, 504):
                        await response.aread()
                        detail = " ".join(response.text.split())
                        error = f"HTTP {response.status_code}" + (f": {detail[:500]}" if detail else "")
                    elif response.is_error:
                        await response.aread()
                        raise RuntimeError(f"API HTTP {response.status_code}: {response.text}")
                    else:
                        returned_prompt_ids = None
                        output_token_ids = []
                        text_parts = []
                        tool_calls_by_idx = {}
                        finish_reason = None
                        event_lines = []
                        stream_done = False

                        async for line in response.aiter_lines():
                            if line.startswith("data:"):
                                event_lines.append(line[5:].lstrip(" "))
                                continue
                            if line or not event_lines:
                                continue
                            event_text = "\n".join(event_lines)
                            event_lines.clear()
                            if event_text.strip() == "[DONE]":
                                stream_done = True
                                break
                            event = json.loads(event_text)
                            if not isinstance(event, dict):
                                raise IncompleteStreamError("invalid SSE event")
                            if event.get("error"):
                                raise IncompleteStreamError(f"stream error: {event['error']}")
                            if event.get("prompt_token_ids") is not None:
                                returned_prompt_ids = event["prompt_token_ids"]
                            if not event.get("choices"):
                                continue
                            choice = event["choices"][0]
                            if choice.get("token_ids"):
                                output_token_ids.extend(choice["token_ids"])
                            delta = choice.get("delta") or {}
                            if delta.get("content"):
                                text_parts.append(delta["content"])
                            if delta.get("tool_calls"):
                                for tc in delta["tool_calls"]:
                                    idx = tc.get("index", 0)
                                    entry = tool_calls_by_idx.setdefault(
                                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                                    )
                                    if tc.get("id"):
                                        entry["id"] = tc["id"]
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        entry["function"]["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        entry["function"]["arguments"] += fn["arguments"]
                            if choice.get("finish_reason") is not None:
                                finish_reason = choice["finish_reason"]

                        if len(event_lines) == 1 and event_lines[0].strip() == "[DONE]":
                            stream_done = True
                            event_lines.clear()

                        if self.is_vector:
                            if (event_lines or not stream_done or finish_reason is None
                                    or returned_prompt_ids is None or not output_token_ids):
                                raise IncompleteStreamError("stream ended before a complete response")
                            self.check_prompt(
                                returned_prompt_ids, expected_prompt, messages=messages,
                                tools=tools, chat_template_kwargs=chat_template_kwargs,
                            )
                            text = self.tokenizer.decode(
                                output_token_ids,
                                skip_special_tokens=not keeps_special_tokens(self.api_model),
                            )
                            return text, finish_reason

                        text = "".join(text_parts)
                        if tool_calls_by_idx:
                            formatted_calls = []
                            for i in sorted(tool_calls_by_idx):
                                fn = tool_calls_by_idx[i].get("function") or {}
                                name = fn.get("name", "")
                                raw_args = fn.get("arguments", "{}")
                                try:
                                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                                except json.JSONDecodeError:
                                    args_obj = raw_args
                                payload_obj = {"name": name, "arguments": args_obj}
                                formatted_calls.append(f"<tool_call>{json.dumps(payload_obj)}</tool_call>")
                            text = "\n".join(filter(None, [text] + formatted_calls))
                        if not text and output_token_ids:
                            text = self.tokenizer.decode(
                                output_token_ids,
                                skip_special_tokens=not keeps_special_tokens(self.api_model),
                            )
                        if not stream_done and finish_reason is None and not text:
                            raise IncompleteStreamError("empty stream")
                        return text, finish_reason or "stop"
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError,
                    json.JSONDecodeError, IncompleteStreamError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            print(f"[{request_id}] API {error}; retrying in 30 seconds.", flush=True)
            await asyncio.sleep(30)


async def process_api_samples(args, data, pending_indices, checkpoint_dir, server_args, system_prompt):
    client = VectorClient(
        args.model, args.api_model, base_url=args.base_url, api_key_env=args.api_key_env,
    )
    sampling_params, repair_sampling_params = make_sampling_params(args, SamplingParams)
    async with client.client:
        await process_samples(
            args, data, pending_indices, checkpoint_dir, server_args,
            tokenizer=client.tokenizer, generate_text=client.generate_text,
            sampling_params=sampling_params, repair_sampling_params=repair_sampling_params,
            system_prompt=system_prompt,
            strict=client.is_vector,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run agent evaluation with calculator and get_input tools on context-management benchmark datasets.",
        allow_abbrev=False,
    )
    parser.add_argument("--input", type=str, required=True, help="Input dataset or results JSON file")
    parser.add_argument("--output", type=str, required=True, help="Results JSON file; resume it if it already exists.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--presence_penalty", type=float, default=0.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--reasoning_effort", type=str, default="xhigh")
    parser.add_argument("--preserve_thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument("--repair_turn_max_tokens", type=int, default=32768)
    parser.add_argument("--max_model_len", type=int, default=262144)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-27B")
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--max_agent_turns", type=int, default=2000)
    parser.add_argument("--tool_repair_attempts", type=int, default=5)
    parser.add_argument("--get_input_attempts_per_task", type=int, default=5)
    parser.add_argument("--final_answer_repair_attempts", type=int, default=20)
    parser.add_argument("--cutoff_repair_attempts", type=int, default=20)
    parser.add_argument("--max_turns_without_new_answer", type=int, default=200)
    parser.add_argument("--max_concurrent_samples", type=int, default=12)
    parser.add_argument("--api_model", required=True)
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--api_key_env", type=str, default=None)

    args = parser.parse_args()
    if args.get_input_attempts_per_task < 1:
        parser.error("--get_input_attempts_per_task must be a positive integer")
    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} does not exist.")
        sys.exit(1)

    json_path = args.output
    data = load_run_data(args.input, json_path)

    server_args = mcp_server_args(data["samples"])
    expected_model = args.model
    is_dataset = "generation_params" not in data.get("summary", {})
    system_prompt = SYSTEM_PROMPT

    if not is_dataset:
        system_prompt = data.get("summary", {}).get("system_prompt") or system_prompt
        gen_params = data.get("summary", {}).get("generation_params", {})
        if (
            gen_params.get("temperature") != args.temperature
            or gen_params.get("top_p") != args.top_p
            or gen_params.get("top_k") != args.top_k
            or gen_params.get("min_p") != args.min_p
            or gen_params.get("presence_penalty") != args.presence_penalty
            or gen_params.get("repetition_penalty") != args.repetition_penalty
            or gen_params.get("reasoning_effort") != args.reasoning_effort
            or gen_params.get("preserve_thinking") != args.preserve_thinking
            or gen_params.get("enable_thinking") != args.enable_thinking
            or gen_params.get("max_tokens") != args.max_tokens
            or gen_params.get("repair_turn_max_tokens", gen_params.get("max_tokens")) != args.repair_turn_max_tokens
            or gen_params.get("max_model_len") != args.max_model_len
            or gen_params.get("model") != expected_model
            or gen_params.get("max_agent_turns") != args.max_agent_turns
            or gen_params.get("tool_repair_attempts", 5) != args.tool_repair_attempts
            or gen_params.get("get_input_attempts_per_task") != args.get_input_attempts_per_task
            or gen_params.get("final_answer_repair_attempts") != args.final_answer_repair_attempts
            or gen_params.get("cutoff_repair_attempts") != args.cutoff_repair_attempts
            or gen_params.get("max_turns_without_new_answer") != args.max_turns_without_new_answer
            or gen_params.get("prompt_renderer", "chat_template") != prompt_renderer(args.model)
            or gen_params.get("submission_rule", "any_time") != SUBMISSION_RULE
            or ("api_model" in gen_params and gen_params["api_model"] != args.api_model)
            or gen_params.get("hf_overrides") is not None
        ):
            print("Error: Generation parameters do not match the continue file.")
            sys.exit(1)

        gen_params["repair_turn_max_tokens"] = args.repair_turn_max_tokens
        gen_params["api_model"] = args.api_model
        data["summary"]["start_times"].append(datetime.datetime.now().isoformat())
    else:
        params = {**generation_params(args), "api_model": args.api_model}
        data = new_results(data, params, system_prompt, preserve_sample_state=True)

    checkpoint_dir, pending_indices = prepare_samples(data, json_path)
    if pending_indices:
        asyncio.run(process_api_samples(args, data, pending_indices, checkpoint_dir, server_args, system_prompt))
    finish_results(data, json_path, checkpoint_dir)


if __name__ == "__main__":
    main()