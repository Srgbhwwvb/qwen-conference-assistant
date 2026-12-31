import os
import getpass
import subprocess
import sys
from openai import AsyncOpenAI

BASE_URL = "https://45.12.6.139/v1"
MODEL = "qwen4-35b-a3b"


def api_key():
    """Стандартный способ запуска через окружение, локально также macOS Keychain."""
    key = os.getenv("QWEN_API_KEY", "").strip()
    if not key and sys.platform == "darwin" and os.getenv("QWEN_NO_KEYCHAIN") != "1":
        entry = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-s", "ru.msu.nlp.homework.conference.qwen",
             "-a", getpass.getuser(), "-w"],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=8, text=True,
        )
        if entry.returncode == 0:
            key = entry.stdout.strip()
    if not key:
        raise RuntimeError("Задайте QWEN_API_KEY")
    return key


def make_client():
    return AsyncOpenAI(
        base_url=BASE_URL, api_key=api_key(), timeout=75, max_retries=0
    )


def generation(
    effort="off",
    *,
    temperature=0.2,
    top_p=0.95,
    top_k=40,
    min_p=0.0,
    seed=217,
    repeat_penalty=1.0,
    presence_penalty=0.0,
    frequency_penalty=0.0,
    preserve_thinking=False,
    max_tokens=320
):
    if effort not in ("off", "low", "high", "xhigh"):
        raise ValueError("Unknown reasoning level")
    template = (
        {"enable_thinking": False} if effort == "off" else {"reasoning_effort": effort}
    )
    template["preserve_thinking"] = preserve_thinking
    return dict(
        model=MODEL,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        extra_body=dict(
            chat_template_kwargs=template,
            top_k=top_k,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
        ),
    )


async def complete(client, messages, *, effort="off", **options):
    """Pass sampling options to generation and SDK parameters to the client."""
    sampling = {
        key: options.pop(key)
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "seed",
            "repeat_penalty",
            "presence_penalty",
            "frequency_penalty",
            "preserve_thinking",
            "max_tokens",
        )
        if key in options
    }
    params = generation(effort, **sampling)
    params["extra_body"].update(options.pop("extra_body", {}))
    return await client.chat.completions.create(messages=messages, **(params | options))
