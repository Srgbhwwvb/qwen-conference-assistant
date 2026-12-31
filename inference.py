"""One retry budget and public failure messages for all model calls."""

import asyncio
import httpx
import openai


async def request(client, notify, **parameters):
    for attempt in range(4):
        notify("model")
        try:
            return await client.chat.completions.create(
                timeout=httpx.Timeout(32, connect=5), **parameters
            )
        except (
            openai.APIConnectionError,
            openai.RateLimitError,
            openai.InternalServerError,
        ) as error:
            limited = isinstance(error, openai.RateLimitError)
            if attempt and (
                not limited
                or attempt == 3
                or "retry-after" not in error.response.headers
            ):
                raise
            response = getattr(error, "response", None)
            try:
                delay = (
                    float(response.headers.get("retry-after", "2"))
                    if response is not None
                    else 1
                )
            except ValueError:
                raise error
            if not 0 <= delay <= (60 if limited else 10):
                raise
            notify("limited" if isinstance(error, openai.RateLimitError) else "retry")
            await asyncio.sleep(
                max(
                    5 if limited and "retry-after" in error.response.headers else 1,
                    delay,
                )
            )


def failure(error):
    if isinstance(error, (TimeoutError, openai.APITimeoutError)):
        return "Ответ модели не пришёл вовремя. Повторите запрос позже."
    if isinstance(error, openai.APIConnectionError):
        return "Нет связи с сервером модели. Попробуйте ещё раз позже."
    if isinstance(error, openai.RateLimitError):
        return "Превышен лимит запросов к модели. Попробуйте через минуту."
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "Сервису не удалось получить доступ к модели. Сообщите организатору."
    if isinstance(error, openai.InternalServerError):
        return "Сервер модели временно недоступен. Попробуйте позже."
    if isinstance(error, ValueError):
        return "Не удалось прочитать ответ модели. Попробуйте переформулировать вопрос."
    return "Не удалось обработать запрос. Попробуйте ещё раз."
