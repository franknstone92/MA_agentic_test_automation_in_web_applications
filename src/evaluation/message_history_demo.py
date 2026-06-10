import asyncio
import json
import os

from abc import ABC, abstractmethod
from typing import Any, Sequence, cast
from openai import AsyncOpenAI 
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionAssistantMessageParam, ChatCompletionToolMessageParam

from dotenv import load_dotenv


load_dotenv()

class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]

    @abstractmethod
    async def run(self, arguments: dict[str, Any]) -> Any:
        pass

class GetWeatherForecast(Tool):
    name = "get_weather_forecast"
    description = "Returns the weatherforecast for an area."
    parameters = {
        "type": "object",
        "properties": {
            "area": {"type": "string"},
        },
        "required": ["area"],
    }

    async def run(self, arguments: dict[str, Any]) -> str:
        return "The weather forecast for this area is sunny with 20°C."
    
def get_tool() -> list[dict] | None:
    return [
        {
            "type": "function",
            "function": {
                "name": GetWeatherForecast.name,
                "description": GetWeatherForecast.description,
                "parameters": GetWeatherForecast.parameters,
            },
        }
    ]

def save_messages(messages: list[ChatCompletionMessageParam], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(messages, f, indent=2, ensure_ascii=False)

async def main():

    model="gpt-5.4-nano-2026-03-17"
    api_key=os.getenv("OPENAI_API_KEY") or ""

    weather_tool = GetWeatherForecast()

    client = AsyncOpenAI(
        api_key=api_key,
        timeout=180,
    )

    message_list: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": "You are a bot giving weather forecasts and asses whether outdoor activities are worthwile. "},
        {"role": "user", "content": "Give me today's weather forecast for the area of Linz and tell me if outdoor activities are recommended."},
    ]

    print("SAVING INITIAL LIST")
    save_messages(message_list, "./test_output_0.json")

    print("CALLING LLM")
    response = await client.chat.completions.create(
        model=model,
        messages=message_list,
        temperature=0.2,
        tools=get_tool(),
        tool_choice="required",
        timeout=60,  # seconds
    )

    # ---- Tool call exists 
    raw_message = response.choices[0].message.model_dump(exclude_none=True)
    print(raw_message)
    # assistant_message: ChatCompletionAssistantMessageParam = {
    #     "role": "assistant",
    #     "content": raw_message.get("content"),
    #     "refusal": raw_message.get("refusal"),
    #     "tool_calls": raw_message.get("tool_calls"),
    #     "name": "WeatherBot"
    # }
    assistant_message: ChatCompletionAssistantMessageParam = {
        **raw_message,
        "name": "WeatherBot"
    }

    message_list.append(assistant_message)

    print("SAVING RESPONSE 1")
    save_messages(message_list, "./test_output_1.json")

    for tool_call in response.choices[0].message.tool_calls:
        tool_name = tool_call.function.name
        args_str = tool_call.function.arguments
        args = json.loads(args_str)

        tool_result = await weather_tool.run(arguments=json.loads(args_str))

        tool_message = ChatCompletionToolMessageParam(
            role="tool", 
            content=f"{tool_result}",
            tool_call_id=tool_call.id,
        )
        message_list.append(tool_message)

    print("SAVING RESPONSE 2")
    save_messages(message_list, "./test_output_2.json")

    print("CALLING LLM AGAIN")
    response = await client.chat.completions.create(
        model=model,
        messages=message_list,
        temperature=0.2,
        timeout=60,  # seconds
    )

    # Normal response
    content = (response.choices[0].message.content or "").strip()
    message_list.append({
        "role": "assistant", 
        "content": content, 
        "name": "WeatherBot",
    })

    print("SAVING RESPONSE 2")
    save_messages(message_list, "./test_output_2.json")   

if __name__ == "__main__":
    asyncio.run(main())