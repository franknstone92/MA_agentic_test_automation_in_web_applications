import asyncio

import os
import re
import time
import json
from datetime import datetime

from typing import Sequence, Callable, Awaitable

from evaluation.systems import PetClinic, JuiceShop, BugZilla

from agents.agents import BaseAgent, AgentContext, AgentDecision
from agents.browser_manager import BrowserManager
from agents.agent_configurations import FourAgentConfiguration, BrowserOnlyConfiguration, FourAgentConfiguration_STATE #, BrowserObserverConfiguration
from agents.model_configuration import OpenAIModelConfiguration, AzureModelConfiguration

from openai.types.chat import ChatCompletionSystemMessageParam

from dotenv import load_dotenv

browser_manager = None

load_dotenv()

async def main(): 

    system = PetClinic()
    # system = JuiceShop()
    # system = BugZilla()
    
    # base_url="https://vllm-api.scch.at/v1"
    # base_url="https://api.openai.com/v1"
    # api_key=os.getenv("OPENAI_API_KEY") or ""
    # base_url=os.getenv("AZURE_OPENAI_ENDPOINT") or ""
    # api_key=os.getenv("AZURE_OPENAI_API_KEY") or ""
    # model="casperhansen/llama-3.3-70b-instruct-awq"
    # model="RedHatAI/Llama-4-Scout-17B-16E-Instruct-quantized.w4a16"
    # model="hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"
    # model="Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
    # model="cyankiwi/Qwen3-Coder-Next-AWQ-4bit"
    # model="cyankiwi/GLM-4.6V-AWQ-4bit"
    # model="gpt-5.4-mini"
    # model="Qwen/Qwen3.5-27B-FP8"
    # model=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT") or ""

    # model_configuration = OpenAIModelConfiguration(
    #     base_url="https://api.openai.com/v1",
    #     model="gpt-5.4-mini",
    #     api_key=os.getenv("OPENAI_API_KEY") or "",
    # )


    # # gpt-4o-mini configuration
    # model_configuration = AzureModelConfiguration(
    #     base_url=os.getenv("AZURE_OPENAI_ENDPOINT") or "",
    #     model=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT") or "",
    #     api_key=os.getenv("AZURE_OPENAI_API_KEY") or "",
    #     api_version=os.getenv("AZURE_OPENAI_API_VERSION") or "",
    # )

    # # gpt-4o configuration
    # model_configuration = AzureModelConfiguration(
    #     base_url=os.getenv("AZURE_OPENAI_ENDPOINT") or "",
    #     model="gpt-4o",
    #     api_key=os.getenv("AZURE_OPENAI_API_KEY") or "",
    #     api_version="2024-12-01-preview",
    # )

    model_configuration = OpenAIModelConfiguration(
        base_url="https://api.openai.com/v1",
        model="gpt-5.4-nano",
        api_key=os.getenv("OPENAI_API_KEY") or "",
    )

    # agent_configuration = BrowserOnlyConfiguration(
    #     llm=model_configuration,
    #     num_task_executions=9,
    #     max_iterations=50,
    #     vision_enabled=True,
    # ) 

    agent_configuration = FourAgentConfiguration(
        llm=model_configuration,
        num_task_executions=10,
        max_iterations=50,
        vision_enabled=True,
    ) 

    # agent_configuration = FourAgentConfiguration_STATE(
    #     base_url=base_url,
    #     api_key=api_key,
    #     model=model,
    #     max_iterations=50,
    # ) 

    # agent_configuration = BrowserOnlyConfiguration(
    #     base_url=base_url,
    #     api_key=api_key,
    #     model=model,
    #     max_iterations=9,
    #     vision_enabled=False,
    # ) 

    # agent_configuration = BrowserObserverConfiguration(
    #     base_url=base_url,
    #     api_key=api_key,
    #     model=model,
    #     max_iterations=2,
    # ) 
        
    tasks = await system.get_tasks()

    system_path = f"{system.name}_{agent_configuration.__class__.__name__}"
    os.makedirs(system_path, exist_ok=True)

    for task_iteration in range(1, agent_configuration.num_task_executions + 1):

        for task_index, task_tuple in enumerate(tasks, 1):
            # if task_index < 4:
            #     continue
            #task_index += 9  # offset if some tasks are skipped

            (task, restart) = task_tuple

            await system.reset()            

            time_stamp = f"{datetime.now():%Y%m%d_%H%M%S}"

            safe_model = sanitize_filename(model_configuration.model)
            vision_suffix = "V" if agent_configuration.vision_enabled else ""
            task_path = f"{system_path}/{task_index}_{safe_model}_{vision_suffix}_{task_iteration}_{time_stamp}"
            os.makedirs(task_path, exist_ok=True)

            screenshots_path = task_path + "/screenshots"
            os.makedirs(screenshots_path, exist_ok=True)

            logs_path = task_path + "/logs.txt"
            context_filename = f"{task_path}/agent_context.json"

            global browser_manager
            browser_manager = BrowserManager()

            await browser_manager.start()
            browser = await browser_manager.get_browser()
            await browser_manager.goto(system.base_url)  

            # Let the website load before we start.
            wait = 4
            print(f"Wait for {wait} seconds for browser to load.")
            await asyncio.sleep(wait)
            print("Done waiting.")

            agents = await agent_configuration.create_agents(browser_manager)
            
            context = await agent_configuration.setup_context(task=task, browser_manager=browser_manager)
            context["storage"]["screenshots_path"] = screenshots_path
            context["storage"]["logs_path"] = logs_path
            context["storage"]["context_filename"] = context_filename

            start_time = time.perf_counter()

            await run_agents_loop(
                agents=agents,
                context=context,
                max_iterations=agent_configuration.max_iterations,
                step_complete=after_loop,
                restart = system.reset if restart else None ,
            )

            end_time = time.perf_counter()
            elapsed = end_time - start_time

            context["storage"]["elapsed_time_s"] = elapsed

            with open(context_filename, "w", encoding="utf-8") as f:
                json.dump(context, f, ensure_ascii=False, indent=2)    
        
            await browser_manager.stop()


async def after_loop(step: int, context: AgentContext):
    await browser_manager.screenshot(f"{context["storage"]["screenshots_path"]}/step_{step}.png")
    context["storage"]["iterations"] = step

    url = await browser_manager.get_URL()
    url_dict = {
        "step": step,
        "url": url,
    }
    context["storage"].setdefault("urls_after_step", []).append(url_dict)

    with open(context["storage"]["context_filename"], "w", encoding="utf-8") as f:
            json.dump(context, f, ensure_ascii=False, indent=2)   


async def run_agents_loop(
    agents: Sequence[BaseAgent],
    context: AgentContext,
    max_iterations: int = 20,
    step_complete: Callable[[int, AgentContext], Awaitable[None]] | None = None,
    restart: Callable | None = None,
):
    """
    Run a list of agents in a loop, updating the shared context.

    - agents: list of BaseAgent agents
    - context: shared AgentContext
    - max_iterations: maximum iterations for the loop

    Returns the updated context after execution.
    """
    step = 0
    stopped = False
    while True:
        step += 1
        print(f"\n--- Step {step} ---")

        for agent in agents:
            decision: AgentDecision = await agent.decide(context)

            if decision["payload"]:
                print(f"\nAgent {agent.agent_name}:", decision["payload"])
            
            if decision["type"] == "stop":
                print("\nAgent stopped:", decision["payload"])
                stopped = True
                break

        # Call the callback after each loop
        if step_complete is not None:
            await step_complete(step, context)

        if stopped:
            return
        
        if step > max_iterations:
            context["messages"].append(ChatCompletionSystemMessageParam(
                role="system",
                content="[LOOP ABORTED] Max iterations reached.",
            ))
            return


def sanitize_filename(s: str) -> str:
    # Replace anything that is not alphanumeric, dash, or underscore with underscore
    return re.sub(r'[^A-Za-z0-9_-]', '_', s)


if __name__ == "__main__":
    asyncio.run(main())
