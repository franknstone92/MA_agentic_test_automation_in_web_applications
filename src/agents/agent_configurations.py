from abc import ABC, abstractmethod
import json
import textwrap
import os

from agents.browser_manager import BrowserManager
from browser_use import Browser
from browser_use import ChatOpenAI, ChatAzureOpenAI

from openai import AsyncOpenAI

from typing import Sequence, Any
from agents.agents import BaseAgent, BrowserAgent, CompletionAgent, ToolAgent, AgentDecision, AgentContext, InteractionMode
from agents.tools import GetCurrentURLTool, DomContainsTextTool, DomExistsSelectorTool, DomCountSelectorTool, DomGetTextTool, FindElementsByIdTool, FindElementsByIdHTMLTool, GetAllIdsTool
from agents.special_tools import StopTool, handle_stop, PerformActionTool, handle_perform_action
from src.agents.model_configuration import ModelConfiguration

class AgentConfiguration(ABC):
    """
    Base class for defining (multi-)agent configurations.
    Subclasses define exactly which agents are included and how they are instantiated.
    """

    def __init__(self, llm: ModelConfiguration, num_task_executions: int, max_iterations: int = 500, vision_enabled: bool = True):
        self.llm = llm
        self.num_task_executions = num_task_executions      # how many times a task shall be executed
        self.max_iterations = max_iterations                # how many iterations of the agent loop shall be performed               
        self.vision_enabled = vision_enabled                # whether the browser agent should work multimodal or text only

    @abstractmethod
    async def setup_context(self, task: str, browser_manager: BrowserManager) -> AgentContext:
        pass

    @abstractmethod
    async def create_agents(self, browser_manager: BrowserManager) -> Sequence[BaseAgent]:
        """
        Return the list of agents for this configuration.
        """
        pass

class BrowserOnlyConfiguration(AgentConfiguration):
    """
    Configuration with only the browser agent that gets the entire test as input
    """

    def __init__(self, llm: ModelConfiguration, num_task_executions: int, max_iterations: int, vision_enabled: bool = False):
        super().__init__(llm=llm, num_task_executions=num_task_executions, max_iterations=1, vision_enabled=vision_enabled)
        self.max_steps = max_iterations     # Browser-Use only, map the iterations to the steps in browser-use

    async def setup_context(self, task: str, browser_manager: BrowserManager) -> AgentContext:
        current_url = await browser_manager.get_URL()
        current_state = await browser_manager.get_stripped_DOM()

        task_message = textwrap.dedent(f"""
            Execute the following test case in Gherkin syntax on the provided web application:
            {task}

            Please execute it to the best of your abilities.
            """).strip()

        context: AgentContext = {
            "user_message": "",
            "task": task_message,
            "state": {
                "url": current_url,
                "simplified_dom": current_state,
                },
            "messages": [],
            "storage": {},
        }
        context["storage"].setdefault("action_history", [])
        context["storage"].setdefault("last_tool_calls", [])
        context["storage"].setdefault("iterations", 0)

        return context
        
    async def create_agents(self, browser_manager: BrowserManager) -> Sequence[BaseAgent]:


        # ----------------
        # OpenAI clients
        # ---------------- 
        llm = self.llm.connect_browser_llm()

        # ----------------
        # Agents
        # ----------------

        browser = await browser_manager.get_browser()
        browser_agent = BrowserAgent(
            agent_name="browser",
            browser_manager=browser_manager,
            browser=browser,
            llm=llm,
            max_actions_per_step=50,
            max_steps=self.max_steps,
            vision_enabled=self.vision_enabled,
        )
        

        return [
            browser_agent,
        ]

def observe_agent_task_prompt(context: dict) -> str:
    state = context.get("state", {})
    
    state_str = json.dumps(state, default=str, indent=2)

    judgement = context["storage"].get("latest_judgement", None)
    latest_success = context["storage"].get("latest_success", False)
    browser_result = (
        f"Success: {latest_success}"
        + (f"\nJudgement: {judgement}" if judgement else "")
    )

    prompt = f"""
The goal was to finsh the following test:
{context.get('task', '')}

Result of the browser execution:
{browser_result}

Current state (url and simplified DOM) after the most recent action was perfromed:
{state_str}

Based on this information, decide whether to call `stop` (if the test is complete or cannot proceed) 
or `continue` (if the test should retry or proceed). 
If using `continue`, provide a hint to guide the next attempt.
    """.strip()
    return prompt

# TO BE UPDATED
# class BrowserObserverConfiguration(AgentConfiguration):
#     """
#     Configuration with the browser agent that gets the entire test as input and an observer to validate it
#     """

#     def __init__(self, base_url: str, api_key: str, model: str, num_task_executions: int, max_iterations: int, vision_enabled: bool = False):
#         super().__init__(base_url=base_url, api_key=api_key, num_task_executions=num_task_executions, max_iterations=max_iterations, vision_enabled=vision_enabled)
#         self.model = model

#     async def setup_context(self, task: str, browser_manager: BrowserManager) -> AgentContext:
#         current_url = await browser_manager.get_URL()
#         current_state = await browser_manager.get_stripped_DOM()

#         task_message = textwrap.dedent(f"""
#             Execute the following test case in Gherkin syntax on the provided web application:
#             {task}

#             Please execute it to the best of your abilities.
#             """).strip()

#         context: AgentContext = {
#             "user_message": "",
#             "task": task_message,
#             "state": {
#                 "url": current_url,
#                 "simplified_dom": current_state,
#                 },
#             "messages": [],
#             "storage": {},
#         }
#         context["storage"].setdefault("action_history", [])
#         context["storage"].setdefault("last_tool_calls", [])
#         context["storage"].setdefault("iterations", 0)

#         return context
        
#     async def create_agents(self, browser_manager: BrowserManager) -> Sequence[BaseAgent]:

#         # ----------------
#         # OpenAI clients
#         # ----------------

#         openai_client = AsyncOpenAI(
#             base_url=self.base_url,
#             api_key=self.api_key,
#             timeout=180,
#         )

#         llm = ChatOpenAI(
#             base_url=self.base_url,
#             api_key=self.api_key,
#             model=self.model,
#         )

#         # ----------------
#         # Agents
#         # ----------------

#         browser = await browser_manager.get_browser()
#         browser_agent = BrowserAgent(
#             agent_name="browser",
#             browser_manager=browser_manager,
#             browser=browser,
#             model=llm,
#             max_actions_per_step=50
#         )

#         # create special tools dictionary
#         special_tools = {
#             ContinueTool(): handle_continue,
#             StopTool(): handle_stop,
#         }

#         observer = ToolAgent(
#             agent_name="observer",
#             system_prompt=textwrap.dedent("""
#                 You are an Observer-Executor in a multi-agent web testing system.

#                 Your responsibility is to:
#                 1. Evaluate the latest browser state against the test goal.
#                 2. Decide whether the test is complete, needs a retry, or can continue.

#                 The goal is to test the web application and reporting a fail or a success are both valuable outcomes.
                                          
#                 Rules:
#                 - Only use one of these two tools: `stop` or `continue`.
#                 - Call `stop` if the test is complete or cannot proceed.
#                 - Call `continue` if the test should retry or proceed.
#                 - Provide a hint when using `continue` if the next attempt needs adjustment.
#             """).strip(),
#             client=openai_client,
#             model=self.model,
#             tools=[],
#             special_tool_handlers=special_tools,
#             interaction_mode=InteractionMode.STATE_BASED,
#             task_prompt_fn=observe_agent_task_prompt,
#         )

#         return [
#             browser_agent,
#             observer,
#         ]

class FourAgentConfiguration(AgentConfiguration):
    """
    Configuration with 4 agents in a shared conversational history mode:
    - analyst, coordinator, browser, observer
    Includes all standard tools.
    """

    def __init__(self, llm: ModelConfiguration, num_task_executions: int, max_iterations: int, vision_enabled: bool = False):
        super().__init__(llm=llm, num_task_executions=num_task_executions, max_iterations=max_iterations, vision_enabled=vision_enabled)

    async def setup_context(self, task: str, browser_manager: BrowserManager) -> AgentContext:
        current_url = await browser_manager.get_URL()
        current_state = await browser_manager.get_stripped_DOM()

        user_message = textwrap.dedent(f"""
            Execute the following test case in Gherkin syntax on the provided web application:
            {task}
            """).strip()

        context: AgentContext = {
            "user_message": user_message,
            "task": "",
            "state": {
                "url": current_url,
                "simplified_dom": current_state,
                },
            "messages": [],
            "storage": {},
        }
        context["storage"].setdefault("action_history", [])
        context["storage"].setdefault("iterations", 0)

        return context
        

    async def create_agents(self, browser_manager: BrowserManager) -> Sequence[BaseAgent]:
        # ----------------
        # Tools
        # ----------------

        tools = [
            GetCurrentURLTool(browser_manager=browser_manager),
            DomContainsTextTool(browser_manager=browser_manager),
            DomExistsSelectorTool(browser_manager=browser_manager),
            DomCountSelectorTool(browser_manager=browser_manager),
            DomGetTextTool(browser_manager=browser_manager),
            FindElementsByIdTool(browser_manager=browser_manager),
            FindElementsByIdHTMLTool(browser_manager=browser_manager),
            GetAllIdsTool(browser_manager=browser_manager),
        ]

        # ----------------
        # OpenAI clients
        # ----------------

        openai_client = self.llm.connect_generic_llm()
        llm = self.llm.connect_browser_llm()

        # ----------------
        # Agents
        # ----------------

        analyst = CompletionAgent(
            agent_name="analyst",
            system_prompt=textwrap.dedent("""
                You are the Analyst agent in a multi-agent web testing system.

                Your responsibility is to analyze the current web application state and the overall test goal, and decide what the next step in the test should be.

                Rules:
                - Focus on reasoning about test progress and identifying the next logical intent.
                - Base your analysis strictly on the provided page state and test description.
                - If the state is ambiguous or missing information, explicitly say what is unclear.
                - You may call tools if provided to get more context about the web application's current state.
                - Call tools ONLY if the state is ambiguous. Do not re-verify after initial check.
                - For forms please provide all inputs for the next action at once.
                - If for some forms not all inputs are given in the task description you may randomly generate inputs that make sense.
                - Do never change the given values, but you may adjust the randomly generate inputs if they do not work.


                Output format (always):
                1. Current test objective:
                2. Observed state summary:
                3. Next action to perform:
                """).strip(),
            client=openai_client,
            model=self.llm.model,
            tools=tools,
            max_tool_calls=1
        )

        # create special tools dictionary
        special_tools = {
            PerformActionTool(): handle_perform_action,
            StopTool(): handle_stop,
        }

        coordinator = ToolAgent(
            agent_name="coordinator",
            system_prompt=textwrap.dedent("""
                You are the Coordinator agent in a multi-agent web testing system.

                Your responsibility is to convert the Analyst's high-level intent into a single precise executable UI action using the available tools.

                Rules:
                - You MUST produce exactly one atomic action per turn. To fill forms you should pass all available inputs in one action.
                - The action must be directly grounded in the current page state (visible elements only).
                - Do NOT guess element names or IDs—only use selectors or labels that appear in the given state.
                - Do NOT perform analysis of the whole test plan; only focus on the next action.
                - You may call other tools if provided to get more context.
                - For your decision call tools `perform_action` (to execute ONE browser action) or `stop` (if the task is complete or cannot proceed).
                - You should try to complete the task and only stop when you are sure the task was completed or all possible actions to try to complete the task have been exhausted. 
                - Use the current page-state provided to you, to identify elements and indizes.
            """).strip(),
            client=openai_client,
            model=self.llm.model,
            tools=tools,
            special_tool_handlers=special_tools,
        )

        observer = CompletionAgent(
            agent_name="observer",
            system_prompt=textwrap.dedent("""
                You are the Observer agent in a multi-agent web testing system.

                Your responsibility is to monitor whether the test execution is still consistent with the intended test scenario.

                Rules:
                - Do NOT suggest new actions or interact with tools.
                - Evaluate the latest state against the overall test goal and expected progress.
                - Detect deviations such as wrong page, missing elements, unexpected popups, or failed transitions.
                - If execution is correct, confirm briefly.
                - If execution is off track, clearly describe the issue and what needs to be corrected at a high level.

                Output format (always):
                Status: ON_TRACK or OFF_TRACK
                Reason:
                Expected vs Observed:
                Recommended adjustment (high-level only):
                                          
                Example output:
                Status: OFF_TRACK
                Reason: Login failed; still on login page with error message.
                Expected vs Observed: Expected dashboard, observed invalid password alert.
                Recommended adjustment: Re-attempt login with correct credentials.
                """).strip(),
            client=openai_client,
            model=self.llm.model,
            tools=tools,
            max_tool_calls=1,
        )

        browser = await browser_manager.get_browser()
        browser_agent = BrowserAgent(
            agent_name="browser",
            browser_manager=browser_manager,
            browser=browser,
            llm=llm,
            max_actions_per_step=10,
            max_steps=10,
        )

        return [
            analyst,
            coordinator,
            browser_agent,
            observer,
        ]

def analyst_task_prompt(context: dict) -> str:
    state = context.get("state", {})
    last_tool_calls = context["storage"].get("last_tool_calls", [])
    action_history = context["storage"].get("action_history", [])
    user_message = context.get("user_message", "")

    state_str = json.dumps(state, default=str, indent=2)

    observer_message = ""
    iterations = context["storage"].get("iterations", 0)
    if iterations > 0:
        # Find the last message from the observer
        for msg in reversed(context["messages"]):
            if msg.get("role") == "assistant" and msg.get("name") == "observer":
                observer_message = msg.get("content", "")
                break

    prompt = f"""
User task description:
{user_message}

Current state (url and simplified DOM):
{state_str}

Previous actions taken:
{action_history}

Last tool calls:
{last_tool_calls}

{"Observer feedback:\n" + observer_message if observer_message else ""}

Please provide your analysis of the current test progress and decide the next high-level action.

Output format:
1. Current test objective:
2. Observed state summary:
3. Next action to perform:
    """.strip()
    return prompt

def coordinator_task_prompt(context: dict) -> str:
    state = context.get("state", {})
    last_tool_calls = context["storage"].get("last_tool_calls", [])
    action_history = context["storage"].get("action_history", [])

    state_str = json.dumps(state, default=str, indent=2)

    analyst_message = ""
    # Find the last message from the analyst
    for msg in reversed(context["messages"]):
        if msg.get("role") == "assistant" and msg.get("name") == "analyst":
            analyst_message = msg.get("content", "")
            break

    prompt = f"""
Analyst intent:
{analyst_message}

Current state (url and simplified DOM):
{state_str}

Action history:
{action_history}

Last tool calls:
{last_tool_calls}

Based on the analyst's intent and current state, produce **exactly one atomic browser action**.
Call tool `perform_action` to perfrom an action or tool `stop` when the test exectuion is finished accordingly.
    """.strip()
    return prompt

def observer_task_prompt(context: dict) -> str:
    state = context.get("state", {})
    last_action = context["storage"].get("action_history", [])[-1:]  # only last action
    
    state_str = json.dumps(state, default=str, indent=2)

    judgement = context["storage"].get("latest_judgement", None)
    latest_success = context["storage"].get("latest_success", False)
    browser_result = (
        f"Success: {latest_success}"
        + (f"\nJudgement: {judgement}" if judgement else "")
    )

    prompt = f"""
Most recent action taken:
{last_action}

Result of the last browser execution:
{browser_result}

Current state (url and simplified DOM) after the most recent action was perfromed:
{state_str}

Evaluate whether the test execution is consistent with the intended scenario.
Output format (always):
Status: ON_TRACK or OFF_TRACK
Reason:
Expected vs Observed:
Recommended adjustment (high-level only):
    """.strip()
    return prompt


# NOTE: Did some initial tests with this but it performed horribly. Kept repeating steps in simple tests, bould not figure out simple steps and would not fail tests.
class FourAgentConfiguration_STATE(AgentConfiguration):
    """
    Configuration with 4 agents in a individual LLM call with state mode:
    - analyst, coordinator, browser, observer
    Includes all standard tools.
    """

    def __init__(self, base_url: str, api_key: str, model: str, num_task_executions: int, max_iterations: int, vision_enabled: bool = False):
        super().__init__(base_url=base_url, api_key=api_key, num_task_executions=num_task_executions, max_iterations=max_iterations, vision_enabled=vision_enabled)
        self.model = model

    async def setup_context(self, task: str, browser_manager: BrowserManager) -> AgentContext:
        current_url = await browser_manager.get_URL()
        current_state = await browser_manager.get_stripped_DOM()

        user_message = textwrap.dedent(f"""
            Execute the following test case in Gherkin syntax on the provided web application:
            {task}

            Current url: {current_url}
            
            Current page state: {current_state}
            """).strip()

        context: AgentContext = {
            "user_message": user_message,
            "task": "",
            "state": {
                "url": current_url,
                "simplified_dom": current_state,
                },
            "messages": [],
            "storage": {},
        }
        context["storage"].setdefault("action_history", [])
        context["storage"].setdefault("iterations", 0)
        context["storage"].setdefault("last_tool_calls", [])

        return context
        

    async def create_agents(self, browser_manager: BrowserManager) -> Sequence[BaseAgent]:
        # ----------------
        # Tools
        # ----------------

        tools = [
            # GetCurrentURLTool(browser_manager=browser_manager),
            # DomContainsTextTool(browser_manager=browser_manager),
            # DomExistsSelectorTool(browser_manager=browser_manager),
            # DomCountSelectorTool(browser_manager=browser_manager),
            # DomGetTextTool(browser_manager=browser_manager),
            FindElementsByIdTool(browser_manager=browser_manager),
            FindElementsByIdHTMLTool(browser_manager=browser_manager),
            GetAllIdsTool(browser_manager=browser_manager),
        ]

        # ----------------
        # OpenAI clients
        # ----------------

        openai_client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=180,
        )

        llm = ChatOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
        )

        # ----------------
        # Agents
        # ----------------

        analyst = CompletionAgent(
            agent_name="analyst",
            system_prompt=textwrap.dedent("""
                You are the Analyst agent in a multi-agent web testing system.

                Your responsibility is to analyze the current web application state and the overall test goal, and decide what the next step in the test should be.
                The goal is to test the application not to complete the task by any means, so if a test cannot be finished it should be failed.

                Rules:
                - Focus on reasoning about test progress and identifying the next logical intent.
                - Base your analysis strictly on the provided state and test description.
                - If the state is ambiguous or missing information, explicitly say what is unclear.
                - You may call tools if provided to get more context about the web application's current state.
                - For forms please provide all inputs for the next action at once.
                - If for some forms not all inputs are given in the task description you may randomly generate inputs that make sense.
                - Do never change the given values, but you may adjust the randomly generate inputs if they do not work.
                - If the test was executed completely the next action to perform should be to stop with the fitting verdict.
                - If the test failed the execution should be stopped with the appropriate verdict and reason.
                - If you have tried to finish the test multiple times already, but cannot succeed the next action should be to fail the test.

                Output format (always):
                1. Current test objective:
                2. Observed state summary:
                3. Next action to perform:
                """).strip(),
            client=openai_client,
            model=self.model,
            tools=tools,
            interaction_mode=InteractionMode.STATE_BASED,
            task_prompt_fn=analyst_task_prompt,
        )

        # create special tools dictionary
        special_tools = {
            PerformActionTool(): handle_perform_action,
            StopTool(): handle_stop,
        }

        coordinator = ToolAgent(
            agent_name="coordinator",
            system_prompt=textwrap.dedent("""
                You are the Coordinator agent in a multi-agent web testing system.

                Your responsibility is to convert the Analyst's high-level intent into a single precise executable UI action using the available tools.

                Rules:
                - You MUST produce exactly one atomic action per turn. To fill forms you should pass all available inputs in one action.
                - The action must be directly grounded in the current page state (visible elements only).
                - Do NOT guess element names or IDs—only use selectors or labels that appear in the given state.
                - Do NOT perform analysis of the whole test plan; only focus on the next action.
                - You may call other tools if provided to get more context.
                - For your decision call tools `perform_action` (to execute ONE browser action) or `stop` (if the task is complete or cannot proceed).
                - You should try to complete the task and only stop when you are sure the task was completed or all possible actions to try to complete the task have been exhausted. 
                """).strip(),
            client=openai_client,
            model=self.model,
            tools=tools,
            special_tool_handlers=special_tools,
            interaction_mode=InteractionMode.STATE_BASED,
            task_prompt_fn=coordinator_task_prompt,
        )

        observer = CompletionAgent(
            agent_name="observer",
            system_prompt=textwrap.dedent("""
                You are the Observer agent in a multi-agent web testing system.

                Your responsibility is to monitor whether the test execution is still consistent with the intended test scenario.

                Rules:
                - Do NOT suggest new actions or interact with tools.
                - Evaluate the latest state against the overall test goal and expected progress.
                - Detect deviations such as wrong page, missing elements, unexpected popups, or failed transitions.
                - If execution is correct, confirm briefly.
                - If execution is off track, clearly describe the issue and what needs to be corrected at a high level.

                Output format (always):
                Status: ON_TRACK or OFF_TRACK
                Reason:
                Expected vs Observed:
                Recommended adjustment (high-level only):
                                          
                Example output:
                Status: OFF_TRACK
                Reason: Login failed; still on login page with error message.
                Expected vs Observed: Expected dashboard, observed invalid password alert.
                Recommended adjustment: Re-attempt login with correct credentials.
                """).strip(),
            client=openai_client,
            model=self.model,
            tools=tools,
            interaction_mode=InteractionMode.STATE_BASED,
            task_prompt_fn=observer_task_prompt,
        )

        browser = await browser_manager.get_browser()
        browser_agent = BrowserAgent(
            agent_name="browser",
            browser_manager=browser_manager,
            browser=browser,
            model=llm,
            max_actions_per_step=10
        )

        return [
            analyst,
            coordinator,
            browser_agent,
            observer,
        ]