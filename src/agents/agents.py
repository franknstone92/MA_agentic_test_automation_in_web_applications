import json
import os
import textwrap
import logging

from typing import TypedDict, Literal, Any, Optional, Callable, Awaitable, NotRequired, cast
from abc import ABC, abstractmethod
from typing import Sequence
from enum import Enum

from agents.browser_manager import BrowserManager

from browser_use import Browser, Agent 
from browser_use.llm.base import BaseChatModel
from browser_use.agent.views import AgentHistoryList, Path

from openai import NOT_GIVEN, AsyncOpenAI, BadRequestError
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionAssistantMessageParam, ChatCompletionMessageToolCall, ChatCompletionToolMessageParam

from agents.tools import Tool


class AgentDecision(TypedDict):
    type: Literal["continue", "stop"]
    payload: Optional[str | dict[str, Any]]

class AgentContext(TypedDict):
    user_message: str
    task: str
    state: dict[str, Any]
    messages: list[ChatCompletionMessageParam]
    storage: dict[str, Any]

SpecialToolHandler = Callable[[dict[str, Any], AgentContext, list[ChatCompletionMessageParam], str], Awaitable[Optional[AgentDecision]]]

class InteractionMode(Enum):
    SHARED_HISTORY = "shared_history" # conversational cooperation mode
    STATE_BASED = "state_based" # individual LLM calls with the current state

class BaseAgent(ABC):
    """
    Base interface for all LLM-based agents.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        tools: Sequence[Tool] | None = None,
        interaction_mode: InteractionMode = InteractionMode.SHARED_HISTORY,
        task_prompt_fn: Callable[[AgentContext], str] | None = None,
    ):
        self.tools = tools or []
        self.system_prompt = system_prompt
        self.agent_name = agent_name
        self.interaction_mode = interaction_mode
        self.task_prompt_fn = task_prompt_fn

        if (
            interaction_mode is InteractionMode.STATE_BASED
            and task_prompt_fn is None
        ):
            raise ValueError("STATE_BASED mode requires task_prompt_fn")

    @abstractmethod
    async def decide(
        self,
        context: AgentContext,
    ) -> AgentDecision:
        """
        Makes one decision:
        - request a tool
        - return an action
        - stop
        """
        pass

    # ----------------
    # Tool schema
    # ----------------

    def _openai_tools(self, include_tools: list[str] | None = None) -> list[dict] | None:
        if not self.tools:
            return None

         # filter tools if include_tools is given
        tools_to_use = self.tools
        if include_tools is not None:
            tools_to_use = [tool for tool in self.tools if tool.name in include_tools]

        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools_to_use
        ]
    
    async def call_llm(
        self,
        client: AsyncOpenAI,
        model: str,
        temperature: float,
        context: AgentContext,
        messages: list[ChatCompletionMessageParam],
        required_tools: bool = False,
        allowed_tools: list[str] | None = None,
    ) -> ChatCompletionMessage | None:
        
        try:
            tools_to_pass = self._openai_tools(include_tools=allowed_tools) if self.tools else None
            tool_choice = "required" if required_tools and tools_to_pass else "auto"

            # with open("llm_calls.log", "a", encoding="utf-8") as f:
            #     f.write(f"==================================================================================\n")
            #     f.write(f"==================================================================================\n")
            #     f.write(f"== CALLING LLM: {self.agent_name} ==\n")
            #     f.write(json.dumps(messages, indent=2, default=str))
            #     f.write("\n\n")

            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                tools=tools_to_pass,
                tool_choice=tool_choice,
                timeout=60,  # seconds
            )

            usage_dict = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            context["storage"].setdefault("token_usage", []).append({
                "agent": self.agent_name,
                "usage": usage_dict,
            })

            message = response.choices[0].message
            return message
        except BadRequestError as e:
            print(f"[LLM Error] Bad request: {e}")
        except Exception as e:
            print(f"[LLM Error] Unexpected: {e}")

    def build_messages(self, context: AgentContext) -> list[ChatCompletionMessageParam]:
        if self.interaction_mode is InteractionMode.SHARED_HISTORY:
            return self._build_shared_history_messages(context)

        return self._build_state_based_messages(context)

    def _build_shared_history_messages(self, context: AgentContext) -> list[ChatCompletionMessageParam]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": context['user_message']},
        ]
        state = context.get("state")
        if state:
            messages.append({
                "role": "user",
                "content": f"Current page state:\n{json.dumps(state, indent=2, default=str)}"
            })

        messages.extend(context["messages"])
        return messages

    def _build_state_based_messages(self, context: AgentContext) -> list[ChatCompletionMessageParam]:
        user = {
            "role": "user",
            "content": self.task_prompt_fn(context),
        }
        context["messages"].append(user)

        return [
            {"role": "system", "content": self.system_prompt},
            user,
        ]

    async def decide_generic(
        self,
        client: AsyncOpenAI,
        model: str,
        temperature: float,
        context: AgentContext,
        required_tools: bool = False,
        max_tool_calls: int = 10,
        special_tool_handlers: dict[str, SpecialToolHandler] | None = None,
    ) -> AgentDecision:
        context["storage"].setdefault("last_tool_calls", [])
        context["storage"]["last_tool_calls"] = []

        messages = self.build_messages(context)

        special_tool_handlers = special_tool_handlers or {}

        allowed_tools = None
        tool_calls = 0
        while True:
            if tool_calls >= max_tool_calls:
                if required_tools and special_tool_handlers:
                    allowed_tools = list(special_tool_handlers.keys())  # only allow special tools
                else:
                    allowed_tools = []  # no tools allowed anymore

            message = await self.call_llm(
                client=client,
                model=model,
                messages=messages,
                temperature=temperature,
                context=context,
                required_tools=required_tools,
                allowed_tools=allowed_tools,
            )

            if not message:
                return AgentDecision(type="stop", payload="No message returned from LLM call")

            # ---- No tool call
            if not message.tool_calls:
                if required_tools:
                    return AgentDecision(type="stop", payload="Expected a tool call but none was produced")

                # Normal response
                content = (message.content or "").strip()
                context["messages"].append({
                    "role": "assistant", 
                    "content": content, 
                    "name": self.agent_name,
                })

                return AgentDecision(type="continue", payload={"message": content})

            # ---- Tool call exists 
            assistant_message = cast(
                ChatCompletionAssistantMessageParam,
                message.model_dump(exclude_unset=True)
            )
            assistant_message["name"] = self.agent_name

            messages.append(assistant_message)
            context["messages"].append(assistant_message)

            # ---- Tool call(s) exist
            for tool_call in message.tool_calls:
                assert isinstance(tool_call, ChatCompletionMessageToolCall)
                tool_name = tool_call.function.name
                args_str = tool_call.function.arguments
                args = json.loads(args_str)

                if tool_name in special_tool_handlers:
                    # ignore any other tool calls in the same message
                    decision = await special_tool_handlers[tool_call.function.name](args, context, messages, tool_call.id)
                    if decision:
                        # Append stub results for any remaining tool calls that won't be processed,
                        # so the message history stays valid for other agents using shared context.
                        remaining = message.tool_calls[message.tool_calls.index(tool_call) + 1:]
                        for remaining_call in remaining:
                            stub = ChatCompletionToolMessageParam(
                                role="tool",
                                content="IGNORED: You called multiple special tools in one response. Only the first was executed. You must call exactly one special tool per response.",
                                tool_call_id=remaining_call.id,
                            )
                            context["messages"].append(stub)
                            messages.append(stub)

                        return decision
                    break  # stop processing remaining tool calls  

                

                tool_to_call = next((t for t in self.tools if t.name == tool_name), None)
                if not tool_to_call:
                    print("UNKNOWN TOOL CALLED:" + tool_name + " by " + self.agent_name)
                    path = "PetClinic_FourAgentConfiguration/1_pke_gpt-4o-mini_V_1_20260402_225404/logs.txt"
                    new_path = os.path.join(os.path.dirname(path), "unknown_tool_used.txt")
                    os.makedirs(os.path.dirname(new_path), exist_ok=True)
                    with open(new_path, "w", encoding="utf-8") as f:
                        f.write(self.agent_name + " called unknown tool: " + tool_name)
                    
                    return AgentDecision(type="stop", payload=f"Unknown tool: {tool_name}")
                
                tool_result = await tool_to_call.run(json.loads(args_str))
                tool_calls += 1

                tool_message = ChatCompletionToolMessageParam(
                    role="tool", 
                    content=f"{tool_result}",
                    tool_call_id=tool_call.id,
                )
                context["messages"].append(tool_message)

                if self.interaction_mode is InteractionMode.SHARED_HISTORY:
                    messages.append(tool_message)
                elif self.interaction_mode is InteractionMode.STATE_BASED:
                    messages = self.build_messages(context)

                context["storage"].setdefault("last_tool_calls", []).append({
                    "name": tool_name,
                    "arguments": args_str,
                    "result": f"{tool_result}",
                })

def set_browser_use_log_file(logger: logging.Logger, filename: str):
    """Redirect all browser-use logs to a specific file."""
    root_logger = logging.getLogger('browser_use')

    # remove old file handlers from both loggers
    for log in [logger, root_logger]:
        for handler in list(log.handlers):
            if isinstance(handler, logging.FileHandler):
                log.removeHandler(handler)
                handler.close()

    # create and add a new file handler to both
    file_handler = logging.FileHandler(filename, mode="a", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    root_logger.addHandler(file_handler)


class BrowserAgent(BaseAgent):
    """
    A BrowserAgent that executes actions in a browser-use agent.
    """

    def __init__(
        self,
        *,
        agent_name: str,
        browser_manager: BrowserManager,
        browser: Browser,
        llm: BaseChatModel,
        tools: Sequence[Tool] | None = None,
        max_actions_per_step: int = 10,
        max_steps: int = 500,
        vision_enabled: bool = False,

    ):
        super().__init__(agent_name=agent_name, system_prompt=None, tools=tools)
        self.browser_manager = browser_manager
        self.browser = browser
        self.llm = llm
        self.max_actions_per_step = max_actions_per_step
        self.max_steps = max_steps
        self.vision_enabled = vision_enabled

        # Internal stop flag
        self._stop_state = {"stop": False}
        self._screenshots_path = ""
        self._step = 0

    def task_prompt(self, context: AgentContext) -> str:
        return textwrap.dedent(f"""
            Only perform the task you are given.

            TASK: {context['task']}

            After you are done with this task you can stop and give up control of the browser.
            Do not perform any tasks beyond what you where asked to do.
        """).strip()

    # ----------------
    # Step callback for the agent
    # ----------------

    async def _step_callback(self, browser_state, agent_output, step_index):
        # Optionally, log or inspect each step
        print(f"[BrowserAgent] Step {step_index}: last action = {getattr(agent_output, 'actions', None)}")
        
        await self.browser_manager.screenshot(f"{self._screenshots_path}/step_{self._step}_{step_index}.png")

        # Stop after a fixed number of steps or implement more complex logic
        if step_index >= self.max_actions_per_step:
            self._stop_state["stop"] = True

    async def _should_stop(self) -> bool:
        return self._stop_state["stop"]

    # ----------------
    # Decision logic
    # ----------------

    async def decide(self, context: AgentContext) -> AgentDecision:
        """
        Execute the browser action described in context['task'].
        Stops automatically when the action is done or max steps exceeded.
        Returns the final action result as payload.
        """
        self._stop_state["stop"] = False

        task = self.task_prompt(context)

        self._screenshots_path = context["storage"]["screenshots_path"] if context["storage"]["screenshots_path"] else "."
        self._step = context["storage"]["iterations"] if context["storage"]["iterations"] else 0

        agent = Agent(
            task=task,
            browser=self.browser,
            llm=self.llm,
            max_actions_per_step=self.max_actions_per_step,
            max_failures=1,
            register_new_step_callback=self._step_callback,
            register_should_stop_callback=self._should_stop,
            use_vision = self.vision_enabled,
        )
        
        if context["storage"]["logs_path"]:
            set_browser_use_log_file(agent.logger, context["storage"]["logs_path"])
            
        history: AgentHistoryList = await agent.run(max_steps=self.max_steps)

        usage_dict = {
            "prompt_tokens": history.usage.total_prompt_tokens,
            "completion_tokens": history.usage.total_completion_tokens,
            "total_tokens": history.usage.total_tokens,
        }
        context["storage"].setdefault("token_usage", []).append({
            "agent": self.agent_name,
            "usage": usage_dict,
        })

        history_str = "\n".join(str(item) for item in history.history[-1].result)
        
        latest_result = history.history[-1].result[-1]

        context["storage"]["latest_success"] = bool(latest_result.is_done and latest_result.success)
        if latest_result.judgement is not None:
            try:
                context["storage"]["latest_judgement"] = json.dumps(latest_result.judgement, default=str, indent=2)
            except Exception:
                context["storage"]["latest_judgement"] = None
        else:
            context["storage"]["latest_judgement"] = None

        current_state = await self.browser.get_state_as_text()
        url = await self.browser.get_current_page_url() 
        context["state"] = {
            "url": url,
            "simplified_dom": current_state,
        }

        state_str = json.dumps(context["state"], default=str, indent=2)
        message_context=textwrap.dedent(f"""
                Execution result: {history_str},

                Current state: {state_str} 
                """).strip()

        context["messages"].append({
            "role": "assistant", 
            "content": message_context,
            "name": self.agent_name,
        })

        return AgentDecision(
            type="continue",
            payload=history_str
        )

class CompletionAgent(BaseAgent):
    def __init__(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        client: AsyncOpenAI,
        model: str,
        temperature: float = 0.2,
        tools: Sequence[Tool] | None = None,
        interaction_mode: InteractionMode = InteractionMode.SHARED_HISTORY,
        task_prompt_fn: Callable[[AgentContext], str] | None = None,
        max_tool_calls: int = 10,
    ):
        super().__init__(
            agent_name=agent_name,
            system_prompt=system_prompt,
            tools=tools,
            interaction_mode=interaction_mode, 
            task_prompt_fn=task_prompt_fn
        )
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tool_calls = max_tool_calls

    async def decide(self, context: AgentContext) -> AgentDecision:
        return await self.decide_generic(
            client=self.client,
            model=self.model,
            temperature=self.temperature,
            context=context,
            required_tools=False,
            max_tool_calls=self.max_tool_calls
        )

class ToolAgent(BaseAgent):
    def __init__(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        client: AsyncOpenAI,
        model: str,
        temperature: float = 0.2,
        tools: list[Tool] | None = None,
        special_tool_handlers: dict[Tool, SpecialToolHandler] | None = None,
        interaction_mode: InteractionMode = InteractionMode.SHARED_HISTORY,
        task_prompt_fn: Callable[[AgentContext], str] | None = None,
    ):
        # merge special tools with provided tools
        merged_tools = [*special_tool_handlers.keys()] if special_tool_handlers else []
        merged_tools.extend(tools or [])

        super().__init__(
            agent_name=agent_name, 
            system_prompt=system_prompt, 
            tools=merged_tools, 
            interaction_mode=interaction_mode, 
            task_prompt_fn=task_prompt_fn
        )
        self.client = client
        self.model = model
        self.temperature = temperature

        # map tool names to handlers
        self.special_tool_handlers = {tool.name: handler for tool, handler in (special_tool_handlers or {}).items()}

    async def decide(self, context: AgentContext) -> AgentDecision:
        return await self.decide_generic(
            client=self.client,
            model=self.model,
            temperature=self.temperature,
            context=context,
            required_tools=True,
            special_tool_handlers=self.special_tool_handlers,
        )
