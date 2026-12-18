"""Extended OpenAI Conversation agent entity."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from openai._exceptions import OpenAIError
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
import yaml

from homeassistant.components import conversation
from homeassistant.components.conversation import (
    ChatLog,
    ConversationEntity,
    ConversationEntityFeature,
    ConversationInput,
    ConversationResult,
    async_get_chat_log,
)
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import ATTR_NAME, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError, TemplateError
from homeassistant.helpers import (
    device_registry as dr,
    entity_registry as er,
    intent,
    template,
)
from homeassistant.helpers.chat_session import async_get_chat_session
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import ExtendedOpenAIConfigEntry
from .const import (
    CONF_ATTACH_USERNAME,
    CONF_CHAT_MODEL,
    CONF_CONTEXT_THRESHOLD,
    CONF_CONTEXT_TRUNCATE_STRATEGY,
    CONF_CUSTOM_HEADERS,
    CONF_FUNCTIONS,
    CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    CONF_MAX_TOKENS,
    CONF_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_USE_TOOLS,
    DEFAULT_ATTACH_USERNAME,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CONF_FUNCTIONS,
    DEFAULT_CONTEXT_THRESHOLD,
    DEFAULT_CONTEXT_TRUNCATE_STRATEGY,
    DEFAULT_EMPTY_RESPONSE,
    DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
    DEFAULT_MAX_TOKENS,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_USE_TOOLS,
    DOMAIN,
    EVENT_CONVERSATION_FINISHED,
)
from .exceptions import (
    FunctionLoadFailed,
    FunctionNotFound,
    InvalidFunction,
    ParseArgumentsFailed,
    TokenLengthExceededError,
)
from .helpers import (
    build_custom_headers,
    extract_dsml_tool_calls,
    generate_session_id,
    get_function_executor,
)

_LOGGER = logging.getLogger(__name__)


def _ends_with_question(text: str | None) -> bool:
    """Return True if a reply ends with a question mark.

    Trailing whitespace, quotes, brackets and markdown emphasis are ignored,
    so replies like 'Which one?"' or 'Which one?**' still count.
    """
    if not text:
        return False
    stripped = text.rstrip().rstrip("\"'”’»)]*_`").rstrip()
    return stripped.endswith(("?", "？", "¿"))


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ExtendedOpenAIConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the OpenAI Conversation entities."""
    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != "conversation":
            continue

        async_add_entities(
            [ExtendedOpenAIAgentEntity(hass, config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class ExtendedOpenAIAgentEntity(
    ConversationEntity, conversation.AbstractConversationAgent
):
    """OpenAI conversation agent."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = ConversationEntityFeature.CONTROL

    def __init__(
        self,
        hass: HomeAssistant,
        entry: ExtendedOpenAIConfigEntry,
        subentry: ConfigSubentry,
    ) -> None:
        """Initialize the agent."""
        self.hass = hass
        self.entry = entry
        self.subentry = subentry
        self.history: dict[str, list[dict]] = {}
        self._session_ids: dict[str, str] = {}

        self.options = subentry.data
        self._attr_unique_id = subentry.subentry_id

        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenAI",
            model=self.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        self.client = entry.runtime_data

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return MATCH_ALL

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        """Process a sentence."""
        with (
            async_get_chat_session(self.hass, user_input.conversation_id) as session,
            async_get_chat_log(self.hass, session, user_input) as chat_log,
        ):
            return await self._async_handle_message(user_input, chat_log)

    async def _async_handle_message(
        self,
        user_input: ConversationInput,
        chat_log: ChatLog,
    ) -> ConversationResult:
        """Call the API."""
        exposed_entities = self.get_exposed_entities()

        conversation_id = chat_log.conversation_id
        if conversation_id in self.history:
            messages = self.history[conversation_id]
        else:
            user_input.conversation_id = conversation_id
            try:
                system_message = self._generate_system_message(
                    exposed_entities, user_input
                )
            except TemplateError as err:
                _LOGGER.error("Error rendering prompt: %s", err)
                intent_response = intent.IntentResponse(language=user_input.language)
                intent_response.async_set_error(
                    intent.IntentResponseErrorCode.UNKNOWN,
                    f"Sorry, I had a problem with my template: {err}",
                )
                return conversation.ConversationResult(
                    response=intent_response, conversation_id=conversation_id
                )
            messages = [system_message]
        user_message = {"role": "user", "content": user_input.text}
        if self.options.get(CONF_ATTACH_USERNAME, DEFAULT_ATTACH_USERNAME):
            user = user_input.context.user_id
            if user is not None:
                user_message[ATTR_NAME] = user

        messages.append(user_message)

        try:
            query_response = await self.query(user_input, messages, exposed_entities, 0)
        except OpenAIError as err:
            _LOGGER.error(err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Sorry, I had a problem talking to OpenAI: {err}",
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )
        except HomeAssistantError as err:
            _LOGGER.error(err, exc_info=err)
            intent_response = intent.IntentResponse(language=user_input.language)
            intent_response.async_set_error(
                intent.IntentResponseErrorCode.UNKNOWN,
                f"Something went wrong: {err}",
            )
            return conversation.ConversationResult(
                response=intent_response, conversation_id=conversation_id
            )

        content = query_response.message.content
        if content is None or not content.strip():
            # Some models return tool call markup only or an empty message.
            # Always answer with something instead of leaving the user with an
            # empty response.
            content = DEFAULT_EMPTY_RESPONSE
            query_response.message.content = content

        msg = query_response.message.model_dump(exclude_none=True)
        if msg.get("tool_calls") == []:
            msg.pop("tool_calls", None)
        messages.append(msg)
        self.history[conversation_id] = messages

        self.hass.bus.async_fire(
            EVENT_CONVERSATION_FINISHED,
            {
                "response": query_response.response.model_dump(),
                "user_input": user_input,
                "messages": messages,
                "agent_id": self.subentry.subentry_id,
            },
        )

        intent_response = intent.IntentResponse(language=user_input.language)
        intent_response.async_set_speech(content)

        # The conversation_id is returned either way, so the message history
        # (keyed on it) is kept. Only ask voice satellites to listen again when
        # the reply ends with a question, like Home Assistant's own LLM agents;
        # otherwise a satellite re-listens after every reply and loops on
        # background noise such as music.
        return conversation.ConversationResult(
            response=intent_response,
            conversation_id=conversation_id,
            continue_conversation=_ends_with_question(content),
        )

    def _generate_system_message(
        self, exposed_entities, user_input: conversation.ConversationInput
    ):
        raw_prompt = self.options.get(CONF_PROMPT, DEFAULT_PROMPT)
        prompt = self._async_generate_prompt(raw_prompt, exposed_entities, user_input)
        return {"role": "system", "content": prompt}

    def _async_generate_prompt(
        self,
        raw_prompt: str,
        exposed_entities,
        user_input: conversation.ConversationInput,
    ) -> str:
        """Generate a prompt for the user."""
        return template.Template(raw_prompt, self.hass).async_render(
            {
                "ha_name": self.hass.config.location_name,
                "exposed_entities": exposed_entities,
                "current_device_id": user_input.device_id,
            },
            parse_result=False,
        )

    def get_exposed_entities(self):
        states = [
            state
            for state in self.hass.states.async_all()
            if async_should_expose(self.hass, conversation.DOMAIN, state.entity_id)
        ]
        entity_registry = er.async_get(self.hass)
        exposed_entities = []
        for state in states:
            entity_id = state.entity_id
            entity = entity_registry.async_get(entity_id)

            aliases = []
            if entity and entity.aliases:
                aliases = entity.aliases

            exposed_entities.append(
                {
                    "entity_id": entity_id,
                    "name": state.name,
                    "state": self.hass.states.get(entity_id).state,
                    "aliases": aliases,
                }
            )
        return exposed_entities

    def _get_session_id(self, conversation_id: str | None) -> str:
        """Return the session id for a conversation, creating one if needed.

        A new session id is generated for every new conversation and reused
        while the same conversation is continued.
        """
        if conversation_id is None:
            return generate_session_id()
        if conversation_id not in self._session_ids:
            self._session_ids[conversation_id] = generate_session_id()
        return self._session_ids[conversation_id]

    def get_functions(self):
        try:
            function = self.options.get(CONF_FUNCTIONS)
            result = yaml.safe_load(function) if function else DEFAULT_CONF_FUNCTIONS
            if result:
                for setting in result:
                    function_executor = get_function_executor(
                        setting["function"]["type"]
                    )
                    setting["function"] = function_executor.to_arguments(
                        setting["function"]
                    )
            return result
        except (InvalidFunction, FunctionNotFound) as e:
            raise e
        except:
            raise FunctionLoadFailed()

    async def truncate_message_history(
        self, messages, exposed_entities, user_input: conversation.ConversationInput
    ):
        """Truncate message history."""
        strategy = self.options.get(
            CONF_CONTEXT_TRUNCATE_STRATEGY, DEFAULT_CONTEXT_TRUNCATE_STRATEGY
        )

        if strategy == "clear":
            last_user_message_index = None
            for i in reversed(range(len(messages))):
                if messages[i]["role"] == "user":
                    last_user_message_index = i
                    break

            if last_user_message_index is not None:
                del messages[1:last_user_message_index]
                # refresh system prompt when all messages are deleted
                messages[0] = self._generate_system_message(
                    exposed_entities, user_input
                )

    async def query(
        self,
        user_input: conversation.ConversationInput,
        messages,
        exposed_entities,
        n_requests,
    ) -> OpenAIQueryResponse:
        """Process a sentence."""
        model = self.options.get(CONF_CHAT_MODEL, DEFAULT_CHAT_MODEL)
        max_tokens = self.options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)
        top_p = self.options.get(CONF_TOP_P, DEFAULT_TOP_P)
        temperature = self.options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)
        use_tools = self.options.get(CONF_USE_TOOLS, DEFAULT_USE_TOOLS)
        context_threshold = self.options.get(
            CONF_CONTEXT_THRESHOLD, DEFAULT_CONTEXT_THRESHOLD
        )
        functions = list(map(lambda s: s["spec"], self.get_functions()))
        function_call = "auto"
        if n_requests == self.options.get(
            CONF_MAX_FUNCTION_CALLS_PER_CONVERSATION,
            DEFAULT_MAX_FUNCTION_CALLS_PER_CONVERSATION,
        ):
            function_call = "none"

        tool_kwargs = {"functions": functions, "function_call": function_call}
        if use_tools:
            tool_kwargs = {
                "tools": [{"type": "function", "function": func} for func in functions],
                "tool_choice": function_call,
            }

        if len(functions) == 0:
            tool_kwargs = {}

        _LOGGER.info("Prompt for %s: %s", model, json.dumps(messages))

        # Determine which token parameter to use based on model
        # Newer models (gpt-4o, gpt-5, o1, o3, etc.) require max_completion_tokens
        model_lower = model.lower()
        use_new_token_param = any(
            model_lower.startswith(prefix) or f"-{prefix}" in model_lower
            for prefix in ("gpt-4o", "gpt-5", "o1", "o3", "o4")
        )
        token_kwargs = {"max_completion_tokens": max_tokens} if use_new_token_param else {"max_tokens": max_tokens}

        custom_headers = build_custom_headers(
            self.entry.data.get(CONF_CUSTOM_HEADERS),
            self._get_session_id(user_input.conversation_id),
        )

        response = await self.client.chat.completions.create(
            model=model,
            messages=messages,
            top_p=top_p,
            temperature=temperature,
            user=user_input.conversation_id,
            extra_headers=custom_headers,
            **token_kwargs,
            **tool_kwargs,
        )

        _LOGGER.info("Response %s", json.dumps(response.model_dump(exclude_none=True)))

        if response.usage and response.usage.total_tokens > context_threshold:
            await self.truncate_message_history(messages, exposed_entities, user_input)

        choice: Choice = response.choices[0]
        message = choice.message

        # Some OpenAI compatible servers leave native tool call markup in the
        # content. Strip it so it is never spoken or fed back to the model, and
        # parse it only when the server did not already provide structured calls.
        structured_tool_calls = list(message.tool_calls or [])
        dsml_tool_calls, cleaned_content = extract_dsml_tool_calls(message.content)
        if cleaned_content != (message.content or ""):
            message.content = cleaned_content or None

        if choice.finish_reason == "function_call" or (
            choice.finish_reason == "stop" and choice.message.function_call is not None
        ):
            return await self.execute_function_call(
                user_input, messages, message, exposed_entities, n_requests + 1
            )
        # Some OpenAI servers returns tool_calls=[] on normal "stop" completions.
        # Only enter tool execution when tool_calls is present AND non-empty.
        if structured_tool_calls and (
            choice.finish_reason == "tool_calls" or choice.finish_reason == "stop"
        ):
            return await self.execute_tool_calls(
                user_input, messages, message, exposed_entities, n_requests + 1
            )
        # Execute DSML markup from the content only when the server did not
        # return structured tool calls and the model was still allowed to call
        # functions. This avoids running a call twice when the model repeats an
        # already executed call as text after tool_choice="none".
        if dsml_tool_calls and functions and function_call != "none":
            return await self.execute_tool_calls(
                user_input,
                messages,
                message,
                exposed_entities,
                n_requests + 1,
                tool_calls=dsml_tool_calls,
            )
        if choice.finish_reason == "length":
            raise TokenLengthExceededError(response.usage.completion_tokens)

        return OpenAIQueryResponse(response=response, message=message)

    async def execute_function_call(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
    ) -> OpenAIQueryResponse:
        function_name = message.function_call.name
        function = next(
            (s for s in self.get_functions() if s["spec"]["name"] == function_name),
            None,
        )
        if function is not None:
            return await self.execute_function(
                user_input,
                messages,
                message,
                exposed_entities,
                n_requests,
                function,
            )
        _LOGGER.error(
            "Model requested unknown function '%s' with arguments %s",
            function_name,
            message.function_call.arguments,
        )
        raise FunctionNotFound(function_name)

    async def execute_function(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
        functionSpec,
    ) -> OpenAIQueryResponse:
        function = functionSpec["function"]
        function_executor = get_function_executor(function["type"])
        function_name = message.function_call.name

        _LOGGER.info(
            "Executing function %s with arguments %s",
            function_name,
            message.function_call.arguments,
        )

        try:
            arguments = json.loads(message.function_call.arguments)
        except json.decoder.JSONDecodeError as err:
            _LOGGER.exception(
                "Failed to parse arguments for function %s: %s",
                function_name,
                message.function_call.arguments,
            )
            result = {"error": str(err)}
        else:
            if self.should_run_in_background(arguments):
                # create a delayed function and execute in background
                function_executor = get_function_executor("composite")
                self.entry.async_create_task(
                    self.hass,
                    function_executor.execute(
                        self.hass,
                        self.get_delayed_function(function, arguments),
                        arguments,
                        user_input,
                        exposed_entities,
                    ),
                )
                result = "Scheduled"
            else:
                try:
                    result = await function_executor.execute(
                        self.hass, function, arguments, user_input, exposed_entities
                    )
                except Exception as err:  # pylint: disable=broad-except
                    _LOGGER.exception(
                        "Function %s failed with arguments %s",
                        function_name,
                        message.function_call.arguments,
                    )
                    result = {"error": str(err)}
            _LOGGER.info("Function %s returned %s", function_name, result)

        messages.append(
            {
                "role": "function",
                "name": function_name,
                "content": str(result),
            }
        )
        return await self.query(user_input, messages, exposed_entities, n_requests)

    async def execute_tool_calls(
        self,
        user_input: conversation.ConversationInput,
        messages,
        message: ChatCompletionMessage,
        exposed_entities,
        n_requests,
        tool_calls=None,
    ) -> OpenAIQueryResponse:
        if tool_calls is None:
            tool_calls = message.tool_calls
            messages.append(message.model_dump(exclude_none=True))
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": tool_calls,
                }
            )
        for tool in tool_calls:
            if isinstance(tool, dict):
                function_name = tool["function"]["name"]
                tool_arguments = tool["function"].get("arguments") or "{}"
                tool_id = tool["id"]
            else:
                function_name = tool.function.name
                tool_arguments = tool.function.arguments
                tool_id = tool.id
            function = next(
                (s for s in self.get_functions() if s["spec"]["name"] == function_name),
                None,
            )
            if function is None:
                _LOGGER.error(
                    "Model requested unknown function '%s' with arguments %s",
                    function_name,
                    tool_arguments,
                )
                result: Any = {"error": f"function '{function_name}' does not exist"}
            else:
                _LOGGER.info(
                    "Executing function %s with arguments %s",
                    function_name,
                    tool_arguments,
                )
                try:
                    result = await self.execute_tool_function(
                        user_input,
                        tool_arguments,
                        exposed_entities,
                        function,
                    )
                except Exception as err:  # pylint: disable=broad-except
                    _LOGGER.exception(
                        "Function %s failed with arguments %s",
                        function_name,
                        tool_arguments,
                    )
                    result = {"error": str(err)}
                else:
                    _LOGGER.info("Function %s returned %s", function_name, result)

            messages.append(
                {
                    "tool_call_id": tool_id,
                    "role": "tool",
                    "name": function_name,
                    "content": str(result),
                }
            )
        return await self.query(user_input, messages, exposed_entities, n_requests)

    async def execute_tool_function(
        self,
        user_input: conversation.ConversationInput,
        tool_arguments: str,
        exposed_entities,
        functionSpec,
    ) -> Any:
        function = functionSpec["function"]
        function_executor = get_function_executor(function["type"])

        try:
            arguments = json.loads(tool_arguments)
        except json.decoder.JSONDecodeError as err:
            raise ParseArgumentsFailed(tool_arguments) from err

        if self.should_run_in_background(arguments):
            # create a delayed function and execute in background
            function_executor = get_function_executor("composite")
            self.entry.async_create_task(
                self.hass,
                function_executor.execute(
                    self.hass,
                    self.get_delayed_function(function, arguments),
                    arguments,
                    user_input,
                    exposed_entities,
                ),
            )
            result = "Scheduled"
        else:
            result = await function_executor.execute(
                self.hass, function, arguments, user_input, exposed_entities
            )
        return result

    def should_run_in_background(self, arguments) -> bool:
        """Check if function needs delay."""
        return isinstance(arguments, dict) and arguments.get("delay") is not None

    def get_delayed_function(self, function, arguments) -> dict:
        """Execute function with delay."""
        # create a composite function with delay in script function
        return {
            "type": "composite",
            "sequence": [
                {
                    "type": "script",
                    "sequence": [{"delay": arguments["delay"]}],
                },
                function,
            ],
        }


class OpenAIQueryResponse:
    """OpenAI query response value object."""

    def __init__(
        self, response: ChatCompletion, message: ChatCompletionMessage
    ) -> None:
        """Initialize OpenAI query response value object."""
        self.response = response
        self.message = message
