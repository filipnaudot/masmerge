import inspect
import json
import os
from openai import OpenAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from formallymad.prompts import DEBATE_PROMPT, ORACLE_QBAF_PROMPT, RECOMMENDER_PROMPT
from formallymad.tools import TOOL_REGISTRY

load_dotenv()


class Recommendation(BaseModel):
    recommendation_label: str
    recommendation_text: str
    motivation: str
    confidence: int = Field(ge=1, le=100)


class Agent:
    def __init__(self,
                 id: str,
                 system_prompt: str = RECOMMENDER_PROMPT,
                 role: str | None = None,
                 context: str = "",
                 model: str = "gpt-5",
                 api_key: str | None = None,
                 strength: float = 0.5,
                 max_output_tokens: int = 512,
                 temperature: float | None = None,
                 tools: bool = False) -> None:
        self._id = id
        self.strength = strength
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.tools = tools
        self.client = OpenAI(api_key=api_key or os.environ["OPENAI_API_KEY"], max_retries=10)
        self.system_prompt = ((f"YOUR ROLE: {role}\n\n" if role else "")
                              + (f"CONTEXT:\n{context}\n\n" if context else "")
                              + system_prompt)
        self._tools = self._build_tools() if self.tools else []


    def _build_tools(self) -> list[dict]:
        """
        Build OpenAI-format tool definitions from TOOL_REGISTRY using inspect for parameter types.
        """
        _PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}
        tools = []
        for tool_name, tool in TOOL_REGISTRY.items():
            sig = inspect.signature(tool)
            properties = {name: {"type": _PY_TO_JSON.get(param.annotation, "string")} for name, param in sig.parameters.items()}
            tools.append({"type": "function",
                          "name": tool_name,
                          "description": (tool.__doc__ or "").strip(),
                          "parameters": {"type": "object",
                                         "properties": properties,
                                         "required": list(sig.parameters.keys()),
                                         "additionalProperties": False}})
        return tools


    @property
    def id(self) -> str: return self._id

    def update_strength(self, value: float) -> None: self.strength = value

    def _format_recommendations(self,
                                recommendations: list[tuple["Agent", Recommendation]],
                                *,
                                include_confidence: bool) -> str:
        return "\n\n".join(self._format_recommendation_block(agent, rec, alias=f"Agent{i}", include_confidence=include_confidence)
                           for i, (agent, rec) in enumerate(recommendations, 1))

    def _format_recommendation_block(self,
                                     agent: "Agent",
                                     recommendation: Recommendation,
                                     *,
                                     alias: str,
                                     include_confidence: bool) -> str:
        confidence_line = f"\nCONFIDENCE: {recommendation.confidence}" if include_confidence else ""
        return f"[AGENT: {alias}] LABEL: {recommendation.recommendation_label}\nTEXT: {recommendation.recommendation_text}{confidence_line}\nMOTIVATION: {recommendation.motivation}"

    def _format_recommendation_dict(self,
                                    recommendations: list[tuple["Agent", Recommendation]],
                                    *,
                                    include_confidence: bool) -> dict[str, str]:
        aliases = {agent.id: f"Agent{i}" for i, (agent, _) in enumerate(recommendations, 1)}
        return {agent.id: self._format_recommendation_block(agent,
                                                            rec,
                                                            alias=aliases[agent.id],
                                                            include_confidence=include_confidence)
                for agent, rec in recommendations}


    def recommend(self, query: str) -> Recommendation:
        """
        Query the model, execute any requested tool calls, and return a final structured recommendation.
        Loops until the model stops calling tools.

        :param query: The user query or task to recommend an action for.
        """
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": query}]
        while True:
            request = {"model": self.model, "input": messages, "text_format": Recommendation, "max_output_tokens": self.max_output_tokens}
            if self.temperature is not None:
                request["temperature"] = self.temperature
            if self._tools:
                request["tools"] = self._tools
            response = self.client.responses.parse(**request) # type: ignore
            if response.output_parsed is not None:
                return response.output_parsed
            tool_calls = [item for item in response.output if item.type == "function_call"]
            messages += [{"type": "function_call", "call_id": tool_call.call_id, "name": tool_call.name, "arguments": tool_call.arguments} for tool_call in tool_calls]
            for call in tool_calls:
                result = TOOL_REGISTRY[call.name](**json.loads(call.arguments))
                messages.append({"type": "function_call_output",
                                 "call_id": call.call_id,
                                 "output": json.dumps(result)})


    def synthesize(self,
                   question: str,
                   recommendations: list[tuple["Agent", Recommendation]],
                   *,
                   include_confidence: bool = False,
                   options_text: str = "") -> Recommendation:
        """
        Synthesize all worker recommendations into a structured final Recommendation (oracle role).

        :param question: The original question posed to the worker agents.
        :param recommendations: List of (agent, recommendation) pairs from all workers.
        """
        formatted_recommendations = self._format_recommendations(recommendations, include_confidence=include_confidence)
        messages = [{"role": "system", "content": self.system_prompt.format(question=question, options_text=options_text)},
                    {"role": "user", "content": formatted_recommendations}]
        request = {"model": self.model, "input": messages, "text_format": Recommendation, "max_output_tokens": self.max_output_tokens}
        if self.temperature is not None:
            request["temperature"] = self.temperature
        response = self.client.responses.parse(**request) # type: ignore
        return response.output_parsed # type: ignore


    def debate(self,
               question: str,
               recommendations: list[tuple["Agent", Recommendation]],
               *,
               include_confidence: bool = False,
               options_text: str = "") -> Recommendation:
        formatted_recommendations = self._format_recommendations(recommendations, include_confidence=include_confidence)
        messages = [{"role": "system", "content": self.system_prompt + DEBATE_PROMPT.format(question=question, options_text=options_text)},
                    {"role": "user", "content": formatted_recommendations}]
        request = {"model": self.model, "input": messages, "text_format": Recommendation, "max_output_tokens": self.max_output_tokens}
        if self.temperature is not None:
            request["temperature"] = self.temperature
        response = self.client.responses.parse(**request) # type: ignore
        return response.output_parsed # type: ignore


    def build_qbaf(self,
                   question: str,
                   recommendations: list[tuple["Agent", Recommendation]],
                   *,
                   include_confidence: bool = False,
                   options_text: str = ""):
        from formallymad.qbaf import OracleQBAF
        formatted_recommendations = self._format_recommendations(recommendations, include_confidence=include_confidence)
        messages = [{"role": "system", "content": ORACLE_QBAF_PROMPT.format(question=question, options_text=options_text)},
                    {"role": "user", "content": formatted_recommendations}]
        request = {"model": self.model, "input": messages, "text_format": OracleQBAF, "max_output_tokens": self.max_output_tokens}
        if self.temperature is not None:
            request["temperature"] = self.temperature
        response = self.client.responses.parse(**request) # type: ignore
        return response.output_parsed # type: ignore


    def attribution_scores(self,
                           question: str,
                           recommendations: list[tuple["Agent", Recommendation]],
                           *,
                           include_confidence: bool = False,
                           options: list[str] | None = None,
                           options_text: str = "") -> dict[str, float]:
        from llmSHAP import DataHandler, ShapleyAttribution, EmbeddingCosineSimilarity
        from llmSHAP.llm import OpenAIInterface
        from formallymad.utils import LabelWeightedSimilarity, RecommendationPromptCodec

        agent_ids = [agent.id for agent, _ in recommendations]
        handler = DataHandler(self._format_recommendation_dict(recommendations, include_confidence=include_confidence))
        codec = RecommendationPromptCodec(system=self.system_prompt.format(question=question, options_text=options_text), labels=options, options_text=options_text)
        llm_interface = OpenAIInterface(model_name=self.model, text_format=Recommendation, max_tokens=self.max_output_tokens, temperature=self.temperature)
        value_function = LabelWeightedSimilarity(options, label_weight=0.8) if options else EmbeddingCosineSimilarity()
        result = ShapleyAttribution(model=llm_interface,
                                    data_handler=handler,
                                    prompt_codec=codec,
                                    use_cache=True,
                                    value_function=value_function,
                                    num_threads=len(recommendations)*5,
                                    verbose=False).attribution()
        return {agent_id: result.attribution[agent_id]["score"] for agent_id in agent_ids}


    def synthesize_with_attribution(self,
                                    question: str,
                                    recommendations: list[tuple["Agent", Recommendation]],
                                    *,
                                    include_confidence: bool = False,
                                    options: list[str] | None = None,
                                    options_text: str = "") -> tuple[Recommendation, dict[str, float]]:
        attribution_scores = self.attribution_scores(question, recommendations, include_confidence=include_confidence, options=options, options_text=options_text)
        return self.synthesize(question, recommendations, include_confidence=include_confidence, options_text=options_text), attribution_scores
