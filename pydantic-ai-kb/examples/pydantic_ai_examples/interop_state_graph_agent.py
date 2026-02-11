"""Interoperable Pydantic AI agent with tools, MCP, and a typed state graph.

This example is designed as a reference architecture for multi-agent systems where
state and handoff payloads must be stable and explicit.

Run with:

    uv run -m pydantic_ai_examples.interop_state_graph_agent "Summarize pydantic-ai MCP patterns"

Environment variables:

- ``Pydantic_AI_MODEL``: model name, defaults to ``openai:gpt-5.2``
- ``MCP_SERVER_URL``: optional streamable-http MCP endpoint (e.g. http://localhost:8000/mcp)
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from pydantic_ai import Agent, ModelMessage, RunContext
from pydantic_ai.mcp import MCPServerStreamableHTTP
from pydantic_graph import BaseNode, End, Graph, GraphRunContext

MODEL_NAME = os.getenv('Pydantic_AI_MODEL', 'openai:gpt-5.2')
MCP_SERVER_URL = os.getenv('MCP_SERVER_URL')


class Artifact(BaseModel):
    """A transport-safe artifact emitted by any node or agent."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    kind: Literal['note', 'plan', 'answer', 'validation', 'handoff']
    title: str
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentEnvelope(BaseModel):
    """Cross-agent schema for interoperability and future orchestration."""

    schema_version: Literal['1.0'] = '1.0'
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    conversation_id: str = Field(default_factory=lambda: str(uuid4()))
    requester: str = 'human'
    requester_intent: str
    constraints: list[str] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    next_agent_hint: str | None = None


class PlannerOutput(BaseModel):
    """Structured planning output from the planning agent."""

    objective: str
    steps: list[str]
    risks: list[str]


class FinalOutput(BaseModel):
    """Final response and machine-readable handoff payload."""

    user_response: str
    confidence: float = Field(ge=0.0, le=1.0)
    handoff_payload: AgentEnvelope


@dataclass
class GraphDeps:
    """Dependencies shared across nodes and agent tools."""

    min_confidence: float = 0.72


@dataclass
class WorkflowState:
    """Typed graph state for persistence and replay."""

    envelope: AgentEnvelope
    planner_messages: list[ModelMessage] = field(default_factory=list)
    writer_messages: list[ModelMessage] = field(default_factory=list)
    planner_output: PlannerOutput | None = None
    final_output: FinalOutput | None = None


planner = Agent(
    MODEL_NAME,
    output_type=PlannerOutput,
    deps_type=GraphDeps,
    instructions=(
        'You are a planning specialist. Build concise, executable plans, include risk analysis, '
        'and keep outputs strictly within the response schema.'
    ),
)


@planner.tool
async def add_artifact(
    ctx: RunContext[GraphDeps],
    kind: Literal['note', 'plan', 'validation'],
    title: str,
    content: str,
) -> str:
    """Record an internal artifact for observability and downstream agents."""
    _ = ctx
    artifact = Artifact(kind=kind, title=title, content=content)
    return artifact.model_dump_json(indent=2)


writer = Agent(
    MODEL_NAME,
    output_type=FinalOutput,
    deps_type=GraphDeps,
    instructions=(
        'You are a synthesis specialist. Produce user-facing responses plus a clean handoff payload '
        'for downstream agents. Use artifacts and constraints from the envelope.'
    ),
    toolsets=[
        MCPServerStreamableHTTP(MCP_SERVER_URL)
    ]
    if MCP_SERVER_URL
    else [],
)


@writer.tool
async def evaluate_confidence(ctx: RunContext[GraphDeps], evidence_count: int) -> float:
    """Simple deterministic confidence baseline from evidence count."""
    baseline = min(1.0, 0.35 + 0.15 * evidence_count)
    return max(ctx.deps.min_confidence, baseline)


@dataclass
class Intake(BaseNode[WorkflowState, GraphDeps]):
    """Normalize inbound intent into an artifact-driven envelope."""

    async def run(self, ctx: GraphRunContext[WorkflowState, GraphDeps]) -> Plan:
        ctx.state.envelope.artifacts.append(
            Artifact(
                kind='note',
                title='normalized-intent',
                content=ctx.state.envelope.requester_intent,
                metadata={'stage': 'intake'},
            )
        )
        return Plan()


@dataclass
class Plan(BaseNode[WorkflowState, GraphDeps]):
    """Generate a machine-readable plan."""

    async def run(self, ctx: GraphRunContext[WorkflowState, GraphDeps]) -> Execute:
        prompt = (
            'Create a practical plan for this request and include key risks.\n\n'
            f'Envelope:\n{ctx.state.envelope.model_dump_json(indent=2)}'
        )
        result = await planner.run(
            prompt,
            deps=ctx.deps,
            message_history=ctx.state.planner_messages,
        )
        ctx.state.planner_messages += result.all_messages()
        ctx.state.planner_output = result.output
        ctx.state.envelope.artifacts.append(
            Artifact(
                kind='plan',
                title='execution-plan',
                content=result.output.model_dump_json(indent=2),
            )
        )
        return Execute()


@dataclass
class Execute(BaseNode[WorkflowState, GraphDeps]):
    """Produce user response and a handoff payload suitable for other agents."""

    async def run(
        self, ctx: GraphRunContext[WorkflowState, GraphDeps]
    ) -> QualityGate | End[FinalOutput]:
        assert ctx.state.planner_output is not None
        synthesis_prompt = (
            'Draft the final answer. Preserve machine-readable handoff fields for the next agent.\n\n'
            f'Envelope:\n{ctx.state.envelope.model_dump_json(indent=2)}\n\n'
            f'Planner output:\n{ctx.state.planner_output.model_dump_json(indent=2)}'
        )

        if MCP_SERVER_URL:
            async with writer:
                result = await writer.run(
                    synthesis_prompt,
                    deps=ctx.deps,
                    message_history=ctx.state.writer_messages,
                )
        else:
            result = await writer.run(
                synthesis_prompt,
                deps=ctx.deps,
                message_history=ctx.state.writer_messages,
            )

        ctx.state.writer_messages += result.all_messages()
        ctx.state.final_output = result.output
        return QualityGate()


@dataclass
class QualityGate(BaseNode[WorkflowState, GraphDeps]):
    """Minimal deterministic gate before ending."""

    async def run(
        self, ctx: GraphRunContext[WorkflowState, GraphDeps]
    ) -> End[FinalOutput] | Execute:
        assert ctx.state.final_output is not None
        if ctx.state.final_output.confidence >= ctx.deps.min_confidence:
            return End(ctx.state.final_output)

        ctx.state.envelope.constraints.append(
            f'Revise answer to exceed confidence threshold {ctx.deps.min_confidence:.2f}'
        )
        ctx.state.envelope.artifacts.append(
            Artifact(
                kind='validation',
                title='quality-gate-retry',
                content='Confidence below threshold; added revision constraint.',
            )
        )
        return Execute()


interop_graph = Graph(
    nodes=(Intake, Plan, Execute, QualityGate),
    state_type=WorkflowState,
)


async def run_workflow(user_request: str) -> FinalOutput:
    initial_envelope = AgentEnvelope(
        requester_intent=user_request,
        constraints=[
            'Return both natural language and machine-readable handoff payload.',
            'Keep claims grounded in provided artifacts and tool output.',
        ],
        next_agent_hint='review-or-execution-agent',
    )

    state = WorkflowState(envelope=initial_envelope)
    deps = GraphDeps()
    end = await interop_graph.run(Intake(), state=state, deps=deps)
    return end.output


def run_sync(user_request: str) -> FinalOutput:
    return asyncio.run(run_workflow(user_request))


if __name__ == '__main__':
    import sys

    request = (
        ' '.join(sys.argv[1:])
        if len(sys.argv) > 1
        else 'Design a robust approach for documenting tool and MCP interactions.'
    )
    result = run_sync(request)
    print(result.model_dump_json(indent=2))
