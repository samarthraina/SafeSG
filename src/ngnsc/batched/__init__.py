"""Batched, transport-backed scene-graph extraction over saved checkpoint images.

Retrospective analysis only. The online controller, the repair operators and
the KG are untouched; this package reuses the six-pass critic and adds a model
transport, a bounded job pool and honest persistence around it.

Implemented and CPU-checked with a fake transport. Speed and graph quality on a
real vLLM server are unmeasured until a GPU benchmark is authorized and run.
"""

from .critic import (
    AttemptRecord, JobContext, NotAuthorized, PriorNotAllowed, TransportQwenCritic,
)
from .quality import (
    benchmark_table, graph_quality, namespace_summary, render_markdown_table,
)
from .runner import (
    BACKEND_SERIAL, BACKEND_TRANSPORT, BACKENDS, CHECKPOINT_MANIFEST_SCHEMA,
    BatchRunner, CheckpointJob, CheckpointManifest, GpuSampler, JobOutcome,
    ManifestError, RunProfile, load_checkpoint_manifest, load_profile,
)
from .transport import (
    DecodingSettings, EndpointNotPrivate, FakeTransport, ModelMismatch,
    OpenAICompatTransport, ResourceExhausted, Transport, TransportError,
    TransportRequest, TransportResponse, TransportUnavailable,
    assert_private_endpoint,
)

__all__ = [n for n in dir() if not n.startswith("_")]
