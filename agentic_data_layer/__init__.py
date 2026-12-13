"""A data layer for agent memory: documents -> Amazon Bedrock -> bitemporal, evidenced facts -> MCP."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("agentic-data-layer")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"
