"""Speculative search: a small model reads every turn and starts the web search early."""

from .contract import (
    PREFILL,
    SYSTEM,
    SYSTEM_ZERO_SHOT,
    Interpretation,
    SearchSpec,
    format_input,
    parse_output,
    search_probability,
    select_search,
)
from .orchestrator import Handle, Outcome, SearchResult, SpeculativeSearch
from .prompt import RULE, render_results, with_search_results
from .slm import SLMClient, SLMResult

__all__ = [
    "PREFILL",
    "RULE",
    "SYSTEM",
    "SYSTEM_ZERO_SHOT",
    "Handle",
    "Interpretation",
    "Outcome",
    "SLMClient",
    "SLMResult",
    "SearchResult",
    "SearchSpec",
    "SpeculativeSearch",
    "format_input",
    "parse_output",
    "render_results",
    "search_probability",
    "select_search",
    "with_search_results",
]
