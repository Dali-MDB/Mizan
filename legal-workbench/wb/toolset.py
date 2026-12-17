"""Every tool the Executor can call, in one place. A new tool registers here with its own argument model;
no contract change is needed.

Owner: Developer B.
"""

from __future__ import annotations

from wb import llm_tools
from wb.tools import TOOLS, ToolSpec

LLM_TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (
        ToolSpec("extract_facts",
                 "List the facts stated in a request field, an attachment or a unit (dates, parties, amounts), "
                 "each with a verbatim quote.",
                 llm_tools.ExtractFactsArgs, llm_tools.extract_facts),
        ToolSpec("extract_requirements",
                 "Checklist of what the original request asks for, one item per part. Call it first.",
                 llm_tools.ExtractRequirementsArgs, llm_tools.extract_requirements),
        ToolSpec("assess_against_law",
                 "Assess clauses, draft sentences or claims against retrieved passages: consistent, "
                 "potential_conflict, missing_required_element or insufficient_information.",
                 llm_tools.AssessArgs, llm_tools.assess_against_law),
        ToolSpec("check_coverage",
                 "Check which checklist items a draft answer does not cover yet.",
                 llm_tools.CoverageArgs, llm_tools.check_coverage),
    )
}

ALL_TOOLS: dict[str, ToolSpec] = {**TOOLS, **LLM_TOOLS}
