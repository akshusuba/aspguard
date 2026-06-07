"""ASP-Guard <-> AgentDojo bridge.

A NEW, clearly-named module that maps ASP-Guard's typed per-slot authority
predicate (and the CausalArmor-style relative-dominance baseline) onto
AgentDojo's text / tool-call surface. It does NOT touch the existing
screenshot/VPI pipeline.

Public surface:
    - slot_types: (tool, arg) -> semantic type mapping + None/number-safe diff.
    - guard_elements: pluggable BasePipelineElement defenses
      (ASPGuardToolGuard, CausalDominanceToolGuard) that gate a candidate tool
      call before it executes, using mask-diff attribution.
"""
