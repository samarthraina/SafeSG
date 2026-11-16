"""Graph-guided steering from saved checkpoints.

The online path observes a generation at fixed stages, authorizes an edit only
from pixel-confirmed harm with a grounded rule match, lets a frozen graph-history
score choose the resume stage, and releases an image only after explicit review.
The modules here are backend independent except the named backend adapters.

Nothing in this package establishes efficacy. Fixture tests establish software
behaviour; real runs and independent review are separate evidence.
"""
