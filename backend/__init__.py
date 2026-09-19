"""FastAPI backend exposing the Agent core over HTTP.

Contains no research/agent logic itself -- it validates HTTP input,
delegates to ``agent``/``tools``, and serializes ``AnalysisState`` for the
frontend. See ``backend/api/service.py`` for the request-handling logic
and ``backend/api/main.py`` for the (thin) route definitions.
"""
