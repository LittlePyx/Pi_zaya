from kb.agent import tools


def test_generate_grounded_answer_cleans_llm_trace_suffix(monkeypatch):
    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            return "Grounded answer [1].\n\nResearch Agent Trace\nPlan\n- retrieve_evidence debug"

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "What is supported?",
        [{"text": "Grounded answer. Evidence supports the answer.", "meta": {"source_name": "Paper A"}}],
        settings=_Settings(),
    )

    assert result["llm_used"] is True
    assert result["answer"] == "Grounded answer [1]."
    assert result["quality_gate"]["status"] == "passed"


def test_generate_grounded_answer_can_blend_local_evidence_with_external_context(monkeypatch):
    captured = {}

    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            captured["messages"] = messages
            return "The paper uses retrieval before generation [1]. Background: retrieval can improve grounding."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "How does the paper use retrieval?",
        [{"text": "The paper uses retrieval before generation.", "meta": {"source_name": "Paper A"}}],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "hybrid_local_external",
                "external_supplement_mode": "model",
            },
            "research_run": {
                "status": "synthesizing",
                "source_policy": "local_plus_external_background",
                "metrics": {"evidence_matrix_rows": 1, "local_evidence_hit_count": 1},
            },
            "evidence_matrix": [
                {
                    "paper": "Paper A",
                    "method": "retrieval before generation",
                    "key_result": "improves grounding",
                    "limitation": "latency not evaluated",
                    "evidence_quote": "The paper uses retrieval before generation.",
                    "citation": "[1]",
                    "support_status": "needs_review",
                }
            ],
        },
    )

    assert result["llm_used"] is True
    assert result["answer_mode"] == "hybrid_local_external"
    assert result["quality_gate"]["status"] == "passed"
    assert "local citations [n] come from the knowledge base" in result["answer"]
    assert "The paper uses retrieval before generation [1]." in result["answer"]
    assert "Hybrid answer source policy" in captured["messages"][-1]["content"]
    assert "`evidence_matrix` as the synthesis scaffold" in captured["messages"][-1]["content"]
    assert '"evidence_matrix"' in captured["messages"][-1]["content"]
    assert "latency not evaluated" in captured["messages"][-1]["content"]
    assert "Compact answer shape" in captured["messages"][-1]["content"]
    assert "External context" in captured["messages"][-1]["content"]


def test_generate_grounded_answer_repairs_missing_local_citation(monkeypatch):
    captured = {"calls": 0}

    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            captured["calls"] += 1
            captured["messages"] = messages
            if captured["calls"] == 1:
                return "The paper uses retrieval before generation."
            return "The paper uses retrieval before generation [1]."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "How does the paper use retrieval?",
        [{"text": "The paper uses retrieval before generation.", "meta": {"source_name": "Paper A"}}],
        settings=_Settings(),
    )

    assert captured["calls"] == 2
    assert result["answer"] == "The paper uses retrieval before generation [1]."
    assert result["quality_gate"]["status"] == "repaired"
    assert "missing_local_citation" in result["quality_gate"]["reasons"]
    assert "Quality gate reasons" in captured["messages"][-1]["content"]


def test_quality_gate_fallback_is_sentence_cited_and_source_diverse(monkeypatch):
    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            return "An unsupported answer without any local citation."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)
    hits = [
        {
            "text": "Paper A uses retrieval before generation. It reports a measured result [26].",
            "meta": {"source_name": "Paper A", "source_path": "paper-a.md"},
        },
        {
            "text": "Paper A evaluates the retrieval stage on an imaging benchmark.",
            "meta": {"source_name": "Paper A", "source_path": "paper-a.md"},
        },
        {
            "text": "Paper B uses a separate reconstruction process for the selected experiment.",
            "meta": {"source_name": "Paper B", "source_path": "paper-b.md"},
        },
    ]

    result = tools.generate_grounded_answer(
        "Compare Paper A and Paper B using local evidence only.",
        hits,
        settings=_Settings(),
    )
    verification = tools.verify_answer_citations(result["answer"], hits)["verification"]

    assert result["quality_gate"]["status"] == "fallback"
    assert "[1]" in result["answer"]
    assert "[3]" in result["answer"]
    assert "[26]" not in result["answer"]
    assert result["quality_gate"]["unsupported_claim_previews"][0]["reason"] == "missing_citation"
    assert verification["supported_claims"] == 3
    assert verification["unsupported_claims"] == 0
    assert verification["evidence_status"] == "grounded"


def test_quality_gate_can_defer_repair_to_a_stricter_caller(monkeypatch):
    captured = {"calls": 0}

    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            captured["calls"] += 1
            return "An unrelated optimizer improves convergence [1]."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)
    hits = [{"text": "The paper uses coded acquisition.", "meta": {"source_name": "Paper A"}}]

    result = tools.generate_grounded_answer(
        "Which acquisition method is used?",
        hits,
        settings=_Settings(),
        defer_quality_gate_repair=True,
    )

    assert captured["calls"] == 1
    assert result["quality_gate"]["status"] == "failed"
    assert result["quality_gate"]["verification"]["unsupported_claims"] == 1
    assert "unrelated optimizer" in result["answer"]


def test_quality_gate_rejects_citation_that_does_not_support_claim(monkeypatch):
    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            return "The paper uses neural optimization for reconstruction [1]."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)
    hits = [
        {
            "text": "The experiment measures detector noise under low illumination conditions.",
            "meta": {"source_name": "Paper A", "source_path": "paper-a.md"},
        }
    ]

    result = tools.generate_grounded_answer(
        "How does the paper reconstruct the image?",
        hits,
        settings=_Settings(),
    )
    verification = tools.verify_answer_citations(result["answer"], hits)["verification"]

    assert result["quality_gate"]["status"] == "fallback"
    assert "unsupported_local_claim" in result["quality_gate"]["reasons"]
    assert result["quality_gate"]["unsupported_claim_previews"][0]["reason"] == "citation_evidence_mismatch"
    assert verification["supported_claims"] == 1
    assert verification["unsupported_claims"] == 0


def test_generate_grounded_answer_skips_llm_without_evidence(monkeypatch):
    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            raise AssertionError("LLM should not be called without evidence")

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer("What is supported?", [], settings=_Settings())

    assert result["llm_used"] is False
    assert "No relevant indexed evidence" in result["answer"]


def test_generate_grounded_answer_allows_explicit_model_supplement_without_evidence(monkeypatch):
    captured = {}

    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            captured["messages"] = messages
            return "Python lists are mutable ordered sequences."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "How do Python lists work?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "model",
            }
        },
    )

    assert result["llm_used"] is True
    assert result["answer_mode"] == "external_academic_llm"
    assert result["source_blend"] == "external_academic"
    assert result["web_search_used"] is False
    assert "Python lists are mutable ordered sequences." in result["answer"]
    assert "not a knowledge-base-grounded answer" in result["answer"]
    assert "Retrieved snippets" not in captured["messages"][-1]["content"]


def test_generate_grounded_answer_uses_web_search_for_external_academic_no_hit(monkeypatch):
    class _Settings:
        text_api_key = "test-key"
        agent_web_search_enabled = True
        agent_web_search_api_key = "web-key"
        agent_web_search_model = "gpt-5-search-api"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat_with_web_search(self, messages, *, temperature=0.2, max_tokens=1200):
            return {
                "content": "Diffusion models learn to reverse a noising process.",
                "annotations": [{"url": "https://example.org/paper", "title": "Example"}],
                "model": "gpt-5-search-api",
            }

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)
    monkeypatch.setattr(
        tools,
        "verify_web_citations",
        lambda answer, citations: {
            "sources": [{
                **citations[0],
                "domain": "example.org",
                "verification_status": "verified",
                "verification_level": "content_match",
                "scholarly_kind": "web",
                "import_eligible": False,
            }],
            "rejected_count": 0,
        },
    )

    result = tools.generate_grounded_answer(
        "Why do diffusion models work?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "web",
            }
        },
    )

    assert result["llm_used"] is True
    assert result["web_search_used"] is True
    assert result["answer_mode"] == "external_academic_llm"
    assert result["source_blend"] == "external_academic"
    assert "not a knowledge-base-grounded answer" in result["answer"]
    assert result["web_citations"][0]["url"] == "https://example.org/paper"


def test_generate_grounded_answer_uses_web_search_for_hybrid_answer(monkeypatch):
    class _Settings:
        text_api_key = "test-key"
        agent_web_search_enabled = True
        agent_web_search_api_key = "web-key"
        agent_web_search_model = "gpt-5-search-api"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat_with_web_search(self, messages, *, temperature=0.2, max_tokens=1200):
            return {
                "content": "The local snippet supports retrieval use [1]. External context: RAG often uses retrieval to reduce unsupported generation.",
                "annotations": [{"url": "https://example.org/rag", "title": "RAG"}],
                "model": "gpt-5-search-api",
            }

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)
    monkeypatch.setattr(
        tools,
        "verify_web_citations",
        lambda answer, citations: {
            "sources": [{
                **citations[0],
                "domain": "example.org",
                "verification_status": "verified",
                "verification_level": "content_match",
                "scholarly_kind": "web",
                "import_eligible": False,
            }],
            "rejected_count": 0,
        },
    )

    result = tools.generate_grounded_answer(
        "How does the paper use RAG?",
        [{"text": "The paper uses retrieval before generation.", "meta": {"source_name": "Paper A"}}],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "hybrid_local_external",
                "external_supplement_mode": "web",
            }
        },
    )

    assert result["llm_used"] is True
    assert result["answer_mode"] == "hybrid_local_external"
    assert result["source_blend"] == "hybrid_local_external"
    assert result["web_search_used"] is True
    assert "external model and web context" in result["answer"]
    assert result["web_citations"][0]["url"] == "https://example.org/rag"


def test_generate_grounded_answer_retries_once_when_web_sources_are_rejected(monkeypatch):
    calls = {"search": 0, "verify": 0}

    class _Settings:
        text_api_key = "test-key"
        agent_web_search_enabled = True
        agent_web_search_api_key = "web-key"
        agent_web_search_model = "gpt-5-search-api"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat_with_web_search(self, messages, *, temperature=0.2, max_tokens=1200):
            calls["search"] += 1
            suffix = "bad" if calls["search"] == 1 else "good"
            return {
                "content": f"Answer from the {suffix} source.",
                "annotations": [{"url": f"https://example.org/{suffix}", "title": suffix}],
                "model": "gpt-5-search-api",
            }

    def fake_verify(answer, citations):
        calls["verify"] += 1
        if citations[0]["url"].endswith("/bad"):
            return {"sources": [], "rejected_count": 1}
        return {
            "sources": [{
                **citations[0],
                "verification_status": "verified",
                "verification_level": "content_match",
                "domain": "example.org",
            }],
            "rejected_count": 0,
        }

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)
    monkeypatch.setattr(tools, "verify_web_citations", fake_verify)

    result = tools.generate_grounded_answer(
        "What does the literature report?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "web",
            }
        },
    )

    assert calls == {"search": 2, "verify": 2}
    assert result["web_search_attempts"] == 2
    assert result["web_source_rejected_count"] == 1
    assert result["web_citations"][0]["url"].endswith("/good")
    assert "Answer from the good source." in result["answer"]
    assert "Answer from the bad source." not in result["answer"]


def test_generate_grounded_answer_model_supplement_never_uses_configured_web_search(monkeypatch):
    captured = {"model_calls": 0}

    class _Settings:
        text_api_key = "test-key"
        agent_web_search_enabled = True
        agent_web_search_api_key = "web-key"
        agent_web_search_model = "gpt-5-search-api"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat_with_web_search(self, messages, *, temperature=0.2, max_tokens=1200):
            raise AssertionError("model supplementation must not use web search")

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            captured["model_calls"] += 1
            return "Diffusion models learn a reverse process."

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "Why do diffusion models work?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "model",
            }
        },
    )

    assert captured["model_calls"] == 1
    assert result["llm_used"] is True
    assert result["web_search_used"] is False
    assert "Diffusion models learn a reverse process." in result["answer"]


def test_generate_grounded_answer_web_supplement_does_not_substitute_model_when_unconfigured(monkeypatch):
    class _Settings:
        text_api_key = "test-key"
        agent_web_search_enabled = False

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            raise AssertionError("no model call is allowed when the selected web supplement is unavailable")

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "Why do diffusion models work?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "web",
            }
        },
    )

    assert result["llm_used"] is False
    assert result["web_search_used"] is False
    assert result["external_supplement_unavailable"] == "web"
    assert result["answer_mode"] == "evidence_grounded"


def test_generate_grounded_answer_web_failure_does_not_fall_back_to_model(monkeypatch):
    captured = {"web_calls": 0}

    class _Settings:
        text_api_key = "test-key"
        agent_web_search_enabled = True
        agent_web_search_api_key = "web-key"
        agent_web_search_model = "gpt-5-search-api"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            self.settings = settings

        def chat_with_web_search(self, messages, *, temperature=0.2, max_tokens=1200):
            captured["web_calls"] += 1
            raise RuntimeError("web unavailable")

        def chat(self, messages, *, temperature=0.2, max_tokens=1200):
            raise AssertionError("web failure must not silently fall back to model knowledge")

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "Why do diffusion models work?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "web",
            }
        },
    )

    assert captured["web_calls"] == 1
    assert result["llm_used"] is False
    assert result["external_supplement_unavailable"] == "web"


def test_generate_grounded_answer_disabled_mode_blocks_external_generation(monkeypatch):
    class _Settings:
        text_api_key = "test-key"

    class _FakeDeepSeekChat:
        def __init__(self, settings):
            raise AssertionError("external generation must remain disabled")

    monkeypatch.setattr(tools, "DeepSeekChat", _FakeDeepSeekChat)

    result = tools.generate_grounded_answer(
        "Why do diffusion models work?",
        [],
        settings=_Settings(),
        agent_notes={
            "evidence_gate": {
                "answer_mode": "external_academic_llm",
                "external_supplement_mode": "disabled",
            }
        },
    )

    assert result["llm_used"] is False
    assert result["answer_mode"] == "evidence_grounded"
    assert result["source_blend"] == "local_grounded"


def test_degraded_no_llm_fallback_never_leaks_agent_notes_json_and_verifies_grounded():
    class _NoKeySettings:
        text_api_key = ""

    hits = [
        {
            "text": "Compressed sensing transformer reconstruction achieves 34.80 dB PSNR on Set11 [18].",
            "meta": {
                "source_name": "Paper Alpha",
                "source_path": "paper-alpha.md",
                "heading_path": "Sec. 4.2 Quantitative Results",
            },
        },
        {
            "text": "Additional ablation details from the same paper.",
            "meta": {
                "source_name": "Paper Alpha",
                "source_path": "paper-alpha.md",
                "heading_path": "Sec. 4.3 Ablation",
            },
        },
        {
            "text": "Diffusion prior phase retrieval improves robustness under Poisson measurement noise.",
            "meta": {
                "source_name": "Paper Beta",
                "source_path": "paper-beta.md",
                "heading_path": "Method / Noise Model",
            },
        },
    ]
    agent_notes = {
        "research_run": {"status": "synthesizing", "source_policy": "local_only", "query_scope": "basket"},
        "evidence_gate": {"evidence_status": "grounded", "answer_mode": "evidence_grounded"},
    }

    result = tools.generate_grounded_answer(
        "对比这两篇论文的核心实验结果与鲁棒性结论",
        hits,
        settings=_NoKeySettings(),
        agent_notes=agent_notes,
    )
    answer = result["answer"]
    verification = tools.verify_answer_citations(answer, hits)["verification"]

    assert result["llm_used"] is False
    assert "Structured agent notes" not in answer
    assert '"research_run"' not in answer
    assert '"evidence_gate"' not in answer
    assert "[18]" not in answer
    assert "## 证据" in answer
    assert "**Paper Alpha**" in answer
    assert "**Paper Beta**" in answer
    assert "[1]" in answer and "[3]" in answer
    assert verification["unsupported_claims"] == 0
    assert verification["supported_claims"] == 3
    assert verification["evidence_status"] == "grounded"

