# Changelog

All notable user-facing changes are recorded here. Pi_zaya follows Semantic Versioning for release identifiers.

## [0.1.0-beta.15] - 2026-12-10

### Added

- Overlay PyMuPDF-computed amber geometric highlight boxes (`highlight_boxes`) on **Original PDF Page** previews (`160 / 240 DPI`), and add text-selection / highlight floating buttons to jump straight to the exact PDF page highlight.
- Add a sticky **Pin to top** dock (`ReaderPinnedBlockDock`) in the Reader so figures, tables, and equations stay visible while scrolling prose.
- Support hover-intent bibliography popovers on in-paper `[12]` citations in the Reader, displaying local-library match badges (`In local library`) and one-click navigation into matched local papers.
- Add Reader TOC section citation-heat badges, a live physical PDF page (`P{N}/{M}`) toolbar indicator with quick page jump, and one-click **Locate excerpt** navigation on review-needed claims in source verification diagnostics.
- Precompute deterministic Python min/max/runner-up/delta summaries for retrieved comparison tables and extract source-backed equation symbol legends (`$symbol$`, meaning, page locator) into RAG grounding context (`kb/table_math_grounding.py`).
- Build a corpus-derived acronym glossary (`kb/acronym_glossary.py`) for bidirectional RRF query expansion, joint table header+caption indexing with repeated headers across split table chunks, and parent-child context window aggregation.
- Add numeric-unit and experimental-condition claim verification (`numeric_value_mismatch`, `numeric_condition_mismatch`) plus cross-paper evidence asymmetry disclosure guards (`kb/numeric_condition_guard.py`).
- Add a side-by-side **Original PDF Problem Page vs. Extracted Markdown** visual verification modal (`LibraryQualityPageCompareModal`) in the Library Quality Center with one-click targeted page repair.
- Add discipline comparison dimension templates (`General`, `Optics & Imaging`, `ML / CV`, `Biomedical`, plus saved custom templates) and cell-level Original PDF Page geometric highlight inspection in internal Evidence Matrix builds (kept hidden in ordinary downloads).
- Add one-click **Workspace Safe Backup (`.zip`)** in Settings using WAL-safe online SQLite snapshots with automatic stripping of all API keys and Windows DPAPI ciphertext blobs.

### Changed

- Modularize `index.css`, `citeShelf.css`, and `library.css` into cascade-preserving style modules (`evidenceWorkspaces.css`, `citeShelfItems.css`, `settingsAndLibraryResponsive.css`, `readerToolbarSync.css`, `evidenceMatrixEnhancements.css`) and upgrade GitHub Actions artifact uploads to `actions/upload-artifact@v7` (Node 24).
- Encrypt local API keys at rest on Windows using zero-dependency `Crypt32` DPAPI (`dpapi:v1:*`) with transparent migration from legacy plaintext preferences.

### Fixed

- Stitch headerless cross-page continued tables (`Continued Table`) and block cross-page table caption theft across `<!-- kb_page: N -->` boundaries while preserving all page markers.
- Stabilize unclosed display (`$$`, `\[`) and inline (`$`, `\(`) KaTeX math delimiters during live LLM token streaming to eliminate raw parse-error flicker.
- Intercept user-password-encrypted (`encrypted_pdf`) and truncated/corrupted (`corrupted_pdf`) PDFs in milliseconds before background conversion queueing while preserving compatibility with publisher owner-permission PDFs.

## [0.1.0-beta.14] - 2026-12-09

### Added

- Add on-demand multimodal figure inspection (`qwen4-max`) and side-by-side **Original PDF Page** preview (`160 / 240 DPI` zoom, keyboard/button page stepping, and extracted Markdown comparison) across citation popovers and structured Reader blocks (figures, tables, equations), plus one-click contextual chat follow-up from the Reader.
- Add a per-conversation Fast (`deepseek-v4.1-flash`) / Deep (`qwen4-max` / `deepseek-v4-pro`) reasoning mode switch in the chat toolbar and an explicit Settings toggle for DashScope `qwen3.7-text-rerank` cross-terminology semantic reranking with fail-open BM25 fallback.
- Bundle the separately verified optional `multilingual-e5-small` local semantic component archive for explicit user-consented selected-paper and literature-basket hybrid retrieval while keeping BM25 as the default and full-library mode.
- Pair complementary same-paper passages (advantages + bottlenecks, principles + quantitative metrics) via dual-anchor library enrichment without altering frozen citation modules.

### Changed

- Split heavy frontend drawers and workspaces (`SettingsDrawer`, `PaperGuideReaderDrawer`, and internal evidence modals) into on-demand lazy chunks and modularize `quality_repair_planning` out of `kb/converter/quality_repair.py`.

### Fixed

- Eliminate CJK substring query-translation traps (`图像` vs `图`, `无需重建图像`), academic mathematical false-positive code-intent bypasses (`函数`, `random`), frontmatter byline noise, and nested `References` list snippet leakage across cross-disciplinary retrieval and Q&A.
- Support subtitle-tolerant explicit paper matching and focus answer evidence on explicitly named papers while keeping reference-accurate quarantined-page disclosure.
- Pass explicit selected-source paths into local semantic retrieval; rank within the selected paper/basket before taking top K, including BM25 zero-hit cases, and reapply basket excerpt constraints after fusion.
- Sync incremental chunk `evidence_ready` flags during ingestion, normalize NFKC ligatures in wrapped-word conversion checks, recognize post-references `Methods` layouts, and refresh 320 DPI figure crops.
- Reject aligned explicit action-polarity conflicts during answer evidence repair; preserve existing numeric/unit/source checks. This deterministic guard is not an entailment model.
- Require a configuration-bound verified text-model connection check, committed usable chunk files, and answer-linked source location for first-use completion, persisting verification across restart without storing credentials or model replies.
- Skip malformed CORE ranking responses with no closing table rows before invoking the HTML parser.

## [0.1.0-beta.13] - 2026-08-25

### Added

- Add a persistent Research Notes workspace for creating, editing, searching, filtering, tagging, pinning, archiving, and safely deleting notes across project and paper contexts.
- Save selected reader text, Markdown tables, equations, and figures directly into a new or existing note with a personal comment and an exact source locator.
- Combine selected notes into an editable writing outline and export notes as Markdown or real Word documents.
- Offer a built-in, self-authored sample paper during first use so a new user can experience conversion, question answering, and citation locating without finding a PDF first.

### Changed

- Show a dedicated conversion-in-progress state in the first-use guide and route the user to conversion progress instead of asking them to import another document.
- Name Word exports from the research-note title, preserving Unicode while removing characters that Windows filenames cannot use.

### Fixed

- Detect an already-saved reader source range before appending it again, and keep the complete capture draft when saving fails.
- Preserve source type, page, section, anchor, excerpt, and original Markdown/LaTeX needed to reopen a note source at the corresponding paper location.
- Keep note updates revision-aware and create an automatic backup before a note is deleted.

### Quality

- Add browser coverage for selected text, tables, equations, figures, duplicate prevention, source return, workspace organization, outline composition, export, and the first-use sample-paper path.
- Validate the reader-to-note workflow manually against a real paper containing figures, tables, formulas, and references, including persistence across an application restart.

## [0.1.0-beta.12] - 2026-08-24

### Added

- Let users explicitly confirm and index the current Markdown when repeated reconversion still triggers a conservative conversion-quality rule, after a fresh scan and an explicit safety review prompt.
- Show the exact affected pages for page-scoped conversion repairs and start the repair directly from the document quality row.

### Changed

- Reconvert only the diagnosed problem pages when page-level source evidence is available, while reusing validated cache entries for healthy pages.
- Keep the strict conversion-quality gate as the default path while marking a confirmed document as quality-degraded, retaining its blocking issue codes and recording the confirmation in the conversion audit trail.
- Continue excluding detected unreliable pages from answer evidence after a document-level confirmation.

### Fixed

- Preserve the previous Markdown, assets, and page cache before a targeted repair; automatically restore them if the fresh result still fails the gate, leaves a requested page unreliable, or introduces a new blocking issue.
- Rebuild stale conversion-quality state from the current Markdown and artifacts before blocking indexing again, so an already-good conversion can recover without being trapped by an older failed scan.
- Keep in-answer reference markers bracketed and mapped to the available citation detail when a stored anchor is stale, and provide grounded guide/relevance copy for SPAD noise-source passages without waiting for LLM polishing.

## [0.1.0-beta.11] - 2026-08-19

### Changed

- Temporarily withhold the project evidence-matrix workspace and its matrix-dependent research brief, research gap, and project-status entrances from ordinary downloadable builds while the synthesis quality contract is redesigned. Existing APIs and saved data remain intact, and internal regression builds continue to exercise the complete workflow.
- Remove the evidence-matrix section and screenshots from the first public product article so the launch story only advertises surfaces that meet the current user-facing quality bar.

### Fixed

- Recover multi-page bibliographies more reliably when two-column PDF extraction weakens reference-block signals or leaves a terminal line-wrap hyphen.
- Preserve trustworthy figures, tables, captions, and existing prose while source-backed repair adds only genuinely missing page prose, avoiding duplicated structured content in repaired Markdown.

### Quality

- Add an explicit release-isolation browser gate proving that ordinary builds expose none of the temporarily withheld entry points, while the unchanged internal evidence-workflow suite remains enabled and passing.

## [0.1.0-beta.10] - 2026-08-19

### Added

- Add a guided first-success path that takes a new user from text-model setup through document preparation to the first grounded answer, while keeping vision setup optional and exposing the application-managed PDF and Markdown directories.
- Persist PDF conversion jobs in the library database and surface interrupted work as an explicit, user-controlled recovery action after restart. Recovery reuses validated page-cache artifacts without storing API keys or silently spending model credits.

### Changed

- Share one work-conserving provider-inflight ceiling across simultaneous converter processes, keep source-order page submission, and use eight inflight vision requests by default for bounded multi-document throughput.
- Require paired structural-quality comparison for converter performance candidates. Rejected page-scheduling, adaptive-budget, and text-local vision-bypass experiments are removed from the runtime and formal artifact.

### Fixed

- Keep missing source files and missing vision credentials in actionable recovery states instead of retrying in a loop or leaving a conversion permanently spinning.
- Make recovery idempotent, preserve the task identity across restart, follow source-file renames, and prevent stale interrupted jobs from duplicating documents or indexes.

## [0.1.0-beta.9] - 2026-08-18

### Added

- Add a standard per-user Windows installer with Start menu integration, an optional desktop shortcut, in-place upgrades, and a normal uninstaller; system Python, Node.js, and administrator privileges are not required.
- Add an Authenticode-ready release path for the native launcher, installer, and uninstaller. A trusted certificate can be supplied through protected CI secrets; without one, beta artifacts are explicitly recorded as unsigned instead of implying trust.

### Changed

- Publish the installer alongside the portable ZIP, each with an independent SHA-256 checksum and machine-readable manifest.
- Preserve `%LOCALAPPDATA%\Pi_zaya` across installer upgrades and uninstall. The Windows gate now installs from a clean profile, exercises the embedded runtime, performs an in-place reinstall, uninstalls, and verifies that user data remains.

## [0.1.0-beta.8] - 2026-08-18

### Added

- Add a small native `Pi_zaya.exe` Windows launcher with the product icon, single-instance behavior, a system-tray menu, direct access to logs and user data, and bounded Chinese startup errors.
- Let the portable launcher automatically select another loopback port when the preferred port is occupied, with bounded startup and confirmed safe-stop behavior.

### Changed

- Make `Pi_zaya.exe` the primary portable-package entrypoint while retaining the start and stop command scripts as diagnostic fallbacks.
- Exercise the native launcher and an intentionally occupied preferred port in the packaged clean-profile smoke gate before release publication.

## [0.1.0-beta.7] - 2026-08-18

### Added

- Ship a dedicated `README-中文.md` in the Windows portable package with startup, API/model setup, data-location, update, and checksum instructions.
- Add safe provider detection and live model discovery for Qwen, DeepSeek, OpenAI, and custom OpenAI-compatible endpoints, with text/vision model-category filtering.
- Provide provider and model dropdowns while preserving free-form model IDs for private, newly released, or otherwise unlisted models.

### Changed

- Bound interactive model discovery to five seconds and connection tests to twelve seconds, disable automatic retries, and add client-side cancellation so unavailable or mismatched providers cannot leave Settings stuck loading.
- Treat generic `sk-` credentials as ambiguous instead of probing multiple providers; the user selects the intended provider before the key is sent anywhere.

## [0.1.0-beta.6] - 2026-08-18

### Added

- Show a dismissible first-run model setup guide when no text-model API key is configured, with a direct, focused path into text credentials and clear guidance that the vision connection is optional but recommended.

### Changed

- Run the formal Windows package acceptance from the checksum-verified ZIP after fresh extraction, with an isolated Windows profile, an empty credential environment, no Python or Node.js on `PATH`, and the default `%LOCALAPPDATA%\Pi_zaya` data path.
- Verify that a clean packaged launch does not inherit a text-model API key before publishing the release assets.

## [0.1.0-beta.5] - 2026-08-18

### Fixed

- Show project-only literature-basket actions only after the active project context is ready, preventing an early evidence-matrix or research-brief click from being discarded during conversation restoration.
- Keep research-gap, evidence-matrix, and research-brief actions disabled while basket metadata is still updating, so a background refresh cannot consume the user's first click.
- Pre-transform large lazy routes and run the Windows core browser suite serially, separating dev-server cold readiness from unchanged functional assertions and interaction budgets.
- Preserve Playwright traces and screenshots on the first failed attempt and upload them from CI and Windows release runs for actionable browser-gate diagnostics.
- Require an untagged Windows release workflow preflight before creating the next immutable beta tag.

## [0.1.0-beta.4] - 2026-08-18

### Fixed

- Scope the generated-artifact ignore rule to the repository root so the Windows portable build and packaged-runtime smoke scripts are tracked and available on clean release runners.
- Make the packaged-runtime smoke gate require the bundled MIT license and reject artifacts whose manifest reports a dirty source tree.
- Wait for restored conversation and project-shelf state before evidence-matrix browser tests open the workspace, preserving the full comparison-review assertions under slow parallel runners.

## [0.1.0-beta.3] - 2026-08-18

### Fixed

- Make the research-gap browser acceptance test wait for restored conversation and project-shelf state before exercising the workspace, eliminating a slow-runner hydration race without relaxing its assertions.

## [0.1.0-beta.2] - 2026-08-18

### Fixed

- Force UTF-8 for Python processes in the Windows release workflow so Unicode research fixtures and conversion paths cannot fail under the runner's legacy console encoding.

## [0.1.0-beta.1] - 2026-08-17

First downloadable beta candidate:

- FastAPI + React desktop-local product path with evidence-grounded PDF Q&A, traceable citations, literature baskets, evidence matrices, research briefs, and research gap/status workflows.
- Conversion quality center with anchored Markdown, safe repair, structured indexing, per-document concurrent task control, cancellation, terminal outcomes, and precise conversion/index retry actions.
- Canonical application version exposed by the API and update panel, including correct prerelease ordering.
- Windows x64 portable ZIP build with a bundled Python runtime and prebuilt frontend; Node.js and system Python are not required for the formal artifact.
- Desktop launcher and safe stop command, release manifest, SHA-256 checksum, and `%LOCALAPPDATA%\Pi_zaya` user-data isolation.
- Tag-driven Windows build that reruns backend, frontend, research-quality, conversion-quality, and packaged-runtime smoke gates before creating a GitHub prerelease.
- Project source and release artifacts licensed under the MIT License.

Known beta boundaries:

- Background conversion state and the recent-result journal are process-local. A restart does not resume queued or active work.
- The portable package is unsigned and has no installer or automatic updater. Updates replace the application folder while preserving the separate user-data directory.
- Model access still requires user-supplied provider credentials.
