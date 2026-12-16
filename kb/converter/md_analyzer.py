"""
Markdown Quality Analyzer

Analyzes generated markdown to identify potential issues and improvements.
"""
from __future__ import annotations

import re
from typing import List, Dict, Tuple
from dataclasses import dataclass
from pathlib import Path

from .figure_caption_check import verified_caption_lines
from .pdf_delimiters import UNREADABLE
from .tables import split_markdown_table_cells
from .text_utils import _looks_like_body_figure_reference_sentence


_IMAGE_MD_RE = re.compile(r'!\[([^\]]*)\]\(([^)]*)\)')
_CAPTION_PREFIX_RE = re.compile(
    r'^\s*(?:#{1,6}\s+)?(?:\*{1,2}\s*)?'
    r'(?:(?:Extended|Supplementary)\s+Data\s+)?'
    r'(?:Fig\.?|Figure|Table|Algorithm)(?!s\b)\s*'
    r'(?:S?\d+[A-Za-z]?|[A-Z](?:\.\d+)?|[IVXLC]+)\b',
    re.IGNORECASE,
)
_REFERENCE_HEADING_RE = re.compile(
    r"^(?:References?(?:\s+and\s+Notes)?|Reference\s+List|Bibliography|Literature\s+Cited|Works\s+Cited)$",
    re.IGNORECASE,
)
_SOURCE_TABLE_EVIDENCE_RE = re.compile(r"^Table\s+evidence\s*[.:]", re.IGNORECASE)


def _strip_caption_markup(text: str) -> str:
    out = str(text or "").strip()
    out = re.sub(r'^\s*#{1,6}\s+', '', out)
    out = out.strip()
    out = re.sub(r'^\*{1,2}\s*', '', out)
    out = re.sub(r'\s*\*{1,2}\s*$', '', out)
    return out.strip()


def caption_prefix_matches(text: str, prefix: re.Pattern[str]) -> bool:
    """A numbered narrative subject is neither a caption nor a nearby image label."""
    return bool(prefix.match(text)) and not _looks_like_body_figure_reference_sentence(text)


def _looks_like_caption_line(text: str) -> bool:
    clean = _strip_caption_markup(text)
    return caption_prefix_matches(clean, _CAPTION_PREFIX_RE) or bool(_SOURCE_TABLE_EVIDENCE_RE.match(clean))


def _is_equation_image(match: re.Match[str]) -> bool:
    alt = str(match.group(1) or "").strip()
    target = str(match.group(2) or "").strip()
    return bool(
        re.fullmatch(r"(?:equation|formula|math)", alt, flags=re.IGNORECASE)
        or re.search(
            r"(?:^|[/\\_.-])(?:eq|equation|formula)(?:[/\\_.-]|\d)",
            target,
            flags=re.IGNORECASE,
        )
    )


def _image_alt_has_descriptive_caption(text: str) -> bool:
    clean = _strip_caption_markup(text)
    match = _CAPTION_PREFIX_RE.match(clean)
    if not match:
        return False
    tail = clean[match.end() :].strip(" .:|-")
    if len(re.findall(r"[A-Za-z]{3,}", tail)) >= 3:
        return True
    # Scientific figure alt text often uses panel labels plus a concise noun phrase.
    return bool(len(tail) >= 28 and re.search(r"[A-Za-z]{3,}", tail))


@dataclass
class QualityIssue:
    """Represents a quality issue found in the markdown."""
    category: str  # 'heading', 'formula', 'table', 'reference', 'noise', etc.
    severity: str  # 'error', 'warning', 'info'
    message: str
    line_number: int
    suggestion: str = ""


class MarkdownAnalyzer:
    """Analyzes markdown quality and suggests improvements."""
    
    def __init__(self):
        self.issues: List[QualityIssue] = []
        self.heading_levels: List[int] = []
        self.reference_section_start: int = -1
        
    def analyze(self, md_content: str, md_path: Path | None = None) -> List[QualityIssue]:
        """Analyze markdown content and return list of issues."""
        self.issues = []
        self.heading_levels = []
        self.reference_section_start = -1
        
        lines = md_content.splitlines()
        
        # Analyze headings
        self._analyze_headings(lines)
        
        # Analyze formulas
        self._analyze_formulas(lines)
        
        # Analyze tables
        self._analyze_tables(lines)
        
        # Analyze references
        self._analyze_references(lines)
        
        # Analyze noise
        self._analyze_noise(lines)
        
        # Analyze structure
        self._analyze_structure(lines)
        
        # Analyze captions
        self._analyze_captions(lines, md_path)
        
        return self.issues
    
    def _analyze_headings(self, lines: List[str]) -> None:
        """Analyze heading hierarchy and consistency."""
        current_levels = [0]  # Track heading levels
        
        for i, line in enumerate(lines, 1):
            # Check for markdown headings
            match = re.match(r'^(#{1,6})\s+(.+)$', line)
            if match:
                level = len(match.group(1))
                text = match.group(2).strip()
                numbered_section_like = bool(
                    re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z]", text)
                )
                appendix_section_like = bool(
                    re.match(r"^[A-Z](?:\.\d+)+\.?\s+[A-Z][A-Za-z]", text)
                )
                
                # Check if heading looks like a formula (common mistake)
                if (not numbered_section_like) and (not appendix_section_like) and (
                   re.search(r'^\s*[A-Z]?\s*\d+\s*[a-z]', text) or \
                   re.search(r'^\s*\d+\s*[a-z]+\s*[+\-]', text) or \
                   re.search(r'^\s*[a-z]\s*\d+', text) or \
                   (len(text) <= 10 and re.search(r'\d+.*[a-z]|[a-z].*\d+', text) and not re.search(r'[A-Z]{2,}', text))
                ):
                    self.issues.append(QualityIssue(
                        category='heading',
                        severity='error',
                        message=f'Heading looks like a formula: "{text[:50]}"',
                        line_number=i,
                        suggestion='This should be classified as math, not heading. Check formula detection.'
                    ))
                    continue
                
                # Check for skipped levels (e.g., H1 -> H3)
                if level > current_levels[-1] + 1:
                    self.issues.append(QualityIssue(
                        category='heading',
                        severity='warning',
                        message=f'Heading level skipped: H{current_levels[-1]} -> H{level}',
                        line_number=i,
                        suggestion=f'Consider using H{current_levels[-1] + 1} instead'
                    ))
                
                # Update current levels
                while len(current_levels) > 0 and current_levels[-1] >= level:
                    current_levels.pop()
                current_levels.append(level)
                self.heading_levels.append(level)
                
                # Check for very long headings
                if len(text) > 100:
                    self.issues.append(QualityIssue(
                        category='heading',
                        severity='info',
                        message=f'Very long heading: {len(text)} characters',
                        line_number=i,
                        suggestion='Consider shortening or splitting'
                    ))
                
                # Check for headings that look like body text
                if len(text.split()) > 15:
                    self.issues.append(QualityIssue(
                        category='heading',
                        severity='warning',
                        message=f'Heading looks like body text: {len(text.split())} words',
                        line_number=i,
                        suggestion='Verify this is actually a heading'
                    ))
                
                # Check for headings that look like captions
                if re.match(r'^\s*(?:Fig\.|Figure|Table|Algorithm)\s*(?:\d+|[IVXLC]+)', text, re.IGNORECASE):
                    self.issues.append(QualityIssue(
                        category='heading',
                        severity='error',
                        message=f'Heading looks like a caption: "{text[:50]}"',
                        line_number=i,
                        suggestion='This should be classified as caption, not heading.'
                    ))
    
    def _analyze_formulas(self, lines: List[str]) -> None:
        """Analyze formula formatting."""
        in_formula = False
        formula_start = 0
        formula_count = 0
        potential_formulas_as_headings = []
        
        for i, line in enumerate(lines, 1):
            # Check for block formulas ($$)
            if re.match(r'^\s*\$\$\s*$', line):
                if in_formula:
                    # End of formula
                    formula_lines = i - formula_start
                    formula_body = " ".join(lines[formula_start:i - 1])
                    if re.search(r"\b(?:Proposition|Theorem|Lemma)\b", formula_body) and len(re.findall(r"\b[A-Za-z]{3,}\b", formula_body)) >= 4:
                        self.issues.append(QualityIssue(
                            category='formula',
                            severity='error',
                            message='Proposition prose was classified as display math',
                            line_number=formula_start,
                            suggestion='Reconvert the page and preserve mixed inline-equation prose.'
                        ))
                    if formula_lines < 2:
                        self.issues.append(QualityIssue(
                            category='formula',
                            severity='warning',
                            message='Very short formula block',
                            line_number=formula_start,
                            suggestion='Verify formula is complete'
                        ))
                    in_formula = False
                    formula_count += 1
                else:
                    in_formula = True
                    formula_start = i
            
            # Check for inline formulas
            if re.search(r'\$[^$]+\$', line) and not in_formula:
                # Check for unclosed formulas
                dollar_count = line.count('$')
                if dollar_count % 2 != 0:
                    self.issues.append(QualityIssue(
                        category='formula',
                        severity='error',
                        message='Unclosed inline formula',
                        line_number=i,
                        suggestion='Check for missing $ delimiter'
                    ))
            
            # Check for formulas that might have been misclassified as headings
            if re.match(r'^#+\s+', line):
                text = re.sub(r'^#+\s+', '', line).strip()
                # Check if it looks like a formula
                if re.search(r'^\s*[A-Z]?\s*\d+\s*[a-z]', text) or \
                   re.search(r'^\s*\d+\s*[a-z]+\s*[+\-]', text) or \
                   (len(text) <= 15 and re.search(r'\d+.*[a-z]|[a-z].*\d+', text) and '=' in text):
                    potential_formulas_as_headings.append((i, text[:50]))
        
        if potential_formulas_as_headings:
            self.issues.append(QualityIssue(
                category='formula',
                severity='error',
                message=f'Found {len(potential_formulas_as_headings)} formulas misclassified as headings',
                line_number=potential_formulas_as_headings[0][0],
                suggestion='These should be in $$ blocks, not headings. Check formula detection logic.'
            ))

        for i, line in enumerate(lines, 1):
            if not re.search(r"^[a-z]{2,6}\s+from the\s+.+\bconditional on\b", line.strip(), re.I):
                continue
            nearby = " ".join(lines[max(0, i - 7):i])
            if "Proposition" in nearby and re.search(r"!\[(?:Equation|Formula|Math)\]", nearby, re.I):
                self.issues.append(QualityIssue(
                    category='formula',
                    severity='error',
                    message='Truncated proposition condition after an equation asset',
                    line_number=i,
                    suggestion='Reconvert the page; an inline equation crop dropped surrounding prose.'
                ))
        
        # Check formula count
        if formula_count == 0 and len(lines) > 50:
            # Large document with no formulas might indicate detection issues
            self.issues.append(QualityIssue(
                category='formula',
                severity='info',
                message='No formulas detected in document',
                line_number=1,
                suggestion='If document contains math, check formula detection'
            ))
    
    def _analyze_tables(self, lines: List[str]) -> None:
        """Analyze table formatting."""
        in_table = False
        in_formula = False
        table_start = 0
        table_rows = []

        def finish_table() -> None:
            nonlocal in_table, table_rows
            if not in_table:
                return
            if len(table_rows) < 2:
                self.issues.append(QualityIssue(
                    category='table',
                    severity='warning',
                    message='Table with less than 2 rows',
                    line_number=table_start,
                    suggestion='Verify table is complete'
                ))
            else:
                col_counts = [len(split_markdown_table_cells(row)) for row in table_rows]
                if len(set(col_counts)) > 1:
                    self.issues.append(QualityIssue(
                        category='table',
                        severity='error',
                        message=f'Inconsistent column counts: {col_counts}',
                        line_number=table_start,
                        suggestion='Fix table alignment'
                    ))
            in_table = False
            table_rows = []
        
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if re.match(r'^\s*\$\$\s*$', line):
                if in_table:
                    finish_table()
                in_formula = not in_formula
                continue
            if in_formula:
                continue
            looks_md_table = (
                stripped.startswith('|')
                and stripped.count('|') >= 2
                and (
                    stripped.endswith('|')
                    or (i < len(lines) and str(lines[i] or '').strip().startswith('|'))
                )
                and not stripped.startswith('```')
                and not re.match(r'^\s*\*\*(?:Figure|Table)\s+\w+\.\*\*\s+\|', stripped, re.IGNORECASE)
            )
            if looks_md_table:
                if not in_table:
                    in_table = True
                    table_start = i
                    table_rows = []
                table_rows.append(line)
            else:
                if in_table:
                    finish_table()
        finish_table()
    
    def _analyze_references(self, lines: List[str]) -> None:
        """Analyze references section."""
        in_references = False
        ref_start = 0
        ref_count = 0
        
        for i, line in enumerate(lines, 1):
            # Check for REFERENCES heading
            heading = re.match(r'^#+\s*(.+?)\s*$', line)
            if heading and _REFERENCE_HEADING_RE.fullmatch(str(heading.group(1) or "").strip()):
                in_references = True
                ref_start = i
                self.reference_section_start = i
                continue
            
            if in_references:
                # Count reference-like lines
                # References typically have: author, year, title, journal, etc.
                if re.search(r'\b(?:19|20)\d{2}\b', line):  # Year
                    if re.search(r'\b(?:doi|http|arxiv|vol\.|pp\.|pages?)\b', line, re.IGNORECASE):
                        ref_count += 1
                    elif len(line.strip()) > 30 and ',' in line:
                        ref_count += 1
        
        if in_references and ref_count < 5:
            self.issues.append(QualityIssue(
                category='reference',
                severity='warning',
                message=f'References section has only {ref_count} potential references',
                line_number=ref_start,
                suggestion='Verify references were extracted correctly'
            ))
    
    def _analyze_noise(self, lines: List[str]) -> None:
        """Analyze for noise patterns."""
        noise_patterns = [
            (r'^ACM Trans\.', 'ACM journal header'),
            (r'^Publication date:', 'Publication metadata'),
            (r'^PDF Download', 'PDF download link'),
            (r'^Total Citations:', 'Citation count'),
            (r'^RESEARCH-ARTICLE', 'Article type marker'),
            (r'^Latest updates:', 'Update notice'),
        ]
        
        reported = False
        for i, line in enumerate(lines, 1):
            if re.fullmatch(r"<!--\s*kb_page:\s*[1-9]\d*\s*-->", line.strip()):
                reported = False
            elif not reported and UNREADABLE.search(line):
                self.issues.append(QualityIssue(
                    category="glyph", severity="info", line_number=i,
                    message="This page contains an unidentified PDF symbol.",
                    suggestion="Verify symbols and formulas on the original page before citing them.",
                ))
                reported = True
            for pattern, desc in noise_patterns:
                if re.match(pattern, line, re.IGNORECASE):
                    self.issues.append(QualityIssue(
                        category='noise',
                        severity='warning',
                        message=f'Potential noise detected: {desc}',
                        line_number=i,
                        suggestion='Consider removing this line'
                    ))
    
    def _analyze_captions(self, lines: List[str], md_path: Path | None = None) -> None:
        """Analyze figure and table captions."""
        captions_found = []
        images_found = []
        images_with_caption_alt = set()
        
        for i, line in enumerate(lines, 1):
            # Check for images
            image_matches = [
                match for match in _IMAGE_MD_RE.finditer(line) if not _is_equation_image(match)
            ]
            if image_matches:
                images_found.append(i)
                if any(_image_alt_has_descriptive_caption(match.group(1) or "") for match in image_matches):
                    images_with_caption_alt.add(i)
            
            # Check for captions (bold/italic/plain, including Extended Data figures).
            is_caption = _looks_like_caption_line(line)
            if is_caption and re.match(r'^\s*\*', line):
                captions_found.append(i)
            # Also check non-italicized captions
            elif is_caption:
                # Check if it's not a heading
                if not re.match(r'^#+\s+', line):
                    captions_found.append(i)
                    self.issues.append(QualityIssue(
                        category='caption',
                        severity='info',
                        message=f'Caption found but not italicized: "{line[:60]}"',
                        line_number=i,
                        suggestion='Captions should be italicized (*text*)'
                    ))
                else:
                    captions_found.append(i)
        
        # Check if images have nearby captions
        verified = None
        for img_line in images_found:
            if img_line in images_with_caption_alt:
                continue
            has_caption = False
            # Captions in converted papers can appear above the image, or below it
            # after blank lines/page anchors/asset sidecar comments.
            start = max(1, img_line - 6)
            end = min(len(lines), img_line + 8)
            for j in range(start, end + 1):
                if j in captions_found:
                    has_caption = True
                    break
            if not has_caption:
                if verified is None:
                    verified = verified_caption_lines(md_path, lines)
                if img_line in verified:
                    continue
                self.issues.append(QualityIssue(
                    category='caption',
                    severity='warning',
                    message=f'Image at line {img_line} has no nearby caption',
                    line_number=img_line,
                    suggestion='Consider adding a caption for the figure'
                ))
        
        if len(images_found) > 0 and len(captions_found) == 0 and len(images_with_caption_alt) == 0:
            self.issues.append(QualityIssue(
                category='caption',
                severity='warning',
                message=f'Found {len(images_found)} images but no captions',
                line_number=images_found[0] if images_found else 1,
                suggestion='Check if captions were properly extracted'
            ))
    
    def _analyze_structure(self, lines: List[str]) -> None:
        """Analyze overall document structure."""
        # Check for very long paragraphs
        current_para = []
        para_start = 0
        in_references = False

        def flush_paragraph() -> None:
            nonlocal current_para
            if len(current_para) > 20:
                self.issues.append(QualityIssue(
                    category='structure',
                    severity='info',
                    message=f'Very long paragraph: {len(current_para)} lines',
                    line_number=para_start,
                    suggestion='Consider breaking into smaller paragraphs'
                ))
            current_para = []

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            heading = re.match(r'^#{1,6}\s+(.+)$', stripped)
            if heading:
                flush_paragraph()
                heading_text = str(heading.group(1) or "").strip()
                if _REFERENCE_HEADING_RE.fullmatch(heading_text):
                    in_references = True
                elif in_references:
                    in_references = False
                continue
            if in_references:
                continue
            if not stripped:
                flush_paragraph()
            elif not stripped.startswith('#') and not stripped.startswith('|') and not stripped.startswith('```'):
                if not current_para:
                    para_start = i
                current_para.append(line)
        flush_paragraph()
        
        # Check heading distribution
        if self.heading_levels:
            h1_count = sum(1 for h in self.heading_levels if h == 1)
            if h1_count == 0:
                self.issues.append(QualityIssue(
                    category='structure',
                    severity='info',
                    message='No H1 headings found',
                    line_number=1,
                    suggestion='Consider adding a main title'
                ))
            elif h1_count > 5:
                self.issues.append(QualityIssue(
                    category='structure',
                    severity='warning',
                    message=f'Many H1 headings: {h1_count}',
                    line_number=1,
                    suggestion='Consider using H2/H3 for subsections'
                ))
    
    def generate_report(self) -> str:
        """Generate a human-readable quality report."""
        if not self.issues:
            return "✓ No quality issues detected.\n"
        
        report = ["# Markdown Quality Analysis Report\n"]
        
        by_category = {}
        for issue in self.issues:
            by_category.setdefault(issue.category, []).append(issue)
        
        for category, issues in sorted(by_category.items()):
            report.append(f"\n## {category.upper()} Issues ({len(issues)})\n")
            for issue in issues:
                severity_icon = {
                    'error': '❌',
                    'warning': '⚠️',
                    'info': 'ℹ️'
                }.get(issue.severity, '•')
                report.append(
                    f"{severity_icon} **Line {issue.line_number}** ({issue.severity}): "
                    f"{issue.message}"
                )
                if issue.suggestion:
                    report.append(f"   💡 Suggestion: {issue.suggestion}")
                report.append("")
        
        return "\n".join(report)
