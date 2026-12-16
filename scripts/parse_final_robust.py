"""Robust offline and future-run answer parsing for QS pilot.

Preserve the exact original model continuation in JSONL['raw']; normalize only
for parsing and *observable-text* linguistic analysis. No gold-label lookup.
"""
from __future__ import annotations
import re

# These appear in one local tokenizer's decoded generations instead of spaces/newlines.
BYTE_BPE_SPACES = {'Ġ': ' ', 'Ċ': '\n'}

SPECIAL_MARKERS = re.compile(
    r'<\|[^<>\r\n]{1,100}\|>|<｜[^<>\r\n]{1,100}｜>|</?s>|</?think>|\[/?(?:THINK|INST)\]',
    flags=re.I,
)

# Restrict parsing to a dedicated final label, not arbitrary equations or numbers.
# Markdown emphasis can surround just the label: '**FINAL:**199'.
# Some checkpoints prepend '**ANSWER:** FINAL:358'.
FINAL_LINE = re.compile(
    r'^\s*(?:ANSWER\s*:\s*)?FINAL\s*:\s*([-+]?\d+)\s*[.!]?\s*$',
    flags=re.I,
)
FINAL_ANSWER_HEADING = re.compile(r'^\s*Final\s+Answer\s*:', flags=re.I)
BOXED_NUMBER = re.compile(r'\\boxed\s*\{\s*([-+]?\d+)\s*\}')


def normalize_visible(raw: str) -> str:
    """Repair visible BPE representations without altering archived raw bytes."""
    s = raw or ''
    if 'Ġ' in s or 'Ċ' in s:
        for before, after in BYTE_BPE_SPACES.items():
            s = s.replace(before, after)
    return s


def final_answer_section(raw: str) -> str:
    """Prefer visible answer channel, excluding instructions inside analysis.

    GPT-OSS generations may contain 'FINAL: <n>' quoted in an analysis channel.
    For models with </think>, prefer content after final closing think marker.
    If neither delimiter exists, fall back to entire completion (not prompt).
    """
    s=normalize_visible(raw)
    marker=re.search(r'<\|channel\|>\s*final\s*<\|message\|>',s,flags=re.I)
    if marker:
        return s[marker.end():]
    marker=re.search(r'<\|im_start\|>assistant<\|meta_sep\|>final',s,flags=re.I)
    if marker:
        return s[marker.end():]
    closing=list(re.finditer(r'</think>|\[/THINK\]|</analysis>',s,flags=re.I))
    if closing:
        return s[closing[-1].end():]
    return s


def parse_final(raw: str):
    """Return (integer|None, reason), using only explicit answer labels.

    Multiple distinct FINAL labels within the answer section are ambiguous.
    Do not infer a number from arbitrary arithmetic, nor use gold answer.
    """
    section=final_answer_section(raw)
    section=SPECIAL_MARKERS.sub('\n',section)
    matches=[]
    for line in section.splitlines():
        # Markdown emphasis is purely formatting; do not let it split the label.
        clean_line=line.replace('**','').replace('__','').strip()
        m=FINAL_LINE.fullmatch(clean_line)
        if m:
            matches.append(int(m.group(1)))
    if matches:
        if len(set(matches)) != 1:
            return None, 'conflicting_final_lines'
        return matches[-1], 'explicit_final'

    # Conservative fallback for DeepSeek-style final answers.
    # A boxed value qualifies ONLY after an explicit "Final Answer:" label
    # in the visible answer section. Never infer from arbitrary math boxes.
    lines = [line.replace('**', '').replace('__', '').strip()
             for line in section.splitlines()]
    boxed_finals = []
    for i, line in enumerate(lines):
        if FINAL_ANSWER_HEADING.match(line):
            # The answer may follow on the next line(s) inside \[...\],
            # or appear later on its own line after explanatory prose.
            chunk = '\n'.join(lines[i:i+14])
            boxed_finals.extend(int(n) for n in BOXED_NUMBER.findall(chunk))
    if boxed_finals:
        if len(set(boxed_finals)) != 1:
            return None, 'conflicting_boxed_finals'
        return boxed_finals[-1], 'boxed_final_answer'
    return None, 'no_final_line'
