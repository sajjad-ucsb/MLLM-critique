"""
prompts.py — Prompt templates for critique generation.

Template / CLI condition       Paper name
INITIAL_PROMPT       initial   Open-Hinted
INITIAL_PROMPT_SHORT short     Capped-Hinted
INITIAL_PROMPT_FOCUSED focused Capped-Plain (primary condition)
INITIAL_PROMPT_NATURAL natural Multi-Plain
INITIAL_PROMPT_3IN1  3in1      Multi-Hinted
INITIAL_PROMPT_BARE  bare      Unguided
INITIAL_PROMPT_MATCHED60/45    Capped-Plain at 30-60 / 20-45 words
"""

# Open-Hinted: persona + aspect hint, no length cap
INITIAL_PROMPT = (
    "You are an experienced photographer browsing r/photocritique, an online "
    "community where photographers share their work and receive constructive feedback.\n\n"
    "A user posted this photo with the title: \"{title}\""
    "{body_section}"
    "\n\nWrite one well-reasoned critique of this photo. Cover relevant aspects such as "
    "composition, lighting, color, focus, or emotional impact. Be specific and constructive."
)

# Short prompt — length-constrained to match human response distribution
INITIAL_PROMPT_SHORT = (
    "You are an experienced photographer browsing r/photocritique, an online "
    "community where photographers share their work and receive constructive feedback.\n\n"
    "A user posted this photo with the title: \"{title}\""
    "{body_section}"
    "\n\nWrite one well-reasoned critique of this photo in 50-150 words. Cover relevant aspects such as "
    "composition, lighting, color, focus, or emotional impact. Be specific and constructive."
)


def format_initial_short(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_SHORT.format(title=title, body_section=body_section)


# 3-in-1 prompt — asks for three critiques in a single pass
INITIAL_PROMPT_3IN1 = (
    "You are an experienced photographer browsing r/photocritique, an online "
    "community where photographers share their work and receive constructive feedback.\n\n"
    "A user posted this photo with the title: \"{title}\""
    "{body_section}"
    "\n\nWrite three independent critiques of this photo, each in 50-150 words. "
    "Focus each on a different angle (e.g. one on composition, "
    "one on lighting and color, one on emotional impact or storytelling). "
    "Be specific and constructive.\n\n"
    "Format your response exactly as:\n"
    "Critique 1:\n[critique]\n\n"
    "Critique 2:\n[critique]\n\n"
    "Critique 3:\n[critique]"
)


def format_initial_3in1(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_3IN1.format(title=title, body_section=body_section)


# Bare prompt — absolute minimum, no persona, no hints, no length constraint
INITIAL_PROMPT_BARE = (
    "A user posted this photo on r/photocritique with the title: \"{title}\""
    "{body_section}"
    "\n\nWrite a critique of this photo."
)


def format_initial_bare(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_BARE.format(title=title, body_section=body_section)


# Natural prompt — minimal framing, no persona, 3 critiques as comments
INITIAL_PROMPT_NATURAL = (
    "A user posted this photo on r/photocritique with the title: \"{title}\""
    "{body_section}"
    "\n\nWrite three different critiques of this photo as comments on this post. "
    "Each critique should be 50-150 words.\n\n"
    "Format your response exactly as:\n"
    "Critique 1:\n[critique]\n\n"
    "Critique 2:\n[critique]\n\n"
    "Critique 3:\n[critique]"
)


def format_initial_natural(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_NATURAL.format(title=title, body_section=body_section)


# Focused prompt — length-constrained, no aspect hints
INITIAL_PROMPT_FOCUSED = (
    "You are an experienced photographer browsing r/photocritique, an online "
    "community where photographers share their work and receive constructive feedback.\n\n"
    "A user posted this photo with the title: \"{title}\""
    "{body_section}"
    "\n\nProvide a focused critique in 50-150 words. Be specific and constructive."
)


def format_initial_focused(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_FOCUSED.format(title=title, body_section=body_section)


# Length-matched prompts — CAPPED-PLAIN with only the word range changed, so
# that length is the single manipulated variable.
#
# Human critiques on the OP-clean benchmark are much shorter than the 50-150
# range allows: mean 54 words, median 36, p25 20, p75 66. Models also write to
# the TOP of whatever range they are given (medians of 108-154 under the 50-150
# cap), so the upper bound is what actually sets output length. Two ranges are
# provided: 30-60 targets the human mean, 20-45 targets the human median.
INITIAL_PROMPT_MATCHED60 = (
    "You are an experienced photographer browsing r/photocritique, an online "
    "community where photographers share their work and receive constructive feedback.\n\n"
    "A user posted this photo with the title: \"{title}\""
    "{body_section}"
    "\n\nProvide a focused critique in 30-60 words. Be specific and constructive."
)

INITIAL_PROMPT_MATCHED45 = (
    "You are an experienced photographer browsing r/photocritique, an online "
    "community where photographers share their work and receive constructive feedback.\n\n"
    "A user posted this photo with the title: \"{title}\""
    "{body_section}"
    "\n\nProvide a focused critique in 20-45 words. Be specific and constructive."
)


def format_initial_matched60(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_MATCHED60.format(title=title, body_section=body_section)


def format_initial_matched45(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT_MATCHED45.format(title=title, body_section=body_section)


def format_initial(title: str, body: str) -> str:
    body_section = f"\n\n{body.strip()}" if body and body.strip() else ""
    return INITIAL_PROMPT.format(title=title, body_section=body_section)
