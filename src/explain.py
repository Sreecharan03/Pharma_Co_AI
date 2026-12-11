"""Grounded clinical explanation with an LLM (Groq).

The model prediction, the user's inputs and the retrieved similar profiles are passed as facts; the prompt forbids
inventing anything beyond them and states that severity labels come from a keyword rule, not a clinician.
"""
import os

SYSTEM_PROMPT = (
    "You are a clinical pharmacovigilance assistant writing for healthcare professionals. Use only the facts you are "
    "given. If the evidence is thin or the ingredients are unknown, say so. Do not invent side effects, doses or "
    "studies. Severity labels in the data come from a keyword rule over listed side effects, not from clinical "
    "assessment. Be concise and recommend consulting a clinician for any serious reaction."
)
# llama-3.1-8b-instant, used by the first project, is no longer available on the account; override with GROQ_MODEL if needed
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


def build_prompt(drug, uses, composition, therapeutic, probabilities, severity, mode, similar, symptoms=None, recorded=None):
    lines = [
        f"Drug: {drug}",
        f"Ingredients: {composition or 'not provided'}",
        f"Uses: {uses}",
        f"Therapeutic class: {therapeutic}",
        "Model output (probabilities): " + ", ".join(f"{k} {v:.0%}" for k, v in probabilities.items()),
        f"Reported severity ({mode} setting): {severity}",
    ]
    if symptoms:
        lines.append(f"Symptoms reported by the user: {symptoms}")
    if recorded:
        lines.append(f"This medicine is in the dataset. Recorded severity {recorded['severity']}; "
                     f"recorded side effects: {recorded['side_effects'][:300]}")
    lines.append("\nSimilar drug profiles from the database (evidence, not predictions):")
    for i, c in enumerate(similar, 1):
        lines.append(f"{i}. {', '.join(c['examples'])} | ingredients: {c['composition'] or 'n/a'} | "
                     f"severity {c['severity']} | side effects: {c['side_effects'][:220]}")
    lines.append("\nWrite four short parts: (1) the likely side-effect profile, (2) why this severity was reported, "
                 "(3) what to monitor, (4) how the similar profiles compare. Keep it under 200 words.")
    return "\n".join(lines)


def generate(prompt, api_key=None, timeout=30):
    """Return the explanation text. Raises RuntimeError with a safe message when no key is available."""
    key = api_key or os.environ.get("GROQ_API")
    if not key:
        raise RuntimeError("No Groq API key configured.")
    from groq import Groq
    client = Groq(api_key=key, timeout=timeout)
    extra = {"reasoning_effort": "low"} if MODEL.startswith("openai/gpt-oss") else {}
    reply = client.chat.completions.create(
        model=MODEL, temperature=0.3, max_tokens=1500,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}], **extra)
    text = reply.choices[0].message.content
    if not text:
        raise RuntimeError("The model returned no text.")
    return text
