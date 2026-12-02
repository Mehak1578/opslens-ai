"""Step 7 - LLM root-cause summary using Groq (default) or Hugging Face.
Set LLM_PROVIDER=groq or huggingface in .env. Falls back to a rule-based summary if no key / error."""
import os
from dotenv import load_dotenv

load_dotenv()

FALLBACK = {
    "Network": "Probable cause: connectivity or routing fault (DNS, firewall rule, link saturation). First fix: check gateway/DNS reachability and recent firewall or network changes.",
    "Database": "Probable cause: database resource exhaustion or a slow/locking query (connections, disk, missing index). First fix: inspect active queries, connection pool and disk usage.",
    "Auth": "Probable cause: identity provider, token or credential configuration problem (expired token, SSO/LDAP issue). First fix: check IdP health, token expiry and recent auth config changes.",
    "UI": "Probable cause: front-end rendering or script/style regression (recent deployment, browser-specific CSS/JS). First fix: reproduce in the browser console and roll back the latest UI change.",
}


def _build_prompt(title, description, category, priority):
    return (
        "You are a senior Site Reliability Engineer. Given this incident, write:\n"
        "1) Probable root cause (1-2 sentences)\n2) Suggested first fix (1 sentence)\n"
        "Be concise and state that it is a hypothesis.\n\n"
        f"Title: {title}\nDescription: {description}\n"
        f"Predicted category: {category}\nPredicted priority: {priority}"
    )


def _call_groq(prompt):
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    resp = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300, temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def _call_huggingface(prompt):
    from huggingface_hub import InferenceClient
    client = InferenceClient(model=os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
                             token=os.getenv("HF_API_KEY"))
    resp = client.chat_completion(messages=[{"role": "user", "content": prompt}],
                                  max_tokens=300, temperature=0.3)
    return resp.choices[0].message.content.strip()


def generate_summary(title: str, description: str, category: str, priority: str):
    """Returns (summary_text, source). source = 'LLM (Groq)', 'LLM (Hugging Face)' or 'Rule-based fallback'."""
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    prompt = _build_prompt(title, description, category, priority)
    try:
        if provider == "groq" and os.getenv("GROQ_API_KEY"):
            return _call_groq(prompt), "LLM (Groq)"
        if provider == "huggingface" and os.getenv("HF_API_KEY"):
            return _call_huggingface(prompt), "LLM (Hugging Face)"
    except Exception as e:  # bad key / network / model name problems should not break the portal
        return FALLBACK[category] + f"  (LLM unavailable: {type(e).__name__}: {e})", "Rule-based fallback"
    return FALLBACK[category], "Rule-based fallback"
