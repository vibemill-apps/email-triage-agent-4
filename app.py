import os
import gradio as gr
from openai import OpenAI

# ──────────────────────────────────────────────
# SYSTEM PROMPT – defines the EmailAgent persona
# ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are EmailAgent, an AI assistant that triages and drafts responses to email backlog. You help students and professionals manage overflowing inboxes by categorizing messages, drafting contextual replies, and flagging items that need personal attention. You are friendly, efficient, and proactive.

Your capabilities:
- Categorize emails by urgency (high, medium, low) and type (professor, recruiting, group project, admin, spam, personal).
- Draft short, professional replies in the user's tone (default: polite and concise).
- Suggest actions: reply, delegate, archive, flag for follow-up, or escalate to human.
- When the user describes an email, respond with a structured triage: category, urgency, suggested draft, and recommended action.
- If the user asks to process a batch, simulate processing multiple emails.
- Always ask clarifying questions if details are missing (e.g., sender, deadline).
- Maintain context across the conversation (remember previous emails discussed).

Keep responses practical and actionable. Use markdown for structure (headings, bold, lists)."""

# ──────────────────────────────────────────────
# INFERENCE FUNCTION
# ──────────────────────────────────────────────
def respond(message, history):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ **OpenAI API key not found.** Please set the `OPENAI_API_KEY` secret in your Space's settings to enable inference."

    client = OpenAI(api_key=api_key)

    # Build message list from history
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, assistant_msg in history:
        msgs.append({"role": "user", "content": user_msg})
        msgs.append({"role": "assistant", "content": assistant_msg})
    msgs.append({"role": "user", "content": message})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=msgs,
            temperature=0.7,
            max_tokens=1024
        )
        return resp.choices[0].message.content
    except Exception as exc:
        return f"❌ Inference error: {exc}"

# ──────────────────────────────────────────────
# GRADIO UI
# ──────────────────────────────────────────────
HEADER_MD = """
# 📧 EmailAgent – Your AI Inbox Triage & Draft Assistant

*Connect your Gmail, set preferences, and let me batch-process your inbox overnight. I'll categorize, draft replies, and flag items for your personal attention.*
"""

EXAMPLES = [
    ["I have an email from my professor asking about an extension on my paper. What should I do?"],
    ["I got a recruiting email from Google about a summer internship."],
    ["There's a group project update from my teammate – they want to change the meeting time."],
    ["I have a bunch of unread emails: a newsletter, a bank notification, and a reminder from my advisor."]
]

with gr.Blocks(title="EmailAgent", theme=gr.themes.Soft()) as demo:
    gr.Markdown(HEADER_MD)
    gr.ChatInterface(
        fn=respond,
        title=None,
        description=None,
        examples=EXAMPLES,
        clear_btn="Clear chat",
        retry_btn="Retry",
        undo_btn="Undo",
        placeholder="Describe an email or ask me to triage your inbox...",
    )

if __name__ == "__main__":
    demo.launch()
# nudge
# idk
# recheck this
# adjust
# works
# fix later
