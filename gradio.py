import gradio as gr
from matcher import get_similarity, extract_missing_skills

def match_resume(resume_text, job_text):
    if not resume_text or not job_text:
        return "Please enter both Resume and Job Description.", ""

    score = get_similarity(resume_text, job_text)
    missing = extract_missing_skills(resume_text, job_text)

    result = f"Match Score: {score}%"
    if missing:
        result += f"\n\nMissing Skills: {', '.join(missing)}"
    else:
        result += "\n\n🎉 Your resume covers most required skills!"

    return result, f"Match Score: {score}%"

# Gradio UI
with gr.Blocks() as demo:
    gr.Markdown("# Resume ↔ Job Description Matcher")
    gr.Markdown("Paste your Resume text and Job Description to check compatibility.")

    with gr.Row():
        resume_input = gr.Textbox(lines=12, placeholder="Paste Resume here...", label="Resume")
        job_input = gr.Textbox(lines=12, placeholder="Paste Job Description here...", label="Job Description")

    submit_btn = gr.Button("Match Now")
    output_text = gr.Textbox(label="Results")
    output_label = gr.Label(label="Match Score")

    submit_btn.click(match_resume, inputs=[resume_input, job_input], outputs=[output_text, output_label])

if __name__ == "__main__":
    demo.launch(share=True)

