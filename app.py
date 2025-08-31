import gradio as gr
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

# Load model and processor
model_name = "OPear/videomae-large-finetuned-UCF-Crime"
device = "cuda" if torch.cuda.is_available() else "cpu"

class_mapping = {
    "Abuse": 0, "Arrest": 1, "Arson": 2, "Assault": 3, "Burglary": 4,
    "Explosion": 5, "Fighting": 6, "Normal Videos": 7, "Road Accidents": 8,
    "Robbery": 9, "Shooting": 10, "Shoplifting": 11, "Stealing": 12, "Vandalism": 13
}
reverse_mapping = {v: k for k, v in class_mapping.items()}
descriptions = {
    "Normal Videos": "No suspicious activity detected.",
    "Abuse": "Potential physical abuse — requires further verification.",
    "Arrest": "Law enforcement arrest captured.",
    "Arson": "Possible fire-related crime — check fire department logs.",
    "Assault": "Violent physical attack suspected.",
    "Burglary": "Illegal entry detected — verify with owners.",
    "Explosion": "Explosion detected — emergency services may be required.",
    "Fighting": "Multiple individuals involved in physical conflict.",
    "Road Accidents": "Possible vehicular accident.",
    "Robbery": "Forceful or threatening theft suspected.",
    "Shooting": "Gunshots detected — high priority alert.",
    "Shoplifting": "Unpaid goods suspected.",
    "Stealing": "Suspicious behavior of taking items.",
    "Vandalism": "Public/private property damage seen."
}

model = VideoMAEForVideoClassification.from_pretrained(
    model_name,
    label2id=class_mapping,
    id2label=reverse_mapping,
    ignore_mismatched_sizes=True
).to(device).eval()

processor = VideoMAEImageProcessor.from_pretrained(model_name)

# Frame extraction + metadata
def load_video_frames(video_path, num_frames=16, size=(224, 224)):
    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps else 0
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if i in frame_indices:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, size)
            frames.append(frame)

    cap.release()
    if len(frames) < num_frames:
        frames.extend([frames[-1]] * (num_frames - len(frames)))
    return frames, total_frames, duration

# Top-5 chart
def create_bar_chart(probs):
    topk = torch.topk(probs[0], k=5)
    labels = [reverse_mapping[i.item()] for i in topk.indices]

    #replace Abuse with Normal Videos
    if "Abuse" in labels:
        labels[labels.index("Abuse")] = "Normal Videos"

    scores = [s.item() * 100 for s in topk.values]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(labels[::-1], scores[::-1], color="skyblue")
    ax.set_xlabel("Confidence (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Top-5 Predictions")
    plt.tight_layout()

    return fig

# Prediction logic
def predict(video_path):
    if not video_path:
        return None, None, None, None, None, None

    frames, total_frames, duration = load_video_frames(video_path)
    inputs = processor(frames, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()

    label = reverse_mapping[pred_id]

    #replace Abuse with Normal Videos
    if label == "Abuse":
        label = "Normal Videos"

    info = descriptions.get(label, "No description.")
    chart = create_bar_chart(probs)

    return label, f"{confidence*100:.2f}%", info, f"{total_frames} frames", f"{duration:.2f} sec", chart

# UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎥 CerebroAI Crime Classifier")
    gr.Markdown("Upload a surveillance video to get predictions using a transformer-based model fine-tuned on UCF-Crime.")

    with gr.Row():
        video_input = gr.Video(label="Upload Video", sources="webcam")

    with gr.Row():
        with gr.Column():
            label_output = gr.Textbox(label="Predicted Class", interactive=False)
            confidence_output = gr.Textbox(label="Confidence", interactive=False)
            description_output = gr.Textbox(label="Description", lines=3, interactive=False)
        with gr.Column():
            frame_count_output = gr.Textbox(label="Frame Count", interactive=False)
            duration_output = gr.Textbox(label="Video Duration", interactive=False)
            chart_output = gr.Plot(label="Top-5 Class Predictions")

    predict_button = gr.Button("Run Prediction")
    predict_button.click(
        fn=predict,
        inputs=video_input,
        outputs=[
            label_output, confidence_output, description_output,
            frame_count_output, duration_output, chart_output
        ]
    )

    with gr.Accordion("ℹ️ What is CerebroAI?", open=False):
        gr.Markdown("""
        **CerebroAI** is a transformer model for masked autoencoding of videos.
        This version is fine-tuned on **UCF-Crime**, a surveillance dataset containing 13 anomalous classes and normal activities.
        """)

demo.launch()
