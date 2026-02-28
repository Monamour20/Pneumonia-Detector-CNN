import gradio as gr
from src.predict import predict_pneumonia

gr.Interface(
    fn=predict_pneumonia,
    inputs="image",
    outputs="text",
    title="Pneumonia Detector"
    ).launch()