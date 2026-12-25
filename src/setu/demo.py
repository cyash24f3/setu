from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from setu.modeling import MODEL_A, MlxSetuModel


def launch_demo(
    model_id: str = MODEL_A,
    adapter_path: Path | None = None,
    share: bool = False,
) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install demo dependencies with: pip install -e '.[demo,mlx]'") from exc

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="setu-mlx")
    runner: MlxSetuModel | None = None

    def classify_sync(message: str) -> tuple[str, dict[str, Any]]:
        nonlocal runner
        if not message.strip():
            return "Enter a support message to analyze.", {}
        if runner is None:
            runner = MlxSetuModel(model_id=model_id, adapter_path=adapter_path)
        prediction = runner.predict("demo", message)
        if prediction.parsed is None:
            return (
                "Model output failed strict validation. The raw response is preserved below.",
                {
                    "status": "invalid_model_output",
                    "error": prediction.error_type,
                    "raw_output": prediction.raw_output,
                },
            )
        return (
            f"Validated in {prediction.latency_ms:.0f} ms",
            {
                "status": "ok",
                **prediction.parsed.model_dump(mode="json"),
                "latency_ms": round(prediction.latency_ms, 1),
                "model": prediction.model_id,
            },
        )

    async def classify(message: str) -> tuple[str, dict[str, Any]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, classify_sync, message)

    css = """
    .gradio-container {max-width: 1120px !important; margin: auto !important;}
    .setu-hero {
        padding: 2.4rem; border-radius: 24px; margin-bottom: 1rem;
        background: linear-gradient(125deg, #111827, #172554 55%, #0f766e);
        color: white;
    }
    .setu-hero h1 {font-size: 2.5rem; margin: 0 0 .5rem 0;}
    .setu-hero p {font-size: 1.05rem; opacity: .88; margin: 0;}
    .setu-pill {
        display: inline-block; padding: .3rem .7rem; margin-bottom: 1rem;
        border: 1px solid #5eead4; border-radius: 999px; color: #99f6e4;
        font-size: .8rem; letter-spacing: .08em;
    }
    """
    with gr.Blocks(title="BoliDesk") as app:
        gr.HTML(
            """
            <section class="setu-hero">
              <span class="setu-pill">LOCAL · HINGLISH · STRUCTURED AI</span>
              <h1>BoliDesk</h1>
              <p>Turn one support message into a strict, explainable ten-field record.</p>
            </section>
            """
        )
        with gr.Row(equal_height=True):
            with gr.Column(scale=6):
                message = gr.Textbox(
                    label="Customer message",
                    lines=7,
                    placeholder="bhai order ORD12345 abhi tak nahi aaya, status bata do",
                )
                analyze = gr.Button("Analyze message", variant="primary")
                gr.Examples(
                    examples=[
                        ["bhai mera order ORD12345 abhi tak nahi aaya, status update bhejo"],
                        ["UPI se payment fail ho rahi hai, please help"],
                        ["Nike running shoes wrong size aaye, replacement chahiye"],
                        ["aaj Mumbai ka weather kaisa hai"],
                    ],
                    inputs=message,
                )
            with gr.Column(scale=6):
                status = gr.Markdown("Ready. No customer data leaves this machine.")
                result = gr.JSON(label="Validated BoliDesk output", open=True)
        gr.Markdown(
            f"**Model:** `{model_id}`  \n"
            f"**Adapter:** `{adapter_path or 'none — base model'}`  \n"
            "Use fictional identifiers only. This demo does not execute customer actions."
        )
        analyze.click(classify, inputs=message, outputs=[status, result])
        message.submit(classify, inputs=message, outputs=[status, result])

    app.launch(share=share, theme=gr.themes.Soft(), css=css)


def prediction_to_pretty_json(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
