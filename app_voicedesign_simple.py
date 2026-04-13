#!/usr/bin/env python3
from __future__ import annotations

import argparse

import gradio as gr

from irodori_tts.voicedesign_app import (
    available_runtime_devices,
    default_checkpoint,
    default_model_device,
    describe_runtime,
    generate_voicedesign,
    precision_choices_for_device,
)

SIMPLIFIED_MAX_CANDIDATES = 4


def _resolve_default_device(default_device: str) -> str:
    if default_device == "auto":
        return default_model_device()
    return default_device


def _resolve_default_precision(device: str, default_precision: str) -> str:
    choices = precision_choices_for_device(device)
    if default_precision in choices:
        return default_precision
    return choices[0]


def _on_device_change(device: str) -> gr.Dropdown:
    choices = precision_choices_for_device(device)
    return gr.Dropdown(choices=choices, value=choices[0])


def _run_simple_generation(
    checkpoint: str,
    device: str,
    precision: str,
    text: str,
    caption: str,
    num_steps: int,
    num_candidates: int,
    seed_raw: str,
) -> tuple[object, ...]:
    artifacts = generate_voicedesign(
        checkpoint=checkpoint,
        model_device=device,
        model_precision=precision,
        codec_device=device,
        codec_precision=precision,
        enable_watermark=False,
        text=text,
        caption=caption,
        num_steps=num_steps,
        num_candidates=num_candidates,
        seed_raw=seed_raw,
        cfg_guidance_mode="independent",
        cfg_scale_text=2.0,
        cfg_scale_caption=4.0,
        cfg_scale_raw="",
        cfg_min_t=0.5,
        cfg_max_t=1.0,
        context_kv_cache=True,
        max_text_len_raw="",
        max_caption_len_raw="",
        truncation_factor_raw="",
        rescale_k_raw="",
        rescale_sigma_raw="",
    )

    audio_updates: list[object] = []
    for i in range(SIMPLIFIED_MAX_CANDIDATES):
        if i < len(artifacts.out_paths):
            audio_updates.append(gr.update(value=artifacts.out_paths[i], visible=True))
        else:
            audio_updates.append(gr.update(value=None, visible=False))
    saved_files = "\n".join(artifacts.out_paths)
    return (*audio_updates, saved_files, artifacts.detail_text, artifacts.timing_text)


def build_ui(default_device: str, default_precision: str, checkpoint: str) -> gr.Blocks:
    resolved_default_device = _resolve_default_device(default_device)
    resolved_default_precision = _resolve_default_precision(
        resolved_default_device,
        default_precision,
    )

    with gr.Blocks(title="Irodori-TTS VoiceDesign for macOS") as demo:
        checkpoint_state = gr.State(checkpoint)
        enable_watermark = gr.State(False)

        gr.Markdown("# Irodori-TTS VoiceDesign")
        gr.Markdown(
            "日本語専用の VoiceDesign 向け簡易 GUI です。`text` に読み上げたい内容、`caption` に声質や感情を入れると、"
            " 参照音声なしで話者感を作れます。emoji 制御にも対応しています。"
        )
        gr.Markdown(
            "注意: 実在人物のなりすまし、同意のない声の模倣、誤情報の作成や拡散、嫌がらせ目的の利用は避けてください。"
            " 必要な場面では、生成音声であることを明示してください。"
        )

        with gr.Row():
            text = gr.Textbox(
                label="Text",
                lines=5,
                placeholder="例: 今日は少し遅れます。先に始めていてください。",
                scale=1,
            )
            caption = gr.Textbox(
                label="Caption",
                lines=5,
                placeholder="例: 落ち着いた大人の女性が、近い距離感でやさしく気遣うように話している。",
                scale=1,
            )

        gr.Examples(
            examples=[
                [
                    "今日は少し遅れます。先に始めていてください。",
                    "落ち着いた大人の女性が、近い距離感でやさしく気遣うように話している。",
                ],
                [
                    "これ、昨日からずっと机の上に置きっぱなしになってますよ🤭早く片付けておいてくださいね🫶",
                    "大人の男性が、少し笑いながらやさしく諭すように話している。",
                ],
                [
                    "おかしいな、さっきまで確かにここにあったはずなんだけど。",
                    "若めの女性が、困惑している様子で小さめの声で独り言のように話している。",
                ],
            ],
            inputs=[text, caption],
        )

        with gr.Accordion("Detailed Settings", open=False):
            gr.Markdown(
                "初回生成時は Hugging Face から本体約 2.05 GB と codec 約 430 MB をダウンロードします。"
                " 難読漢字はひらがな・カタカナへ直すと安定しやすいです。"
            )
            with gr.Row():
                device = gr.Dropdown(
                    label="Device",
                    choices=available_runtime_devices(),
                    value=resolved_default_device,
                )
                precision = gr.Dropdown(
                    label="Precision",
                    choices=precision_choices_for_device(resolved_default_device),
                    value=resolved_default_precision,
                )
            with gr.Row():
                num_steps = gr.Slider(label="Num Steps", minimum=10, maximum=80, value=40, step=1)
                num_candidates = gr.Slider(
                    label="Num Candidates",
                    minimum=1,
                    maximum=SIMPLIFIED_MAX_CANDIDATES,
                    value=1,
                    step=1,
                )
                seed_raw = gr.Textbox(label="Seed (blank=random)", value="")
            load_status = gr.Textbox(label="Model Status", lines=6, interactive=False)
            load_model_btn = gr.Button("Warm Model")
            load_model_btn.click(
                describe_runtime,
                inputs=[
                    checkpoint_state,
                    device,
                    precision,
                    device,
                    precision,
                    enable_watermark,
                ],
                outputs=[load_status],
            )

        generate_btn = gr.Button("Generate", variant="primary")

        with gr.Row():
            out_audio_1 = gr.Audio(label="Candidate 1", type="filepath", interactive=False)
            out_audio_2 = gr.Audio(
                label="Candidate 2",
                type="filepath",
                interactive=False,
                visible=False,
            )
        with gr.Row():
            out_audio_3 = gr.Audio(
                label="Candidate 3",
                type="filepath",
                interactive=False,
                visible=False,
            )
            out_audio_4 = gr.Audio(
                label="Candidate 4",
                type="filepath",
                interactive=False,
                visible=False,
            )

        saved_files = gr.Textbox(label="Saved WAVs", lines=4)
        run_log = gr.Textbox(label="Run Log", lines=8)
        timing = gr.Textbox(label="Timing", lines=8)

        generate_btn.click(
            _run_simple_generation,
            inputs=[
                checkpoint_state,
                device,
                precision,
                text,
                caption,
                num_steps,
                num_candidates,
                seed_raw,
            ],
            outputs=[
                out_audio_1,
                out_audio_2,
                out_audio_3,
                out_audio_4,
                saved_files,
                run_log,
                timing,
            ],
        )
        device.change(_on_device_change, inputs=[device], outputs=[precision])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple Gradio app for Irodori-TTS VoiceDesign.")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7861)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--default-device", default="auto")
    parser.add_argument("--default-precision", default="fp32")
    parser.add_argument("--default-checkpoint", default=default_checkpoint())
    args = parser.parse_args()

    demo = build_ui(
        default_device=str(args.default_device),
        default_precision=str(args.default_precision),
        checkpoint=str(args.default_checkpoint),
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=bool(args.share),
        debug=bool(args.debug),
    )


if __name__ == "__main__":
    main()
