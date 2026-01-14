import gradio as gr
import pandas as pd
import os
from utils import load_dataset, process_and_save_audio

# Global state to hold the dataframe and current index
# In a real multi-user web app this should be per-session state,
# but for a local desktop app global is fine or we can use gr.State
class AppState:
    def __init__(self):
        self.df = None
        self.current_index = 0
        self.dataset_loaded = False

app_state = AppState()

def load_csv(file):
    if file is None:
        return "Please upload a CSV file.", gr.update(visible=False), gr.update(visible=False)
    
    df, error = load_dataset(file.name)
    if error:
        return error, gr.update(visible=False), gr.update(visible=False)
    
    app_state.df = df
    app_state.current_index = 0
    app_state.dataset_loaded = True
    
    # Check for already existing files to possibly skip ahead? 
    # For now, start at 0 as requested or we can add logic to finding first missing.
    # Simple approach: Start at 0.
    
    # Get first row data
    row = app_state.df.iloc[app_state.current_index]
    status_msg = f"Loaded {len(df)} items. Ready to record."
    
    return (
        status_msg,
        gr.update(visible=True), # Show recorder interface
        gr.update(value=row['text']), # Update text
        gr.update(value=f"Speaker: {row['speaker_id']}"), # Speaker
        gr.update(value=f"Target Filename: {row['filename']}"), # Filename
        gr.update(value=None) # Clear audio output
    )

def save_and_next(audio):
    if not app_state.dataset_loaded:
        return "No dataset loaded.", "", "", "", None

    if audio is None:
        return "Please record audio first.", "", "", "", audio

    # Save current
    row = app_state.df.iloc[app_state.current_index]
    filename = row['filename']
    result = process_and_save_audio(audio, filename)

    # Move to next
    if app_state.current_index < len(app_state.df) - 1:
        app_state.current_index += 1
        next_row = app_state.df.iloc[app_state.current_index]
        return (
            f"{result}. Moved to item {app_state.current_index + 1}/{len(app_state.df)}",
            next_row['text'],
            f"Speaker: {next_row['speaker_id']}",
            f"Target Filename: {next_row['filename']}",
            None # Clear audio for next recording
        )
    else:
        return f"{result}. All items completed!", "All Done", "", "", None

def skip_item():
    if not app_state.dataset_loaded:
        return "No dataset loaded.", "", "", "", None
    
    if app_state.current_index < len(app_state.df) - 1:
        app_state.current_index += 1
        next_row = app_state.df.iloc[app_state.current_index]
        return (
            f"Skipped. Moved to item {app_state.current_index + 1}/{len(app_state.df)}",
            next_row['text'],
            f"Speaker: {next_row['speaker_id']}",
            f"Target Filename: {next_row['filename']}",
            None
        )
    else:
        return "Already at the end.", "All Done", "", "", None

def prev_item():
    if not app_state.dataset_loaded:
        return "No dataset loaded.", "", "", "", None
    
    if app_state.current_index > 0:
        app_state.current_index -= 1
        prev_row = app_state.df.iloc[app_state.current_index]
        return (
            f"Moved back to item {app_state.current_index + 1}/{len(app_state.df)}",
            prev_row['text'],
            f"Speaker: {prev_row['speaker_id']}",
            f"Target Filename: {prev_row['filename']}",
            None
        )
    else:
        return "Already at the start.", app_state.df.iloc[0]['text'], f"Speaker: {app_state.df.iloc[0]['speaker_id']}", f"Target Filename: {app_state.df.iloc[0]['filename']}", None

with gr.Blocks(title="TTS Dataset Creator") as demo:
    gr.Markdown("# TTS Dataset Recording Helper")
    
    with gr.Row():
        file_input = gr.File(label="Upload Metafile (CSV)", file_types=[".csv"])
        status = gr.Textbox(label="Status", interactive=False)
    
    with gr.Column(visible=False) as recorder_ui:
        speaker_display = gr.Markdown("Speaker: ")
        filename_display = gr.Markdown("Target Filename: ")
        
        text_display = gr.Textbox(label="Text to Read", lines=3, text_align="center", scale=2, interactive=False)
        
        audio_input = gr.Audio(sources=["microphone"], type="numpy", label="Record Audio")
        
        with gr.Row():
            prev_btn = gr.Button("Previous")
            skip_btn = gr.Button("Skip")
            save_next_btn = gr.Button("Save & Next", variant="primary")

    # Event Wiring
    file_input.change(
        fn=load_csv,
        inputs=file_input,
        outputs=[status, recorder_ui, text_display, speaker_display, filename_display, audio_input]
    )
    
    save_next_btn.click(
        fn=save_and_next,
        inputs=audio_input,
        outputs=[status, text_display, speaker_display, filename_display, audio_input]
    )
    
    skip_btn.click(
        fn=skip_item,
        inputs=None,
        outputs=[status, text_display, speaker_display, filename_display, audio_input]
    )

    prev_btn.click(
        fn=prev_item,
        inputs=None,
        outputs=[status, text_display, speaker_display, filename_display, audio_input]
    )

if __name__ == "__main__":
    demo.launch()
