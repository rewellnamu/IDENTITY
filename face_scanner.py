import gradio as gr
import face_recognition
import cv2
import numpy as np
import os
import json
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import io

# Store known faces
known_face_encodings = []
known_face_names = []

# Recognition log
recognition_log = []

def load_known_faces():
    global known_face_encodings, known_face_names
    known_face_encodings = []
    known_face_names = []
    
    if not os.path.exists("known_faces"):
        os.makedirs("known_faces")
        print("[INFO] Created 'known_faces' directory. Please add face images there.")
        return
        
    for file in os.listdir("known_faces"):
        if file.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join("known_faces", file)
            try:
                img = face_recognition.load_image_file(path)
                encodings = face_recognition.face_encodings(img)
                if encodings:
                    known_face_encodings.append(encodings[0])
                    known_face_names.append(os.path.splitext(file)[0])
                    print(f"[INFO] Loaded face: {os.path.splitext(file)[0]}")
                else:
                    print(f"[WARNING] No face found in {file}")
            except Exception as e:
                print(f"[ERROR] Could not load {file}: {e}")
                
    print(f"[INFO] Total loaded faces: {len(known_face_names)}")

def log_recognition(results, confidence_scores=None):
    """Log recognition results with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "timestamp": timestamp,
        "results": results,
        "confidence_scores": confidence_scores or []
    }
    recognition_log.append(log_entry)
    
    # Save to file (keep last 1000 entries)
    if not os.path.exists("logs"):
        os.makedirs("logs")
    
    # Keep only recent entries to prevent file from growing too large
    if len(recognition_log) > 1000:
        recognition_log.pop(0)
    
    with open("logs/recognition_log.json", "w") as f:
        json.dump(recognition_log, f, indent=2)

def draw_face_boxes(image, face_locations, face_names, confidence_scores):
    """Draw bounding boxes around faces with names and confidence"""
    # Convert numpy array to PIL Image for better drawing capabilities
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    draw = ImageDraw.Draw(pil_image)
    
    # Try to use a better font, fall back to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 20)
        small_font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    
    colors = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green  
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Cyan
    ]
    
    for i, ((top, right, bottom, left), name) in enumerate(zip(face_locations, face_names)):
        color = colors[i % len(colors)]
        
        # Draw rectangle around face
        draw.rectangle([(left, top), (right, bottom)], outline=color, width=3)
        
        # Prepare text
        if i < len(confidence_scores):
            text = f"{name} ({confidence_scores[i]:.1f}%)"
        else:
            text = name
            
        # Draw background rectangle for text
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        # Position text above the face box
        text_y = max(0, top - text_height - 10)
        draw.rectangle(
            [(left, text_y), (left + text_width + 10, text_y + text_height + 5)],
            fill=color
        )
        
        # Draw text
        draw.text((left + 5, text_y), text, fill=(255, 255, 255), font=font)
    
    return np.array(pil_image)

def recognize_face_with_boxes(image):
    """Recognize faces and return image with bounding boxes"""
    if image is None:
        return None, "No image provided"

    if len(known_face_encodings) == 0:
        return image, "No known faces loaded. Please add images to the 'known_faces' folder and restart the application."

    try:
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb_img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_img = image
            
        face_locations = face_recognition.face_locations(rgb_img)
        face_encodings = face_recognition.face_encodings(rgb_img, face_locations)

        if not face_encodings:
            return image, "No faces detected in the image"

        results = []
        confidence_scores = []
        
        for i, face_encoding in enumerate(face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
            name = "Unknown"
            confidence = 0
            
            if True in matches:
                # Find the best match
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]
                    confidence = (1 - face_distances[best_match_index]) * 100
                    
            results.append(name)
            confidence_scores.append(confidence)

        # Draw boxes on the image
        image_with_boxes = draw_face_boxes(rgb_img, face_locations, results, confidence_scores)
        
        # Log the recognition
        log_recognition(results, confidence_scores)
        
        result_text = f"Found {len(face_encodings)} face(s): " + ", ".join([
            f"{name} ({conf:.1f}%)" if conf > 0 else name 
            for name, conf in zip(results, confidence_scores)
        ])
        
        return image_with_boxes, result_text
    
    except Exception as e:
        return image, f"Error processing image: {str(e)}"

def recognize_face_simple(image):
    """Simple recognition without boxes (for text output only)"""
    _, result_text = recognize_face_with_boxes(image)
    return result_text

def get_recognition_logs():
    """Get formatted recognition logs"""
    if not recognition_log:
        return "No recognition logs yet."
    
    log_text = "## Recent Recognition Log\n\n"
    # Show last 20 entries
    recent_logs = recognition_log[-20:]
    
    for entry in reversed(recent_logs):  # Most recent first
        timestamp = entry["timestamp"]
        results = entry["results"]
        confidence_scores = entry.get("confidence_scores", [])
        
        log_text += f"**{timestamp}**\n"
        for i, name in enumerate(results):
            if i < len(confidence_scores) and confidence_scores[i] > 0:
                log_text += f"- {name} ({confidence_scores[i]:.1f}% confident)\n"
            else:
                log_text += f"- {name}\n"
        log_text += "\n"
    
    return log_text

def clear_logs():
    """Clear recognition logs"""
    global recognition_log
    recognition_log = []
    if os.path.exists("logs/recognition_log.json"):
        os.remove("logs/recognition_log.json")
    return "Logs cleared successfully!"

def export_logs():
    """Export logs to a downloadable file"""
    if not recognition_log:
        return None, "No logs to export"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"recognition_log_{timestamp}.json"
    filepath = os.path.join("logs", filename)
    
    with open(filepath, "w") as f:
        json.dump(recognition_log, f, indent=2)
    
    return filepath, f"Logs exported to {filename}"

# Load known faces on startup
load_known_faces()

# Gradio app with enhanced features
with gr.Blocks(title="AI Surveillance Face Recognition System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🛡️ AI Surveillance Face Recognition System

    **Security Features:**
    - 🎯 **Bounding boxes** around detected faces for surveillance
    - 📊 **Confidence scores** for recognition accuracy
    - 📝 **Recognition logging** with timestamps for audit trails
    - 💾 **Export logs** for security review
    """)

    with gr.Tab("📷 Live Surveillance Feed"):
        gr.Markdown("**Live Security Camera Face Recognition**")
        with gr.Row():
            webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                type="numpy",
                label="Live Camera Feed",
                height=320,
                width=320
            )
            webcam_annotated = gr.Image(
                label="Detected Faces (Surveillance)",
                interactive=False,
                height=320,
                width=320
            )
        webcam_output = gr.Textbox(label="Recognition Result", interactive=False)
        webcam.stream(
            fn=recognize_face_with_boxes, 
            inputs=webcam, 
            outputs=[webcam_annotated, webcam_output]
        )

    with gr.Tab("🖼️ Upload Security Footage"):
        gr.Markdown("**Upload Image for Security Face Recognition**")
        with gr.Row():
            upload = gr.Image(
                sources=["upload"],
                type="numpy",
                label="Upload Surveillance Image",
                height=320,
                width=320
            )
            upload_annotated = gr.Image(
                label="Detected Faces (Surveillance)",
                interactive=False,
                height=320,
                width=320
            )
        upload_output = gr.Textbox(label="Recognition Result", interactive=False)
        upload_button = gr.Button("🔍 Scan for Faces", variant="primary")
        upload_button.click(
            fn=recognize_face_with_boxes, 
            inputs=upload, 
            outputs=[upload_annotated, upload_output]
        )

    with gr.Tab("📊 Security Logs"):
        gr.Markdown("**View and manage surveillance recognition logs**")
        with gr.Row():
            refresh_logs_btn = gr.Button("🔄 Refresh Logs", variant="secondary")
            clear_logs_btn = gr.Button("🗑️ Clear Logs", variant="stop")
            export_logs_btn = gr.Button("💾 Export Logs", variant="primary")
        logs_display = gr.Markdown(get_recognition_logs())
        export_status = gr.Textbox(label="Export Status", interactive=False)
        export_file = gr.File(label="Download Exported Logs", interactive=False)
        refresh_logs_btn.click(fn=get_recognition_logs, outputs=logs_display)
        clear_logs_btn.click(fn=clear_logs, outputs=export_status)
        def export_and_update():
            filepath, status = export_logs()
            return status, filepath
        export_logs_btn.click(fn=export_and_update, outputs=[export_status, export_file])

    with gr.Tab("⚙️ System & Security Settings"):
        gr.Markdown("**System Status and Security Controls**")
        def get_status():
            return f"""
**Known Faces Loaded:** {len(known_face_names)}
**Names:** {', '.join(known_face_names) if known_face_names else 'None'}
**Total Recognition Logs:** {len(recognition_log)}

**Folders:**
- `known_faces/` - Add authorized personnel images here
- `logs/` - Surveillance logs stored here

**Supported formats:** .jpg, .png, .jpeg  
**Best practices:** One face per image, clear front-facing photos for best security results
"""
        status_display = gr.Markdown(get_status())
        with gr.Row():
            refresh_faces_btn = gr.Button("🔄 Reload Known Faces", variant="secondary")
            refresh_status_btn = gr.Button("📊 Refresh Status", variant="secondary")
        def refresh_faces():
            load_known_faces()
            return get_status()
        refresh_faces_btn.click(fn=refresh_faces, outputs=status_display)
        refresh_status_btn.click(fn=get_status, outputs=status_display)
        gr.Markdown("### 🔧 Advanced Security Settings")
        with gr.Accordion("Recognition Parameters", open=False):
            gr.Markdown("""
            **Current Settings:**
            - Recognition tolerance: 0.6 (lower = stricter matching)
            - Max log entries: 1000
            - Bounding box colors: Rotating rainbow colors
            - Font: Arial (fallback to system default)
            """)

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True
    )