import cv2
import mediapipe as mp
import numpy as np
import base64
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import traceback # Import traceback

# --- Your Mediapipe setup ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
# ---

app = FastAPI()

# --- CORS Middleware ---
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000", # Add this just in case
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# ---

# Modified process_frame function for robustness
def process_frame(frame_data_url: str):
    eye_coords = None # Default return value
    try:
        # 1. Check if data URL format looks valid and has content
        if not frame_data_url or not frame_data_url.startswith('data:image/jpeg;base64,') or len(frame_data_url) < 30: # Basic check
            #  print(f"Received invalid/short data URL: {frame_data_url[:50]}...")
             return None # Don't proceed

        # 2. Split header and data
        try:
            header, encoded_data = frame_data_url.split(',', 1)
        except ValueError:
            print(f"Could not split data URL: {frame_data_url[:50]}...")
            return None

        # 3. Check if encoded data is empty after split
        if not encoded_data:
            print("Received empty base64 data string.")
            return None

        # 4. Decode Base64
        try:
            img_bytes = base64.b64decode(encoded_data)
            if not img_bytes: # Check if decoding resulted in empty bytes
                 print("Base64 decoding resulted in empty bytes.")
                 return None
        except base64.binascii.Error as b64_error:
            print(f"Base64 Decode Error: {b64_error}. Data prefix: {encoded_data[:50]}...")
            return None

        # 5. Create NumPy array from bytes
        nparr = np.frombuffer(img_bytes, np.uint8)
        if nparr.size == 0:
             print("Created empty NumPy array from buffer.")
             return None # Buffer was likely empty or invalid

        # 6. Decode image using OpenCV ---- THIS IS THE CRITICAL POINT ----
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # 7. Check if imdecode succeeded
        if frame is None:
            # This means OpenCV couldn't make sense of the data, even if it wasn't empty
            print("cv2.imdecode returned None. Invalid image data received.")
            return None

        # --- If decoding successful, proceed with Mediapipe ---
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        resultados = face_mesh.process(frame_rgb)
        frame_rgb.flags.writeable = True

        if resultados.multi_face_landmarks:
            for face_landmarks in resultados.multi_face_landmarks:
                h, w, _ = frame.shape
                lm_left_inner = face_landmarks.landmark[133]
                lm_left_outer = face_landmarks.landmark[33]
                lm_right_inner = face_landmarks.landmark[362]
                lm_right_outer = face_landmarks.landmark[263]

                left_eye_center_x = int(((lm_left_inner.x + lm_left_outer.x) / 2) * w)
                left_eye_center_y = int(((lm_left_inner.y + lm_left_outer.y) / 2) * h)
                right_eye_center_x = int(((lm_right_inner.x + lm_right_outer.x) / 2) * w)
                right_eye_center_y = int(((lm_right_inner.y + lm_right_outer.y) / 2) * h)

                eye_coords = {
                    "left_eye": [left_eye_center_x, left_eye_center_y],
                    "right_eye": [right_eye_center_x, right_eye_center_y]
                }
                break
        # --- End processing logic ---
        return eye_coords # Will be None if no face/eyes found or if decoding failed earlier

    except Exception as e:
        # Catch any other unexpected error during processing
        print(f"!!! Unexpected error in process_frame: {e} !!!")
        traceback.print_exc() # Print full traceback for detailed debugging
        return None # Ensure we return None on unexpected errors too


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket connection established")
    try:
        while True:
            # Receive data as text (since we expect Data URL)
            data = await websocket.receive_text()

            # Process frame (now more robust)
            eye_coords = process_frame(data)
            # print(f"Processed coords: {eye_coords}") # Keep for debugging if needed

            # Send results back ONLY if processing was successful (even if no eyes found)
            # If process_frame returned None due to an error, we might not send anything,
            # or send a specific "error" state if needed by the frontend.
            # Here, we'll send the coords if not None (meaning processing happened),
            # otherwise send the default "no eyes" state.
            response = eye_coords if eye_coords else {"left_eye": None, "right_eye": None}
            await websocket.send_json(response)

    except WebSocketDisconnect:
        print("WebSocket connection closed (Client disconnected)")
    except Exception as e:
        # Catch errors related to the WebSocket communication itself
        print(f"WebSocket Error: {e}")
        traceback.print_exc()
    finally:
        print("WebSocket connection cleanup initiated")
        # Mediapipe's face_mesh might not need explicit cleanup per connection
        # if initialized globally, but be mindful if resource usage grows.


# --- Optional: Add proper shutdown for global resources ---
# @app.on_event("shutdown")
# def shutdown_event():
#     print("Closing Face Mesh resource...")
#     if face_mesh:
#         face_mesh.close()
#     print("Face Mesh closed.")